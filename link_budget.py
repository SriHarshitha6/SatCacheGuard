# ============================================================
# SatCacheGuard — Link Budget (per-pass capacity)
#
# Reads data/contact_windows.csv (current format: window_id,
# elev_profile and range_km_profile, 12 samples per pass)
# and works out, for every pass, how much data that pass
# can carry: C, in GB. This is the C in the failure
# definition (failure_definition_v2.md):
#   a job of size D fails if sum(C before deadline T) < D.
#
# How it works, in plain words:
#   1. For each of the 12 samples in a pass, take the
#      slant range (distance satellite to ground station).
#   2. Free-space path loss from that range and the
#      frequency: loss grows as range grows, so the
#      signal is weakest at the start and end of a pass
#      (low elevation, long range) and strongest in the
#      middle (high elevation, short range).
#   3. Carrier-to-noise density from the link equation:
#        C/N0 = EIRP - path loss - atmosphere loss
#               + G/T + 228.6
#      (228.6 is Boltzmann's constant in dB.)
#   4. Signal-to-noise ratio in the channel bandwidth,
#      then Shannon capacity: rate = bandwidth x
#      log2(1 + SNR). No fixed dB threshold — the rate
#      falls smoothly as the satellite drops towards the
#      horizon. That is the point Reviewer 1 made about
#      A fixed 5 dB pass/fail cut is wrong when
#      real systems use adaptive rates.
#   5. Add up (integrate) the rate over the pass, sample
#      by sample, to get the pass capacity C in GB.
#
# Run with no file names: Starlink Ku, Starlink Ka and
# OneWeb Ku, in that order, each to its own file.
# Give one --in/--out/--band and only that one runs.
#
# What this file does NOT do (on purpose):
#   - No rain. Atmosphere loss is 0 dB (clear sky).
#     Rain fade comes later, in weather.py, so the
#     clear-sky number and the rain number stay separate
#     and checkable.
#   - C is a Shannon UPPER BOUND, not a measured speed.
#     Real modems, coding and sharing lower it. The
#     efficiency factor (0.75) and the cap on spectral
#     efficiency (3.5 bits/s/Hz, the 16QAM seen in
#     independent Starlink measurements) keep it from
#     running away to impossible numbers.
#   - Adding up C over ALL passes before a deadline is
#     an upper bound too: one antenna cannot follow two
#     satellites at once, and many passes overlap.
#     scheduler.py will handle that later. Do not quote
#     "sum of all passes" as what one station can do.
#
# The one number SpaceX does not publish:
#   EIRP (satellite) and G/T (ground station) are not
#   published. Only their SUM matters here — C/N0 uses
#   EIRP + G/T, never either one alone. The default sum
#   is 30 dB (EIRP 20 dBW + G/T 10 dB/K). It was chosen
#   so that a typical pass (peak 36.8 deg, 5.89 min —
#   the mean of the 2026-11-17 full run) comes out at
#   about 179 Mbps mean rate and about 8.3 GB capacity,
#   inside Starlink's own published typical range of
#   25-220 Mbps and near the Ookla Q1 2026 US median of
#   127 Mbps. That is a calibration, not a hardware
#   measurement. The summary
#   prints the same capacity at sum - 3 dB and sum + 3 dB
#   so results can report a range, not one number.
#   Change the sum with --eirp and --gt if you have a
#   better source; the code never hides the values used.
#
# Bands:
#   Default is Ku, 12.0 GHz, 250 MHz channel — the
#   Starlink user-terminal downlink (10.7-12.7 GHz, eight
#   250 MHz channels, FCC filings) and the band used in the original
#   rain_fade.py already used. NOTE: a Starlink gateway
#   (the big ground station) uses Ka-band downlink,
#   17.8-18.6 GHz, not Ku. Use --band ka to compute the
#   Ka numbers for comparison (same 250 MHz assumed;
#   gateway channel width is not published). Which band
#   the ground-station definition is a decision to
#   make with the failure definition — the code runs
#   either way and the band is written in the output.
#
# Run:
#   python link_budget.py --self-test
#   python link_budget.py --in data/test_windows.csv --out data/test_capacity.csv
#   python link_budget.py
#
# Uses only numpy, pandas and the standard library —
# the same libraries as contact_windows.py. No network.
# ============================================================

import argparse
import sys

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# CONFIGURATION — change these, or use the --flags below.
# Every value is printed in the summary, so results can
# quote exactly what was used. 1 GB = 1e9 bytes here,
# the same decimal GB Netflix uses for movie sizes.
# ------------------------------------------------------------

BOLTZMANN_DB = 228.6   # -10*log10(k), k = Boltzmann constant

BANDS = {
    # Ku: Starlink user-terminal downlink, 10.7-12.7 GHz.
    # Eight 250 MHz channels (FCC / NRAO channel plan).
    "ku": {"freq_ghz": 12.0, "bandwidth_mhz": 250.0},
    # Ka: Starlink gateway downlink, 17.8-18.6 GHz.
    # 18.2 GHz is the middle of that band. Bandwidth is
    # assumed 250 MHz for comparison only — see header.
    "ka": {"freq_ghz": 18.2, "bandwidth_mhz": 250.0},
}

EIRP_DBW = 20.0        # satellite, per channel (see header:
                       # only EIRP + G/T matters, sum = 30 dB)
GT_DBK = 10.0          # ground station figure of merit
EFFICIENCY = 0.75      # coding / implementation loss vs Shannon
MAX_SE_BPS_HZ = 3.5    # cap: 16QAM is ~4 bits/symbol; coding
                       # brings usable spectral efficiency below
                       # that. Independent Starlink measurements
                       # saw 4QAM and 16QAM on the Ku downlink.
ATMOS_LOSS_DB = 0.0    # clear sky. Rain is added in weather.py.
SENSITIVITY_DB = 3.0   # summary also reports sum +/- this


# ------------------------------------------------------------
# FORMULAS (one sample at a time — used by --self-test)
# ------------------------------------------------------------

def fspl_db(range_km, freq_ghz):
    """Free-space path loss, dB. Range in km, frequency in GHz.
    FSPL = 92.45 + 20*log10(range_km) + 20*log10(freq_ghz)."""
    return 92.45 + 20.0 * np.log10(range_km) \
        + 20.0 * np.log10(freq_ghz)


def rate_bps(range_km, freq_ghz, bandwidth_mhz,
             eirp_dbw=EIRP_DBW, gt_dbk=GT_DBK,
             efficiency=EFFICIENCY, max_se=MAX_SE_BPS_HZ,
             atmos_db=ATMOS_LOSS_DB):
    """Shannon rate (bits/s) for one sample at this range."""
    cn0 = (eirp_dbw - fspl_db(range_km, freq_ghz) - atmos_db
           + gt_dbk + BOLTZMANN_DB)
    bw_hz = bandwidth_mhz * 1e6
    snr_db = cn0 - 10.0 * np.log10(bw_hz)
    snr = 10.0 ** (snr_db / 10.0)
    se = efficiency * np.log2(1.0 + snr)
    se = min(se, max_se)
    return se * bw_hz, snr_db


def slant_range_km(elev_deg, altitude_km=550.0, earth_r_km=6371.0):
    """Distance to a satellite at this elevation, for the
    self-test only. contact_windows.py already gives the
    real range profile; this is just geometry to build a
    synthetic pass to test with."""
    el = np.radians(elev_deg)
    return (np.sqrt((earth_r_km + altitude_km) ** 2
                    - (earth_r_km * np.cos(el)) ** 2)
            - earth_r_km * np.sin(el))


# ------------------------------------------------------------
# CAPACITY FOR A WHOLE FILE (vectorised: all passes at once)
# ------------------------------------------------------------

def _parse_profiles(series):
    """';'-separated profile strings -> 2-D float array.
    Every row must have the same number of samples."""
    try:
        rows = [[float(x) for x in str(s).split(";")] for s in series]
    except ValueError:
        raise ValueError(
            "a profile has a value that is not a number "
            "(empty or text) — check the elev_profile / "
            "range_km_profile columns")
    n = {len(r) for r in rows}
    if len(n) != 1:
        raise ValueError(
            f"profile lengths differ across rows: {sorted(n)}")
    return np.array(rows, dtype=float)


def capacity_for_ranges(range_km, duration_min, freq_ghz,
                        bandwidth_mhz, eirp_dbw=EIRP_DBW,
                        gt_dbk=GT_DBK, efficiency=EFFICIENCY,
                        max_se=MAX_SE_BPS_HZ,
                        atmos_db=ATMOS_LOSS_DB):
    """range_km: (n_passes, n_samples). Returns per-pass
    capacity in GB, mean rate in Mbps, peak rate in Mbps,
    and mean SNR in dB. Time between samples is
    duration / (n_samples - 1): the profiles run evenly
    from rise to set (see contact_windows.py)."""
    fspl = 92.45 + 20.0 * np.log10(range_km) \
        + 20.0 * np.log10(freq_ghz)
    cn0 = eirp_dbw - fspl - atmos_db + gt_dbk + BOLTZMANN_DB
    bw_hz = bandwidth_mhz * 1e6
    snr_db = cn0 - 10.0 * np.log10(bw_hz)
    snr = 10.0 ** (snr_db / 10.0)
    se = np.minimum(efficiency * np.log2(1.0 + snr), max_se)
    rates = se * bw_hz                       # bits/s, (n, samples)
    n_samples = range_km.shape[1]
    dt_s = duration_min * 60.0 / (n_samples - 1)   # seconds
    # Trapezoidal integration over the pass, then to GB.
    bits = np.sum((rates[:, :-1] + rates[:, 1:]) / 2.0
                  * dt_s[:, None], axis=1)
    capacity_gb = bits / 8.0 / 1e9
    return {
        "capacity_gb": capacity_gb,
        "mean_rate_mbps": rates.mean(axis=1) / 1e6,
        "peak_rate_mbps": rates.max(axis=1) / 1e6,
        "mean_snr_db": snr_db.mean(axis=1),
        "min_snr_db": snr_db.min(axis=1),
    }


def add_capacity(df, freq_ghz, bandwidth_mhz,
                 eirp_dbw=EIRP_DBW, gt_dbk=GT_DBK,
                 efficiency=EFFICIENCY, max_se=MAX_SE_BPS_HZ,
                 atmos_db=ATMOS_LOSS_DB):
    """Add capacity columns to a contact_windows DataFrame.
    Raises ValueError with a plain message on bad input."""
    need = ["window_id", "duration_min", "range_km_profile",
            "elev_profile"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing columns (is this a current-format file?): {missing}")
    if df.empty:
        raise ValueError("input file has 0 rows")
    rng = _parse_profiles(df["range_km_profile"])
    elev = _parse_profiles(df["elev_profile"])
    if rng.shape != elev.shape:
        raise ValueError(
            f"elev and range profiles have different shapes: "
            f"{elev.shape} vs {rng.shape}")
    if (rng <= 0).any():
        raise ValueError("range profile has a value <= 0 km")
    if ((elev < 0) | (elev > 90)).any():
        raise ValueError("elevation profile outside 0-90 deg")
    if (df["duration_min"] <= 0).any():
        raise ValueError("duration_min has a value <= 0")

    dur = df["duration_min"].to_numpy(dtype=float)
    out = capacity_for_ranges(
        rng, dur, freq_ghz, bandwidth_mhz,
        eirp_dbw, gt_dbk, efficiency, max_se, atmos_db)
    # Sensitivity: same passes, EIRP+G/T shifted by +/- 3 dB.
    lo = capacity_for_ranges(
        rng, dur, freq_ghz, bandwidth_mhz,
        eirp_dbw - SENSITIVITY_DB, gt_dbk,
        efficiency, max_se, atmos_db)["capacity_gb"]
    hi = capacity_for_ranges(
        rng, dur, freq_ghz, bandwidth_mhz,
        eirp_dbw + SENSITIVITY_DB, gt_dbk,
        efficiency, max_se, atmos_db)["capacity_gb"]

    df = df.copy()
    df["capacity_gb"] = np.round(out["capacity_gb"], 3)
    df["capacity_gb_minus3db"] = np.round(lo, 3)
    df["capacity_gb_plus3db"] = np.round(hi, 3)
    df["mean_rate_mbps"] = np.round(out["mean_rate_mbps"], 1)
    df["peak_rate_mbps"] = np.round(out["peak_rate_mbps"], 1)
    df["mean_snr_db"] = np.round(out["mean_snr_db"], 2)
    df["min_snr_db"] = np.round(out["min_snr_db"], 2)
    return df


# ------------------------------------------------------------
# SELF-TEST — run this before the full file.
# Three synthetic passes, ranges from geometry (550 km
# orbit): grazing (peak 10.5 deg), typical (peak 36.8 deg,
# the mean of the 2026-11-17 full run), zenith (90 deg),
# each 5.89 min (the full-run mean duration). Checks the
# formula itself and that capacity rises with peak
# elevation, with no cliff at low elevation.
# ------------------------------------------------------------

def self_test(freq_ghz=12.0, bandwidth_mhz=250.0):
    print("Self-test: three synthetic passes, Ku defaults")
    print(f"  FSPL at 550 km, {freq_ghz:g} GHz: "
          f"{fspl_db(550.0, freq_ghz):.1f} dB "
          f"(expect ~168.8 dB at 12 GHz)")
    assert abs(fspl_db(550.0, 12.0) - 168.8) < 0.2, \
        "FSPL formula is wrong — stop here"

    n = 12
    rows = []
    for label, peak in [("grazing", 10.5),
                        ("typical", 36.8),
                        ("zenith", 90.0)]:
        elev = 10.0 + (peak - 10.0) * np.sin(
            np.pi * np.arange(n) / (n - 1))
        rng = slant_range_km(elev)
        res = capacity_for_ranges(
            rng[None, :], np.array([5.89]), freq_ghz,
            bandwidth_mhz)
        rows.append((label, peak, res["mean_rate_mbps"][0],
                     res["peak_rate_mbps"][0],
                     res["capacity_gb"][0]))
        print(f"  {label:8s} peak {peak:4.1f} deg: "
              f"mean {res['mean_rate_mbps'][0]:6.1f} Mbps, "
              f"peak {res['peak_rate_mbps'][0]:6.1f} Mbps, "
              f"capacity {res['capacity_gb'][0]:5.2f} GB")

    caps = [r[4] for r in rows]
    assert caps[0] < caps[1] < caps[2], \
        "capacity must rise with peak elevation"
    assert caps[0] > 0, "grazing pass must carry something (> 0)"
    typical = rows[1]
    assert 120.0 < typical[2] < 240.0, \
        f"typical mean rate {typical[2]:.1f} Mbps is outside " \
        f"Starlink's published typical 25-220 Mbps — " \
        f"re-check EIRP + G/T"
    assert 6.0 < typical[4] < 11.0, \
        f"typical capacity {typical[4]:.2f} GB is outside " \
        f"the expected 6-11 GB — re-check the parameters"
    print("  ✅ SELF-TEST PASSED — formulas and calibration look right")
    print("     (typical pass: ~179 Mbps mean, ~8.3 GB)")
    return 0


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

ALL_RUNS = [
    # (label, band, windows file, capacity file)
    ("Starlink Ku", "ku", "data/contact_windows.csv",
     "data/link_capacity.csv"),
    ("Starlink Ka", "ka", "data/contact_windows.csv",
     "data/link_capacity_ka.csv"),
    ("OneWeb Ku", "ku", "data/contact_windows_oneweb.csv",
     "data/link_capacity_oneweb.csv"),
]


def run_one(inp, out, band_name, args, freq, bw):
    """One capacity file. Returns 0 on success, 1 on failure."""
    print("=" * 60)
    print(f"  SatCacheGuard — Link Budget : {band_name.upper()} "
          f"from {inp}")
    print("=" * 60)
    print(f"  Band            : {band_name.upper()} "
          f"({freq:g} GHz, {bw:g} MHz channel)")
    print(f"  EIRP + G/T      : {args.eirp:g} + {args.gt:g} = "
          f"{args.eirp + args.gt:g} dB (calibrated reference, "
          f"not a SpaceX spec — see header)")
    print(f"  Efficiency / cap: {args.efficiency:g} / "
          f"{args.max_se:g} bits/s/Hz")
    print(f"  Atmosphere loss : {args.atmos_db:g} dB (clear sky; "
          f"rain comes in weather.py)")

    try:
        df = pd.read_csv(inp)
    except FileNotFoundError:
        print(f"❌ {inp} not found.")
        print("   Run contact_windows.py first.")
        return 1
    if args.limit > 0:
        df = df.head(args.limit)

    try:
        df = add_capacity(df, freq, bw, args.eirp, args.gt,
                          args.efficiency, args.max_se,
                          args.atmos_db)
    except ValueError as e:
        print(f"❌ {e}")
        return 1

    print(f"\n  Windows         : {len(df):,}")
    print(f"  Mean capacity   : {df['capacity_gb'].mean():.2f} GB "
          f"(range {df['capacity_gb_minus3db'].mean():.2f} - "
          f"{df['capacity_gb_plus3db'].mean():.2f} GB at +/- 3 dB)")
    print(f"  Median capacity : {df['capacity_gb'].median():.2f} GB")
    print(f"  Min / max       : {df['capacity_gb'].min():.2f} / "
          f"{df['capacity_gb'].max():.2f} GB")
    print(f"  Mean rate       : {df['mean_rate_mbps'].mean():.1f} Mbps")
    print(f"  Mean SNR        : {df['mean_snr_db'].mean():.1f} dB")
    print(f"\n  Mean capacity by ground station:")
    for gs, sub in df.groupby("ground_station"):
        print(f"    {gs:20s} {sub['capacity_gb'].mean():6.2f} GB "
              f"({len(sub):,} passes)")

    bad = int((df["capacity_gb"] <= 0).sum()
              + df["capacity_gb"].isna().sum())
    if bad:
        print(f"\n  ⚠️  {bad:,} windows with zero/NaN capacity — "
              f"check the input profiles")
    else:
        print(f"\n  ✅ All {len(df):,} windows have capacity > 0, "
              f"no NaN")

    df.to_csv(out, index=False)
    print(f"  ✅ Saved to {out} ({len(df):,} rows)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default=None,
                        help="one file only; no --in/--out/"
                             "--band runs Starlink Ku, "
                             "Starlink Ka and OneWeb Ku")
    parser.add_argument("--out", default=None)
    parser.add_argument("--band", choices=["ku", "ka"],
                        default=None)
    parser.add_argument("--freq-ghz", type=float, default=None)
    parser.add_argument("--bandwidth-mhz", type=float,
                        default=None)
    parser.add_argument("--eirp", type=float, default=EIRP_DBW)
    parser.add_argument("--gt", type=float, default=GT_DBK)
    parser.add_argument("--efficiency", type=float,
                        default=EFFICIENCY)
    parser.add_argument("--max-se", type=float,
                        default=MAX_SE_BPS_HZ)
    parser.add_argument("--atmos-db", type=float,
                        default=ATMOS_LOSS_DB)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only the first N windows "
                             "(quick test)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    # One explicit file/band argument means one run,
    # exactly as before. No such argument means all
    # three runs, in order, so the step name alone
    # shows where a failure happened.
    if args.inp is None and args.out is None \
            and args.band is None:
        runs = [(label, inp, out, band_name)
                for label, band_name, inp, out in ALL_RUNS]
    else:
        runs = [("Single run",
                 args.inp or "data/contact_windows.csv",
                 args.out or "data/link_capacity.csv",
                 args.band or "ku")]

    for label, inp, out, band_name in runs:
        band = BANDS[band_name]
        freq = args.freq_ghz if args.freq_ghz is not None \
            else band["freq_ghz"]
        bw = args.bandwidth_mhz if args.bandwidth_mhz is not None \
            else band["bandwidth_mhz"]
        if args.self_test:
            return self_test(freq, bw)
        print(f"\n--- {label} ---")
        code = run_one(inp, out, band_name, args, freq, bw)
        if code != 0:
            print(f"❌ Stopped at: {label}")
            return code
    print(f"\n  Next step: scheduler.py will add up C per job "
          f"(size D, deadline T) — one antenna at a time.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
