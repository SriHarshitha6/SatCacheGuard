# ============================================================
# SatCacheGuard — Contact Window Calculator
#
# For every satellite/ground-station pass this records:
#   - rise/set times (legacy HH:MM:SS + full UTC timestamps)
#   - duration and TRUE peak (culmination) elevation
#   - an elevation + range profile sampled along the pass,
#     used later by link_budget.py to estimate capacity
#
# Windows-safe multiprocessing:
#   python contact_windows.py --workers 0
#   python contact_windows.py --limit 200 --workers 4 --out data/test_windows.csv
# --workers 0 = auto (cpu_count - 1), 1 = sequential (old behaviour).
# Each satellite is independent, so speedup is roughly
# core count. Results are identical to the sequential run:
# chunks are merged in input order and window_id is assigned
# only after merging.
#
# Run directly:
#   python contact_windows.py
#     No file names: Starlink and then OneWeb, each
#     to its own file, in that order. Give one
#     --tle/--out and only that one runs.
#   python contact_windows.py --limit 200 --out data/test_windows.csv
#
# Or import:
#   from contact_windows import calculate_windows
#   # When importing on Windows, call it only under
#   # if __name__ == "__main__": if workers > 1.
# ============================================================

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from skyfield.api import load, wgs84, EarthSatellite

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

GROUND_STATIONS = [
    {"name": "San Jose, CA",      "lat":  37.3382, "lon": -121.8863},
    {"name": "London, UK",        "lat":  51.5074, "lon":   -0.1278},
    {"name": "Tokyo, Japan",      "lat":  35.6762, "lon":  139.6503},
    {"name": "Sydney, Australia", "lat": -33.8688, "lon":  151.2093},
    {"name": "Hyderabad, India",  "lat":  17.3850, "lon":   78.4867},
]

MIN_ELEVATION_DEG = 10.0   # elevation mask
MIN_DURATION_MIN  = 1.0    # drop passes shorter than this
N_PROFILE_SAMPLES = 12     # samples per pass (rise .. set)
DEFAULT_HOURS     = 24.0   # observation horizon


# ------------------------------------------------------------
# PASS EXTRACTION
#
# skyfield events: 0 = rise, 1 = culminate, 2 = set.
# A small state machine builds (rise, culmination, set)
# triples and silently discards incomplete passes at the
# start or end of the observation horizon.
# ------------------------------------------------------------

def extract_passes(times, events):
    passes = []
    cur    = None

    for t, e in zip(times, events):
        if e == 0:
            cur = {"rise": t, "culm": None}
        elif e == 1:
            if cur is not None:
                cur["culm"] = t
        elif e == 2:
            if cur is not None and t.tt > cur["rise"].tt:
                cur["set"] = t
                passes.append(cur)
            cur = None

    return passes


# ------------------------------------------------------------
# ELEVATION / RANGE PROFILE ALONG A PASS
# ------------------------------------------------------------

def _profile(sat, station, ts, rise_tt, set_tt, n=N_PROFILE_SAMPLES):
    t = ts.tt_jd(np.linspace(rise_tt, set_tt, n))
    alt, _, dist = (sat - station).at(t).altaz()
    return alt.degrees, dist.km


def _fmt(arr):
    return ";".join(f"{x:.1f}" for x in arr)


# ------------------------------------------------------------
# WORKER — top-level so Windows spawn can pickle it.
# Must take ONE argument (a tuple) and return plain dicts.
# Never pass Skyfield objects between processes: only
# TLE strings and TT floats go in, plain rows come out.
# Each worker builds its own timescale and stations once.
# ------------------------------------------------------------

def _process_chunk_job(job):
    chunk, t0_tt, t1_tt = job
    ts = load.timescale()
    t0 = ts.tt_jd(t0_tt)
    t1 = ts.tt_jd(t1_tt)

    stations = [
        (gs["name"], wgs84.latlon(gs["lat"], gs["lon"]))
        for gs in GROUND_STATIONS
    ]

    rows = []
    for sat_name, line1, line2 in chunk:
        sat = EarthSatellite(line1, line2, sat_name, ts)

        for gs_name, station in stations:
            try:
                times, events = sat.find_events(
                    station, t0, t1,
                    altitude_degrees=MIN_ELEVATION_DEG,
                )
            except Exception:
                continue

            for p in extract_passes(times, events):
                rise_tt = p["rise"].tt
                set_tt = p["set"].tt
                dur_min = (set_tt - rise_tt) * 24.0 * 60.0

                if dur_min < MIN_DURATION_MIN:
                    continue

                elev, rng = _profile(sat, station, ts,
                                     rise_tt, set_tt)

                # True peak elevation at culmination
                peak = float(elev.max())
                if p["culm"] is not None:
                    alt_c = (sat - station).at(p["culm"]).altaz()[0]
                    peak = max(peak, float(alt_c.degrees))

                rise_dt = p["rise"].utc_datetime()
                set_dt = p["set"].utc_datetime()

                rows.append({
                    "satellite": sat_name,
                    "ground_station": gs_name,
                    "rise_time_utc": rise_dt.strftime("%H:%M:%S"),
                    "set_time_utc": set_dt.strftime("%H:%M:%S"),
                    "rise_utc": rise_dt.strftime(
                        "%Y-%m-%dT%H:%M:%SZ"),
                    "set_utc": set_dt.strftime(
                        "%Y-%m-%dT%H:%M:%SZ"),
                    "duration_min": round(dur_min, 2),
                    "peak_elev_deg": round(peak, 1),
                    "elev_profile": _fmt(elev),
                    "range_km_profile": _fmt(rng),
                    "rise_tt": rise_tt,
                    "set_tt": set_tt,
                })
    return rows


def _resolve_workers(workers, n_sats):
    """0 = auto (cpu_count - 1), 1 = sequential."""
    if workers is None or workers <= 0:
        workers = max(1, (os.cpu_count() or 1) - 1)
    return max(1, min(int(workers), max(1, n_sats)))


# ------------------------------------------------------------
# MAIN FUNCTION
# ------------------------------------------------------------

def calculate_windows(satellites, hours=DEFAULT_HOURS,
                      verbose=True, workers=1):
    """
    Calculate all contact windows over the next `hours`.

    workers: 1 = sequential, >1 = ProcessPoolExecutor,
             0 / None = auto (cpu_count - 1).
    Results are identical in all modes: chunks are merged
    in input order and window_id is assigned after merging.

    Returns a DataFrame with columns:
      window_id, satellite, ground_station,
      rise_time_utc, set_time_utc          (HH:MM:SS, legacy)
      rise_utc, set_utc                    (ISO UTC timestamps)
      duration_min, peak_elev_deg
      elev_profile, range_km_profile       (';'-separated)
      rise_tt, set_tt                      (in-memory only)
    """
    t_start = time.time()
    ts = load.timescale()
    t0 = ts.now()
    t1 = ts.tt_jd(t0.tt + hours / 24.0)

    n_workers = _resolve_workers(workers, len(satellites))

    if verbose:
        print(f"⚙️  Calculating contact windows "
              f"for next {hours:g} hours...")
        print(f"   Satellites      : {len(satellites)}")
        print(f"   Ground stations : {len(GROUND_STATIONS)}")
        print(f"   Workers         : {n_workers}"
              f"{' (sequential)' if n_workers == 1 else ''}")

    if n_workers == 1:
        rows = _process_chunk_job(
            (list(satellites), t0.tt, t1.tt))
    else:
        # Small chunks balance load: some satellites have
        # many more passes than others. 4 chunks per worker
        # is a good trade-off between balance and overhead.
        chunk_size = max(1, len(satellites) // (n_workers * 4))
        chunks = [list(satellites[i:i + chunk_size])
                  for i in range(0, len(satellites), chunk_size)]
        jobs = [(c, t0.tt, t1.tt) for c in chunks]
        rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for i, chunk_rows in enumerate(
                    ex.map(_process_chunk_job, jobs)):
                rows.extend(chunk_rows)
                if verbose and (i + 1) % max(1, len(jobs) // 10) == 0:
                    print(f"   Progress : {i + 1}/{len(jobs)} chunks...")

    df = pd.DataFrame(rows)

    if not df.empty:
        df.insert(0, "window_id", np.arange(len(df)))

    if verbose:
        elapsed = time.time() - t_start
        print(f"   ✅ Found {len(df):,} contact windows "
              f"in {elapsed:.1f}s")

    return df


# ------------------------------------------------------------
# GAP ANALYSIS — coverage summary per ground station
# (needs rise_tt / set_tt, i.e. the in-memory DataFrame)
# ------------------------------------------------------------

def print_gap_analysis(df, horizon_min=24 * 60, verbose=True):
    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  GAP ANALYSIS — coverage per ground station")
        print(f"{'=' * 60}")

    results = []

    for gs in GROUND_STATIONS:
        gs_name = gs["name"]
        subset = df[df["ground_station"] == gs_name]

        if subset.empty:
            coverage_pct, gap_mins, n_merged = 0.0, horizon_min, 0
        else:
            intervals = sorted(zip(subset["rise_tt"],
                                   subset["set_tt"]))
            merged = [intervals[0]]
            for start, end in intervals[1:]:
                if start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0],
                                  max(merged[-1][1], end))
                else:
                    merged.append((start, end))

            covered = min(
                sum((e - s) * 24 * 60 for s, e in merged),
                horizon_min,
            )
            gap_mins = horizon_min - covered
            coverage_pct = covered / horizon_min * 100
            n_merged = len(merged)

        risk_level = (
            "🔴 HIGH" if coverage_pct < 30 else
            "🟡 MEDIUM" if coverage_pct < 60 else
            "🟢 LOW"
        )

        results.append({
            "ground_station": gs_name,
            "n_windows": n_merged,
            "coverage_pct": round(coverage_pct, 1),
            "gap_mins": round(gap_mins, 0),
            "risk_level": risk_level,
        })

        if verbose:
            print(
                f"\n  📍 {gs_name}"
                f"\n     Merged blocks    : {n_merged}"
                f"\n     Coverage         : {coverage_pct:.1f}%"
                f"\n     Gap time         : {gap_mins:.0f} mins"
                f"\n     Coverage level   : {risk_level}"
            )

    return pd.DataFrame(results)


# ------------------------------------------------------------
# SAVE HELPER
# rise_tt / set_tt are dropped so the CSV stays
# compatible with the current pipeline; rise_utc / set_utc
# carry the absolute time instead.
# ------------------------------------------------------------

def save_windows(df, out_path="data/contact_windows.csv"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df_save = df.drop(columns=["rise_tt", "set_tt"],
                      errors="ignore")
    df_save.to_csv(out_path, index=False)
    print(f"✅ Saved to {out_path} ({len(df_save):,} rows)")


# ------------------------------------------------------------
# TLE LOADER
# ------------------------------------------------------------

def load_tles(path):
    with open(path) as f:
        lines = [l.strip() for l in f.read().splitlines()
                 if l.strip()]

    sats, i = [], 0
    while i < len(lines) - 2:
        if (lines[i + 1].startswith("1 ") and
                lines[i + 2].startswith("2 ")):
            sats.append((lines[i], lines[i + 1], lines[i + 2]))
            i += 3
        else:
            i += 1
    return sats


# ============================================================
# WHEN RUN DIRECTLY
# ============================================================

# All runs made by a plain "python contact_windows.py"
# with no file names: (label, TLE file, windows file).
ALL_RUNS = [
    ("Starlink", "data/satellites.txt",
     "data/contact_windows.csv"),
    ("OneWeb", "data/satellites_oneweb.txt",
     "data/contact_windows_oneweb.csv"),
]


def run_one(tle_path, out_path, hours, limit, workers):
    """One constellation. Exits 1 on failure."""
    if not os.path.exists(tle_path):
        print(f"❌ {tle_path} not found.")
        print("   Please run explore_satellites.py first.")
        sys.exit(1)

    satellites = load_tles(tle_path)
    if limit > 0:
        satellites = satellites[:limit]

    print(f"\n🛰️  Loaded {len(satellites)} satellites "
          f"from {tle_path}")
    print(f"   CPU cores       : {os.cpu_count()}")

    if hours != 24.0:
        print("⚠️  Horizon is not 24 h — the current "
              "feature_engineering.py assumes 24 h.")

    t0_run = time.time()
    df = calculate_windows(satellites, hours=hours,
                           verbose=True, workers=workers)

    if df.empty:
        print("❌ No contact windows found.")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print(f"  Summary")
    print(f"{'=' * 60}")
    print(f"  Windows            : {len(df):,}")
    print(f"  Total runtime      : {time.time() - t0_run:.1f}s")
    print(f"  Mean duration      : {df['duration_min'].mean():.2f} min")
    print(f"  Median duration    : {df['duration_min'].median():.2f} min")
    print(f"  Peak elev (mean)   : {df['peak_elev_deg'].mean():.1f}°")
    print(f"  Peak elev (min/max): {df['peak_elev_deg'].min():.1f}° / "
          f"{df['peak_elev_deg'].max():.1f}°")

    sample = df.iloc[0]
    print(f"\n  Sample window #{int(sample['window_id'])}:")
    print(f"    {sample['satellite']} @ {sample['ground_station']}")
    print(f"    {sample['rise_utc']}  ->  {sample['set_utc']}")
    print(f"    elev  profile: {sample['elev_profile']}")
    print(f"    range profile: {sample['range_km_profile']}")

    print_gap_analysis(df, horizon_min=hours * 60,
                       verbose=True)

    save_windows(df, out_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--tle", default=None,
                        help="one file only; no --tle/--out "
                             "runs Starlink and OneWeb")
    parser.add_argument("--out", default=None)
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS)
    parser.add_argument("--limit", type=int, default=0,
                        help="use only the first N satellites "
                             "(quick test)")
    parser.add_argument("--workers", type=int, default=0,
                        help="0 = auto (cpu_count - 1), "
                             "1 = sequential")
    args = parser.parse_args()

    print("=" * 60)
    print("  SatCacheGuard — Contact Window Calculator ")
    print("=" * 60)

    if args.tle is None and args.out is None:
        runs = ALL_RUNS
    else:
        runs = [("Single run",
                 args.tle or "data/satellites.txt",
                 args.out or "data/contact_windows.csv")]

    for label, tle_path, out_path in runs:
        print(f"\n--- Contact windows: {label} ---")
        run_one(tle_path, out_path, args.hours,
                args.limit, args.workers)
    print(f"\n✅ contact_windows.py complete\n")
