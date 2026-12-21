# SatCacheGuard — CARBON_DELIVERED_CAP
# SatCacheGuard — Carbon reporting ( reporting only)
#
# Purpose: report the estimated carbon cost of the jobs the
# scheduler already ran. This file does NOT change which
# passes the scheduler picks, and it does NOT change any
# job outcome. The scheduler stays earliest-first; carbon
# is reported after the fact, nothing more.
#
# Carbon uses one consistent grid source for every station.
#
# Energy per GB — a stated assumption, with a range:
#   Central 0.06 kWh/GB: Aslan et al. (2018),
#   "Electricity Intensity of Internet Data
#   Transmission", Journal of Industrial Ecology,
#   0.06 kWh/GB for 2015, fixed-line core + access
#   networks. Low 0.02 and high 0.20 kWh/GB bracket
#   the range in the literature, they are not new
#   measurements. The 2015 value is old and the
#   authors found intensity halving about every
#   2 years, so 0.06 is likely an overestimate for
#   2026 — report the range, never one number alone.
#   This is a fixed-line proxy, not a measured
#   satellite ground-station power draw. Satellite
#   solar power and launch / embodied carbon are
#   excluded. This boundary is documented in the README.
#
# Libraries: pandas + stdlib only, the same as the
# other project files. No network, no new library.
#
# Usage:
#   python carbon.py --self-test
#   python carbon.py --in data/schedule_results_rain.csv \
#       --out data/carbon_results.csv
#   (Use explicit --in / --out for OneWeb / Ka runs,
#    as with the other steps, so files are not
#    overwritten.)
#
# Output: one row per scheduler job, with the input
# columns kept, plus grid intensity, energy, and
# carbon (central, low, high). The printed summary
# is the result to report; the CSV is the audit trail.

import argparse
import sys

import numpy as np
import pandas as pd

# Station -> (country, grid intensity gCO2e/kWh).
# Ember Yearly Electricity Data, 2024, full-lifecycle,
# national annual average. Same source and basis for
# every station. No live API, no diurnal multiplier.
GRID_INTENSITY = {
    "San Jose": ("United States", 384.0),
    "London": ("United Kingdom", 216.0),
    "Tokyo": ("Japan", 484.0),
    "Sydney": ("Australia", 549.0),
    "Hyderabad": ("India", 707.0),
}

DEFAULT_ENERGY_KWH_PER_GB = 0.06
DEFAULT_ENERGY_LOW_KWH_PER_GB = 0.02
DEFAULT_ENERGY_HIGH_KWH_PER_GB = 0.20


def _normalize_station(name):
    """Real files use 'Hyderabad, India', 'San Jose, CA',
    and so on. The grid table uses the short name, so
    take the part before the comma. Short names pass
    through unchanged."""
    return str(name).split(",")[0].strip()


def add_carbon(df, energy=DEFAULT_ENERGY_KWH_PER_GB,
               energy_low=DEFAULT_ENERGY_LOW_KWH_PER_GB,
               energy_high=DEFAULT_ENERGY_HIGH_KWH_PER_GB):
    """Add carbon columns to a scheduler results frame.

    Raises ValueError for an unknown station instead of
    silently using 0: a missing intensity must stop the
    run, not produce a clean-looking zero.
    """
    need = ["ground_station", "size_gb", "success",
            "capacity_gb"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing columns (is this a scheduler "
            f"results file?): {missing}")
    if df.empty:
        raise ValueError("input file has 0 rows")
    unknown = sorted(set(
        _normalize_station(s) for s in df["ground_station"])
        - set(GRID_INTENSITY))
    if unknown:
        raise ValueError(
            f"unknown ground station(s): {unknown}; "
            f"known stations are {sorted(GRID_INTENSITY)}")

    out = df.copy()
    out["station_short"] = out["ground_station"].map(
        _normalize_station)
    out["grid_country"] = out["station_short"].map(
        lambda s: GRID_INTENSITY[s][0])
    out["grid_intensity_gco2e_per_kwh"] = out[
        "station_short"].map(lambda s: GRID_INTENSITY[s][1])
    # Delivered useful data is capped at job size D.
    # Whole-pass overshoot capacity is not cache data
    # delivered. Failed jobs count partial capacity.
    # CARBON_DELIVERED_CAP
    out["delivered_gb"] = np.minimum(
        out["capacity_gb"].astype(float),
        out["size_gb"].astype(float))
    out["energy_kwh"] = out["delivered_gb"] * energy
    out["carbon_g"] = (out["energy_kwh"]
                       * out["grid_intensity_gco2e_per_kwh"])
    out["carbon_g_low"] = (out["delivered_gb"] * energy_low
                           * out["grid_intensity_gco2e_per_kwh"])
    out["carbon_g_high"] = (out["delivered_gb"] * energy_high
                            * out["grid_intensity_gco2e_per_kwh"])
    out["carbon_per_gb_g"] = (energy
                              * out["grid_intensity_gco2e_per_kwh"])
    return out


def self_test():
    """Synthetic check with hand-computed numbers.

    London, 14 GB delivered (15 GB capacity capped): 14 x 0.06 x 216 = 181.4 g.
    Hyderabad, 14 GB delivered: 14 x 0.06 x 707 = 593.9 g.
    Ratio must be 707 / 216 = 3.273, the grid ratio.
    """
    rows = [
        {"ground_station": "London", "size_gb": 14.0,
         "success": 1, "capacity_gb": 15.0},
        {"ground_station": "Hyderabad", "size_gb": 14.0,
         "success": 1, "capacity_gb": 15.0},
        {"ground_station": "San Jose", "size_gb": 50.0,
         "success": 0, "capacity_gb": 20.0},
    ]
    out = add_carbon(pd.DataFrame(rows))
    london = float(out.iloc[0]["carbon_g"])
    hyderabad = float(out.iloc[1]["carbon_g"])
    san_jose = float(out.iloc[2]["carbon_g"])
    print("Self-test: 3 synthetic scheduler jobs")
    print(f"  London carbon:    {london:.1f} g (expect 181.4)")
    print(f"  Hyderabad carbon: {hyderabad:.1f} g (expect 593.9)")
    print(f"  San Jose (failed, 20 GB delivered): "
          f"{san_jose:.1f} g (expect 460.8)")
    print(f"  Hyderabad / London ratio: "
          f"{hyderabad / london:.3f} (expect 3.273)")
    assert abs(london - 181.44) < 0.01
    assert abs(hyderabad - 593.88) < 0.01
    assert abs(san_jose - 460.8) < 0.01
    assert abs(hyderabad / london - 707.0 / 216.0) < 0.001
    assert float(out.iloc[0]["carbon_per_gb_g"]) == 0.06 * 216.0
    assert float(out.iloc[0]["carbon_g_low"]) == 14.0 * 0.02 * 216.0
    assert float(out.iloc[0]["carbon_g_high"]) == 14.0 * 0.20 * 216.0
    # Real files use full names like 'Hyderabad, India':
    # they must give the same carbon as the short name.
    full = add_carbon(pd.DataFrame([{
        "ground_station": "Hyderabad, India", "size_gb": 14.0,
        "success": 1, "capacity_gb": 15.0}]))
    assert abs(float(full.iloc[0]["carbon_g"]) - 593.88) < 0.01
    print("  Full station name 'Hyderabad, India': same 593.9 g")
    print("  ✅ Self-test PASSED")
    return 0


# All runs made by a plain "python carbon.py" with no
# file names: (label, scheduler file, carbon file).
# A run is skipped, with a plain reason, if its
# scheduler file does not exist yet. Skipped runs do
# not stop the other runs.
ALL_RUNS = [
    ("Starlink Ku, clear sky",
     "data/schedule_results.csv", "data/carbon_results.csv"),
    ("Starlink Ku, rain",
     "data/schedule_results_rain.csv",
     "data/carbon_results_rain.csv"),
    ("Starlink Ka, clear sky",
     "data/schedule_results_ka.csv",
     "data/carbon_results_ka.csv"),
    ("Starlink Ka, rain",
     "data/schedule_results_ka_rain.csv",
     "data/carbon_results_ka_rain.csv"),
    ("OneWeb Ku, clear sky",
     "data/schedule_results_oneweb.csv",
     "data/carbon_results_oneweb.csv"),
    ("OneWeb Ku, rain",
     "data/schedule_results_oneweb_rain.csv",
     "data/carbon_results_oneweb_rain.csv"),
]


def run_one(inp, out, energy, energy_low, energy_high):
    """One carbon report. Returns 0, 1, or 2 if skipped."""
    import os
    if not os.path.exists(inp):
        print(f"SKIPPED: {inp} does not exist yet — "
              f"run scheduler.py first.")
        return 2
    try:
        df = pd.read_csv(inp)
    except FileNotFoundError:
        print(f"❌ {inp} not found.")
        return 1
    try:
        out_df = add_carbon(df, energy, energy_low, energy_high)
    except ValueError as e:
        print(f"❌ {e}")
        return 1

    print("=" * 60)
    print("  SatCacheGuard — Carbon reporting ")
    print("=" * 60)
    print("  Reporting only: scheduler choices unchanged.")
    print(f"  Energy: central {energy:g} "
          f"kWh/GB (range {energy_low:g}-"
          f"{energy_high:g}); grid: Ember 2024 "
          f"annual average, same source all stations.")
    print(f"  Jobs: {len(out_df)}")
    for gs, sub in out_df.groupby("ground_station"):
        print(f"  {gs} ({sub.iloc[0]['grid_country']}, "
              f"{sub.iloc[0]['grid_intensity_gco2e_per_kwh']:.0f} "
              f"g/kWh): {len(sub)} jobs, success "
              f"{100 * sub['success'].mean():.1f}%, mean "
              f"carbon {sub['carbon_g'].mean():.1f} g/job "
              f"({sub['carbon_g_low'].mean():.1f}-"
              f"{sub['carbon_g_high'].mean():.1f} g range), "
              f"{sub['carbon_per_gb_g'].iloc[0]:.2f} g/GB")
    print(f"  Total carbon (central): "
          f"{out_df['carbon_g'].sum():.1f} g "
          f"({out_df['carbon_g'].sum() / 1000:.3f} kg), "
          f"range {out_df['carbon_g_low'].sum():.1f}-"
          f"{out_df['carbon_g_high'].sum():.1f} g")
    out_df.to_csv(out, index=False)
    print(f"  ✅ Saved to {out} ({len(out_df)} rows)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default=None,
                        help="one report only; no --in/--out "
                             "reports Starlink/OneWeb, "
                             "clear/rain")
    parser.add_argument("--out", default=None)
    parser.add_argument("--energy-kwh-per-gb", type=float,
                        default=DEFAULT_ENERGY_KWH_PER_GB)
    parser.add_argument("--energy-low", type=float,
                        default=DEFAULT_ENERGY_LOW_KWH_PER_GB)
    parser.add_argument("--energy-high", type=float,
                        default=DEFAULT_ENERGY_HIGH_KWH_PER_GB)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not (0 < args.energy_low <= args.energy_kwh_per_gb
            <= args.energy_high):
        print("❌ energy values must satisfy "
              "low <= central <= high, all above 0")
        return 1

    if args.inp is None and args.out is None:
        runs = [(label, inp, out)
                for label, inp, out in ALL_RUNS]
    else:
        runs = [("Single report",
                 args.inp or "data/schedule_results.csv",
                 args.out or "data/carbon_results.csv")]

    skipped = []
    for label, inp, out in runs:
        print(f"\n--- {label} ---")
        code = run_one(inp, out, args.energy_kwh_per_gb,
                       args.energy_low, args.energy_high)
        if code == 2:
            skipped.append(label)
            continue
        if code != 0:
            print(f"❌ Stopped at: {label}")
            return code
    if skipped:
        print(f"\nSkipped {len(skipped)} report(s) whose "
              f"scheduler file does not exist yet:")
        for label in skipped:
            print(f"  - {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
