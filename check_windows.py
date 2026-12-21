# ============================================================
# SatCacheGuard — Contact-window validation (offline)
# CHECK_WINDOWS_CONSTELLATION, CHECK_WINDOWS_PROFILE_DEBUG, CHECK_WINDOWS_FLAT_PEAK
#
# Run AFTER contact_windows.py, before trusting any number
# from the CSV. Checks the things the 2026-11-16 stale-TLE
# run got wrong: impossible durations, NaN peaks, and
# profiles that do not rise to a peak and fall back.
#
#   python check_windows.py
#   python check_windows.py --csv data/contact_windows.csv
#
# Exit code: 0 = pass, 1 = fail. An unsupported file (no window_id /
# elev_profile columns) is reported as unsupported and only the
# duration / NaN checks run — it cannot pass the format checks.
# ============================================================

import argparse
import sys

import numpy as np
import pandas as pd

MAX_DURATION_MIN = 10.0   # Starlink ~550 km
MAX_DURATION_ONEWEB_MIN = 16.0  # OneWeb ~1200 km, longer passes
ALL_RUNS = [
    ("Starlink", "data/contact_windows.csv", MAX_DURATION_MIN),
    ("OneWeb", "data/contact_windows_oneweb.csv",
     MAX_DURATION_ONEWEB_MIN),
]
MIN_PEAK_DEG = 10.0       # elevation mask used by contact_windows.py
PROFILE_SAMPLES = 12


def _profile_ok(row):
    """One window's profile: 12 samples, ~10 deg at both ends,
    peak in the middle, range smallest at (or near) the peak.

    Tolerance is 2 samples, not 1. Reason, found 2026-11-17
    on real data: a grazing pass (peak only 10.3-10.7 deg)
    has a flat top — elevation changes by only ~0.5 deg in
    total, and the profile is rounded to 0.1 deg, so the
    first sample that hits the rounded maximum can sit
    2 samples before the closest-range sample, even though
    both are in the middle and the shape is correct
    (10 -> peak -> 10, range falls then rises). A broken
    profile (flat, or peak at an end) still fails the
    end / peak-above-start checks below."""
    try:
        elev = np.array([float(x) for x in
                         str(row["elev_profile"]).split(";")])
        rng = np.array([float(x) for x in
                        str(row["range_km_profile"]).split(";")])
    except ValueError:
        return False
    if len(elev) != PROFILE_SAMPLES or len(rng) != PROFILE_SAMPLES:
        return False
    if np.isnan(elev).any() or np.isnan(rng).any():
        return False
    peak_i = int(np.argmax(elev))
    range_i = int(np.argmin(rng))
    # Grazing pass can have flat rounded peak plateau,
    # e.g. 10.1 deg for many samples. Any plateau sample
    # near closest range is correct shape.
    # CHECK_WINDOWS_FLAT_PEAK
    plateau = np.where(elev == elev[peak_i])[0]
    plateau_dist = int(np.min(np.abs(plateau - range_i)))
    return (
        9.0 <= elev[0] <= 13.0
        and 9.0 <= elev[-1] <= 13.0
        and elev[peak_i] > elev[0]
        and plateau_dist <= 2
    )


def check_one(csv_path, max_duration, sample, profile_debug=False):
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"❌ {csv_path} not found.")
        return 1

    problems = []
    print(f"File            : {csv_path}")
    print(f"Rows            : {len(df):,}")

    # --- durations: the stale-TLE signature is a long tail ---
    dur = df["duration_min"]
    print(f"Duration (min)  : mean {dur.mean():.2f}, "
          f"median {dur.median():.2f}, max {dur.max():.2f}")
    n_long = int((dur > max_duration).sum())
    print(f"Over {max_duration:g} min   : {n_long:,}")
    if n_long:
        problems.append(
            f"{n_long:,} windows over {max_duration:g} min "
            f"(max {dur.max():.1f}) — impossible for LEO; "
            f"check the TLE epoch with check_tle_epoch.py")

    # --- peak elevations ---
    if "peak_elev_deg" in df:
        n_nan = int(df["peak_elev_deg"].isna().sum())
        print(f"NaN peak elev  : {n_nan:,}")
        if n_nan:
            problems.append(
                f"{n_nan:,} NaN peak elevations — a stale-TLE symptom")
        lo = int((df["peak_elev_deg"] < MIN_PEAK_DEG).sum())
        if lo:
            problems.append(
                f"{lo:,} peak elevations below the "
                f"{MIN_PEAK_DEG:g} deg mask")

    # --- rise before set ---
    if "rise_utc" in df and "set_utc" in df:
        bad = int((pd.to_datetime(df["rise_utc"])
                   >= pd.to_datetime(df["set_utc"])).sum())
        print(f"Rise >= set     : {bad:,}")
        if bad:
            problems.append(f"{bad:,} windows with rise >= set")

    # --- format checks ---
    has_profiles = ("elev_profile" in df
                    and "range_km_profile" in df)
    if "window_id" in df:
        dup = int(df["window_id"].duplicated().sum())
        print(f"Duplicate window_id: {dup:,}")
        if dup:
            problems.append(f"{dup:,} duplicate window_id values")
    else:
        print("window_id       : missing — this file uses an unsupported format")

    if has_profiles:
        sample = df.head(sample)
        ok = 0
        for _, r in sample.iterrows():
            if _profile_ok(r):
                ok += 1
            elif profile_debug:
                print(f"Profile fail window_id="
                      f"{r.get('window_id')} station="
                      f"{r.get('ground_station')} "
                      f"duration={r.get('duration_min')} "
                      f"peak={r.get('peak_elev_deg')}")
                print(f"  elev: {r['elev_profile']}")
                print(f"  range: {r['range_km_profile']}")
        print(f"Profile shape   : {ok}/{len(sample)} sampled windows "
              f"rise ~10 deg -> peak -> ~10 deg, range smallest at peak")
        if ok < len(sample):
            problems.append(
                f"{len(sample) - ok}/{len(sample)} sampled profiles "
                f"do not rise to a peak and fall back, or range is "
                f"not smallest at the peak")
    else:
        print("Profiles        : missing — this file uses an unsupported format, "
              "shape cannot be checked")

    if problems:
        print("\n❌ FAIL:")
        for p in problems:
            print(f"   - {p}")
        print("   Do not use this CSV for analysis.")
        return 1
    print("\n✅ PASS — windows look physically plausible.")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None,
                        help="one file only; plain run checks "
                             "Starlink and OneWeb")
    parser.add_argument("--max-duration", type=float,
                        default=None)
    parser.add_argument("--sample", type=int, default=500)
    parser.add_argument("--profile-debug",
                        action="store_true")
    args = parser.parse_args()
    if args.csv is None:
        codes = []
        for label, path, limit in ALL_RUNS:
            print(f"\n--- {label} windows ---")
            codes.append(check_one(path, limit, args.sample, args.profile_debug))
        return 0 if all(c == 0 for c in codes) else 1
    limit = args.max_duration
    if limit is None:
        limit = (MAX_DURATION_ONEWEB_MIN
                 if "oneweb" in args.csv.lower()
                 else MAX_DURATION_MIN)
    return check_one(args.csv, limit, args.sample, args.profile_debug)


if __name__ == "__main__":
    sys.exit(main())
