# ============================================================
# SatCacheGuard — TLE freshness check (offline, stdlib only)
#
# Run BEFORE contact_windows.py. A stale TLE file is the
# exact trap that produced the invalid 260,140-row run on
# 2026-11-16: July 8 TLEs (epoch 26189) used on Nov 16 made
# SGP4 chatter around the 10-degree threshold, giving fake
# passes up to 286.9 min and NaN peak elevations.
#
#   python check_tle_epoch.py
#     No file name: checks BOTH Starlink
#     (data/satellites.txt) and OneWeb
#     (data/satellites_oneweb.txt), in that order,
#     and stops at the worst result.
#   python check_tle_epoch.py --tle data/satellites_starlink.txt
#     One file only.
#
# Exit code: 0 = fresh, 1 = warn (older than --warn-days),
#            2 = stale (older than --max-age-days) — do not run
#            contact_windows.py on a stale file.
# ============================================================

import argparse
import sys
from datetime import datetime, timedelta, timezone


def parse_tle_epoch(line1):
    """Epoch from TLE line 1: year = cols 19-20, day = cols 21-32.

    Two-digit year: 57-99 -> 1957-1999, 00-56 -> 2000-2056.
    Returns an aware UTC datetime, or None if unparseable.
    """
    try:
        year2 = int(line1[18:20])
        day = float(line1[20:32])
    except (ValueError, IndexError):
        return None
    year = 1900 + year2 if year2 >= 57 else 2000 + year2
    base = datetime(year, 1, 1, tzinfo=timezone.utc)
    return base + timedelta(days=day - 1)


def load_epochs(path):
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    epochs = []
    i = 0
    while i < len(lines) - 2:
        if lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            epoch = parse_tle_epoch(lines[i + 1])
            if epoch is not None:
                epochs.append(epoch)
            i += 3
        else:
            i += 1
    return epochs


def check_one(tle_path, warn_days, max_age_days):
    """Check one TLE file. Returns 0 fresh, 1 warn, 2 stale."""
    try:
        epochs = load_epochs(tle_path)
    except FileNotFoundError:
        print(f"❌ {tle_path} not found. Run explore_satellites.py first.")
        return 2
    if not epochs:
        print(f"❌ No parseable TLE epochs in {tle_path}.")
        return 2

    now = datetime.now(timezone.utc)
    epochs.sort()
    median = epochs[len(epochs) // 2]
    age_days = (now - median).total_seconds() / 86400.0
    oldest_age = (now - epochs[0]).total_seconds() / 86400.0
    newest_age = (now - epochs[-1]).total_seconds() / 86400.0
    stale = sum(1 for e in epochs
                if (now - e).total_seconds() / 86400.0 > max_age_days)

    print(f"TLE file      : {tle_path}")
    print(f"Satellites    : {len(epochs):,}")
    print(f"Epoch range   : {epochs[0].date()} .. {epochs[-1].date()}")
    print(f"Median epoch  : {median.strftime('%Y-%m-%d %H:%M UTC')}"
          f"  ({age_days:.1f} days old)")
    print(f"Oldest / newest age: {oldest_age:.1f} / {newest_age:.1f} days")
    print(f"Older than {max_age_days:g} days: {stale:,}")

    if age_days > max_age_days:
        print(f"\n❌ STALE — median TLE is {age_days:.0f} days old.")
        print("   Do NOT run contact_windows.py on this file.")
        print("   Re-run explore_satellites.py and check the download"
              " succeeded (no silent fallback to the saved file).")
        return 2
    if age_days > warn_days:
        print(f"\n⚠️  WARNING — median TLE is {age_days:.1f} days old.")
        print("   Usable, but re-download if you can before a full run.")
        return 1
    print("\n✅ Fresh — safe to run contact_windows.py.")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tle", default=None,
                        help="one file only; no --tle checks "
                             "both Starlink and OneWeb")
    parser.add_argument("--warn-days", type=float, default=3.0,
                        help="warn above this median age (default 3)")
    parser.add_argument("--max-age-days", type=float, default=7.0,
                        help="fail above this median age (default 7)")
    args = parser.parse_args()

    files = [args.tle] if args.tle is not None else [
        "data/satellites.txt",
        "data/satellites_oneweb.txt",
    ]
    worst = 0
    for i, path in enumerate(files):
        if i:
            print()
        code = check_one(path, args.warn_days,
                         args.max_age_days)
        worst = max(worst, code)
    return worst


if __name__ == "__main__":
    sys.exit(main())
