# ============================================================
# SatCacheGuard — Satellite Explorer (multi-constellation)
#
# Downloads one TLE file per constellation from CelesTrak and
# pre-filters to satellites geometrically capable of passing
# over our ground stations.
#
#   python explore_satellites.py
#
# Writes:
#   data/satellites_starlink.txt   dense constellation
#   data/satellites_oneweb.txt     sparse constellation
#   data/satellites.txt            = Starlink (default for
#                                    contact_windows.py --tle)
#   data/tle_info.txt              download date, counts and
#                                    median TLE epoch per group
#                                    (record this with the run)
#
# Download safety:
#   - A failed download never falls back silently to a
#     saved file. The old file is left untouched and the
#     program exits non-zero.
#   - The program prints and records the median TLE epoch per group and
#     refuses to save a group whose median epoch is more than
#     7 days old. Run check_tle_epoch.py to re-verify later.
#
# 2026-11-17 fix — Starlink GP 403:
#   CelesTrak now blocks the big Starlink GP download
#   (gp.php?GROUP=starlink&FORMAT=tle) with HTTP 403, and its
#   usage policy says repeated retries can send your IP to the
#   firewall. So this script tries that link ONCE only.
#   If it fails, it tries ONE other link on the SAME website,
#   CelesTrak's supplemental Starlink file
#   (sup-gp.php?FILE=starlink&FORMAT=tle), which is the same
#   TLE format, same libraries (requests + Skyfield), no new
#   website and no new library. Verified 2026-11-17: it loads,
#   ~10,600 satellites, epochs 2026-11-17, and Skyfield reads
#   its Alpha-5 catalog numbers fine. Which link was used is
#   written in data/tle_info.txt, for run provenance.
#
# Note: the TLE format cannot carry catalog numbers >= 100000
# (CelesTrak, July 2026), so the newest objects may be absent
# from these files. The count in tle_info.txt is the honest
# record of what was actually used.
# ============================================================

import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import requests
from skyfield.api import load, wgs84, EarthSatellite

print("=" * 55)
print("  SatCacheGuard — Satellite Explorer ")
print("=" * 55)

os.makedirs("data", exist_ok=True)

# ------------------------------------------------------------
# GROUND STATIONS — same as contact_windows.py
# ------------------------------------------------------------

GROUND_STATIONS = [
    {"name": "San Jose, CA",      "lat":  37.3382, "lon": -121.8863},
    {"name": "London, UK",        "lat":  51.5074, "lon":   -0.1278},
    {"name": "Tokyo, Japan",      "lat":  35.6762, "lon":  139.6503},
    {"name": "Sydney, Australia", "lat": -33.8688, "lon":  151.2093},
    {"name": "Hyderabad, India",  "lat":  17.3850, "lon":   78.4867},
]

# Dense vs sparse, for the scheduling comparison in the roadmap.
GROUPS = [
    ("starlink", "https://celestrak.org/NORAD/elements/gp.php"
                 "?GROUP=starlink&FORMAT=tle"),
    ("oneweb",   "https://celestrak.org/NORAD/elements/gp.php"
                 "?GROUP=oneweb&FORMAT=tle"),
]

# One fallback link, same website, same TLE format.
# Only used if the main Starlink link is blocked (403).
# Never retried: one try of the main link, one try of this.
FALLBACKS = {
    "starlink": ("supplemental",
                 "https://celestrak.org/NORAD/elements/supplemental/"
                 "sup-gp.php?FILE=starlink&FORMAT=tle"),
}

MAX_TLE_AGE_DAYS = 7.0

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/plain, */*",
}


# ------------------------------------------------------------
# TLE epoch (stdlib — same rule as check_tle_epoch.py)
# ------------------------------------------------------------

def parse_tle_epoch(line1):
    try:
        year2 = int(line1[18:20])
        day = float(line1[20:32])
    except (ValueError, IndexError):
        return None
    year = 1900 + year2 if year2 >= 57 else 2000 + year2
    return (datetime(year, 1, 1, tzinfo=timezone.utc)
            + timedelta(days=day - 1))


def parse_tles(text):
    lines = [line.strip() for line in text.strip().splitlines()
             if line.strip()]
    sats, i = [], 0
    while i < len(lines) - 2:
        if (lines[i + 1].startswith("1 ")
                and lines[i + 2].startswith("2 ")):
            sats.append((lines[i], lines[i + 1], lines[i + 2]))
            i += 3
        else:
            i += 1
    return sats


def median_epoch(sats):
    epochs = [parse_tle_epoch(line1) for _, line1, _ in sats]
    epochs = [e for e in epochs if e is not None]
    if not epochs:
        return None
    epochs.sort()
    return epochs[len(epochs) // 2]


# ------------------------------------------------------------
# STEP 1: Download each constellation separately.
# No silent fallback: a failed group is reported and its old
# file is left untouched.
# ------------------------------------------------------------

downloaded = {}   # group -> (sats, median epoch)
downloaded_source = {}  # group -> "gp" or "supplemental"
failed = []


def try_download(url):
    """One download try. Returns the text, or raises."""
    resp = requests.get(url, headers=HEADERS, timeout=30)
    print(f"   HTTP status: {resp.status_code}")
    if resp.status_code != 200 or len(resp.text) <= 100:
        raise ValueError(
            f"bad response ({resp.status_code}, "
            f"{len(resp.text)} bytes)")
    return resp.text


for group, url in GROUPS:
    print(f"\n📡 Trying: {group} ({url})...")
    text = None
    source = "gp"
    try:
        text = try_download(url)
    except Exception as e:
        print(f"   ❌ Download failed: {e}")
        # Starlink only: one try of the supplemental file on
        # the same website. Do NOT retry the blocked link —
        # CelesTrak says repeated 403s can firewall your IP.
        if group in FALLBACKS:
            fb_name, fb_url = FALLBACKS[group]
            print(f"   Trying the {fb_name} file instead "
                  f"(same website, same TLE format)...")
            print(f"   {fb_url}")
            try:
                text = try_download(fb_url)
                source = fb_name
            except Exception as e2:
                print(f"   ❌ That failed too: {e2}")
        if text is None:
            print(f"   Old data/satellites_{group}.txt left untouched.")
            failed.append(group)
            continue

    sats = parse_tles(text)
    print(f"   ✅ Got {len(sats):,} satellites (source: {source})")
    if not sats:
        print("   ❌ Parsed 0 satellites — not saving.")
        failed.append(group)
        continue

    epoch = median_epoch(sats)
    age = ((datetime.now(timezone.utc) - epoch).total_seconds()
           / 86400.0) if epoch else None
    print(f"   Median TLE epoch: {epoch.strftime('%Y-%m-%d') if epoch else '?'}"
          f"  ({age:.1f} days old)" if age is not None else "")
    if age is not None and age > MAX_TLE_AGE_DAYS:
        print(f"   ❌ Median epoch is {age:.0f} days old — stale.")
        print("   Not saving this group. Check CelesTrak / your "
              "connection and re-run.")
        failed.append(group)
        continue
    downloaded[group] = (sats, epoch)
    downloaded_source[group] = source

if "starlink" not in downloaded:
    print("\n❌ Starlink download failed — nothing was overwritten.")
    print("   Fix the download (check the connection test in")
    print("   test_connections.py) and re-run. Do NOT run")
    print("   contact_windows.py on the old file.")
    sys.exit(1)
if failed:
    print(f"\n⚠️  {', '.join(failed)} failed; continuing with "
          f"{', '.join(downloaded)} only.")

# ------------------------------------------------------------
# STEP 2: Pre-filter by orbital geometry
#
# A satellite can only be visible from a ground station if
# its inclination lets it reach that station's latitude.
# Also drops decayed orbits (sub-satellite altitude < 200 km).
# ------------------------------------------------------------

ts = load.timescale()
now = ts.now()
max_station_lat = max(abs(gs["lat"]) for gs in GROUND_STATIONS)
lat_margin = 10.0

kept = {}
for group, (sats, epoch) in downloaded.items():
    kept_sats, filtered_out = [], 0
    for name, line1, line2 in sats:
        try:
            sat = EarthSatellite(line1, line2, name, ts)
            inclination = float(line2[8:16].strip())
            if inclination < (max_station_lat - lat_margin):
                filtered_out += 1
                continue
            sub = wgs84.subpoint(sat.at(now))
            if sub.elevation.km < 200:
                filtered_out += 1
                continue
            kept_sats.append((name, line1, line2))
        except Exception:
            filtered_out += 1
            continue
    kept[group] = kept_sats
    print(f"\n{group}: parsed {len(sats):,}, filtered out "
          f"{filtered_out:,}, kept {len(kept_sats):,}")

# ------------------------------------------------------------
# STEP 3: Save one file per constellation (+ Starlink as the
# default satellites.txt) and a manifest for run provenance.
# ------------------------------------------------------------

manifest = [
    "SatCacheGuard — TLE manifest",
    f"Downloaded (UTC): "
    f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}",
    "",
]
for group, sats in kept.items():
    text = "".join(f"{n}\n{l1}\n{l2}\n" for n, l1, l2 in sats)
    path = f"data/satellites_{group}.txt"
    with open(path, "w") as f:
        f.write(text)
    epoch = downloaded[group][1]
    manifest.append(
        f"{group}: {len(sats):,} satellites, "
        f"median TLE epoch "
        f"{epoch.strftime('%Y-%m-%d') if epoch else '?'}"
        f" (file: {path}, source: "
        f"{downloaded_source.get(group, '?')})")
    print(f"✅ Saved {len(sats):,} satellites to {path}")

with open("data/satellites.txt", "w") as f:
    f.write("".join(f"{n}\n{l1}\n{l2}\n"
                    for n, l1, l2 in kept["starlink"]))
print("✅ data/satellites.txt = Starlink (default for "
      "contact_windows.py)")

with open("data/tle_info.txt", "w") as f:
    f.write("\n".join(manifest) + "\n")
print("✅ Wrote data/tle_info.txt — keep it with the run.")

# ------------------------------------------------------------
# STEP 4: Sample positions of the first 5 Starlink satellites
# ------------------------------------------------------------

print(f"\n{'=' * 55}")
print("  Sample — first 5 Starlink positions")
print(f"{'=' * 55}")
for name, line1, line2 in kept["starlink"][:5]:
    sat = EarthSatellite(line1, line2, name, ts)
    sub = wgs84.subpoint(sat.at(now))
    print(f"  {name:<22} {sub.latitude.degrees:>7.2f}° "
          f"{sub.longitude.degrees:>9.2f}° "
          f"{sub.elevation.km:>8.1f} km "
          f"{float(line2[8:16].strip()):>6.1f}° incl")

print("\n✅ explore_satellites.py complete")
print("   Next: python check_tle_epoch.py")
print("   Then: python contact_windows.py --limit 200 "
      "--workers 0 --out data/test_windows.csv\n")
