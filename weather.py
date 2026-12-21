# ============================================================
# SatCacheGuard — Weather (rain fade, per-pass capacity)
#
# Reads data/link_capacity.csv (every pass with its
# clear-sky capacity C in GB, from link_budget.py) and
# works out, for every pass, how much rain lowers C.
# Output is data/link_capacity_rain.csv, which has the
# same rows plus rain columns. Re-run scheduler.py on
# that file to see sync completion fall in rain.
#
# How it works, in plain words:
#   1. FETCH (network, run once): for each ground station,
#      download hourly precipitation for the exact dates
#      in link_capacity.csv, from the Open-Meteo Archive
#      API (free, no key, ERA5 reanalysis). Save it to
#      data/weather_hourly.csv, one row per station per
#      hour, with the FULL UTC time
#      ("2026-11-17T22:00:00Z"), never just the hour.
#   2. APPLY (no network): for each pass, take the rain
#      rate for its station at the hour its rise falls in,
#      work out the rain loss in dB for each of its 12
#      profile samples, and re-run the same Shannon
#      capacity formula link_budget.py used, with that
#      loss added. Clear-sky C and rain C stay in
#      separate columns, so both can be checked.
#
# Rain alignment rules:
#   - Rain is keyed by ground station and full UTC hour.
#   - A missing weather hour stops the run with an error;
#     it is never silently set to zero.
#   - Output rows keep the input window_id and order.
#   - ITU coefficients are matched to each band and
#     polarization, then averaged for circular polarization.
#
# Rain model (simple, stated, checkable):
#   Specific attenuation (ITU-R P.838-3):
#       gamma = k * R^alpha   (dB/km)
#     R = rain rate in mm/h (hourly precipitation).
#     Ku 12 GHz: kH 0.02386, alphaH 1.1825;
#                kV 0.02455, alphaV 1.1216
#       -> circular average k = 0.02421, alpha = 1.1521
#     Ka 18.2 GHz: log-interpolated from the P.838-3
#       Table 5 values at 18 and 19 GHz
#       -> k = 0.0758, alpha = 1.040
#   Slant path through rain, per sample:
#       L = hR / sin(elevation), capped at 20 km
#     hR = rain height, from ITU-R P.839-2 (simplified
#     latitude model) + 0.36 km (P.839-3 melting layer):
#       h0 = 5.0 km if |latitude| <= 23 deg,
#       h0 = 5.0 - 0.075 * (|lat| - 23) if |lat| > 23
#       hR = h0 + 0.36
#     That gives: San Jose 4.28, London 3.22,
#     Tokyo 4.41, Sydney 4.54, Hyderabad 5.36 km.
#     This is a latitude average, not the P.839-4 grid
#     map for the exact site.
#   Attenuation per sample: A = gamma * L (dB).
#     The rate then falls smoothly (Shannon, as in
#     link_budget.py). There is no fixed dB cut and no
#     pass is set to zero by rain alone.
#
# What this file does NOT do (on purpose):
#   - No forecast. The contact windows are in the past
#     (17-18 Nov 2026), so a forecast for "today" would
#     be the wrong days. The Archive API is the right
#     source for past dates; it was checked live on
#     2026-11-19 and returns 17-18 Nov precipitation.
#     Archive values are ERA5 reanalysis for a 0.25
#     degree grid cell, not a rain gauge at the station
#     — a cell average, smoother than point rain.
#   - No carbon, no machine learning. This file only
#     lowers C for rain.
#   - The --fetch step is the ONLY network step. The
#     --apply step, link_budget.py and scheduler.py
#     never touch the network, so a hung download can
#     never stall a capacity or scheduler run.
#
# Run:
#   python weather.py --self-test
#   python weather.py --fetch
#   python weather.py --in data/test_capacity.csv --out data/test_capacity_rain.csv
#   python weather.py
#   python scheduler.py --in data/link_capacity_rain_sched.csv
#     --out data/schedule_results_rain.csv
#   That second file is written by weather.py too (see
#   --sched-out): it is the same as link_capacity_rain.csv
#   but with capacity_rain_gb copied into capacity_gb,
#   because scheduler.py reads that column name.
#   Nothing in the original file is overwritten.
#
# Uses only numpy, pandas, requests and the standard
# library — the same libraries as the rest of the project.
# ============================================================

import argparse
import sys

import numpy as np
import pandas as pd
import requests

from link_budget import (
    BANDS,
    EIRP_DBW,
    GT_DBK,
    EFFICIENCY,
    MAX_SE_BPS_HZ,
    SENSITIVITY_DB,
    capacity_for_ranges,
    slant_range_km,
    _parse_profiles,
)

# ------------------------------------------------------------
# CONFIGURATION — change these, or use the --flags below.
# Every value is printed in the summary, so results can
# quote exactly what was used.
# ------------------------------------------------------------

STATION_COORDS = {
    # Must match contact_windows.py GROUND_STATIONS exactly.
    "San Jose, CA": {"lat": 37.3382, "lon": -121.8863},
    "London, UK": {"lat": 51.5074, "lon": -0.1278},
    "Tokyo, Japan": {"lat": 35.6762, "lon": 139.6503},
    "Sydney, Australia": {"lat": -33.8688, "lon": 151.2093},
    "Hyderabad, India": {"lat": 17.3850, "lon": 78.4867},
}

# ITU-R P.838-3, Table 5, circular-polarisation average
# (mean of the H and V pairs). Ku is the link_budget.py
# default band; Ka is the gateway band (see that file).
ITU_COEFFS = {
    "ku": {"freq_ghz": 12.0, "k": 0.02421, "alpha": 1.1521},
    "ka": {"freq_ghz": 18.2, "k": 0.0758, "alpha": 1.040},
}

MAX_SLANT_PATH_KM = 20.0   # cap on hR / sin(elev)

RAIN_SEVERITY = {
    # Severity thresholds on the MEAN
    # attenuation over the 12 samples of a pass.
    "none": 0.0,      # < 0.5 dB — negligible
    "light": 0.5,     # 0.5-2 dB — minor
    "moderate": 2.0,  # 2-5 dB — noticeable
    "heavy": 5.0,     # > 5 dB — significant
}

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
# WEATHER_FORECAST_NO_WAIT: forecast rain, no archive wait.
# previous_day1 = forecast made 24 hours before the rain
# hour. This is the decision-time forecast for ML, and
# the quick no-wait rain for a fresh run. It is NOT
# actual rain and must never be labelled as actual.
PREVIOUS_RUNS_URL = \
    "https://previous-runs-api.open-meteo.com/v1/forecast"
WEATHER_SOURCES = {
    "archive": {
        "url": ARCHIVE_URL,
        "variable": "precipitation",
        "label": "Open-Meteo Archive API (actual rain, "
                 "ERA5 reanalysis, 0.25 deg cell)",
        "source_value": "archive",
    },
    "forecast": {
        "url": PREVIOUS_RUNS_URL,
        "variable": "precipitation_previous_day1",
        "label": "Open-Meteo Previous Runs API "
                 "(FORECAST rain made 24 h before, "
                 "previous_day1; not actual rain)",
        "source_value": "forecast_previous_day1",
    },
}


# ------------------------------------------------------------
# FORMULAS
# ------------------------------------------------------------

def itu_gamma_db_per_km(rain_rate_mmhr, band="ku"):
    """Specific attenuation, ITU-R P.838-3: gamma = k*R^alpha."""
    c = ITU_COEFFS[band]
    if rain_rate_mmhr <= 0:
        return 0.0
    return c["k"] * (float(rain_rate_mmhr) ** c["alpha"])


def rain_height_km(lat_deg):
    """Mean rain height, ITU-R P.839-2 simplified latitude
    model + 0.36 km melting layer (P.839-3)."""
    a = abs(float(lat_deg))
    h0 = 5.0 if a <= 23.0 else 5.0 - 0.075 * (a - 23.0)
    return h0 + 0.36


def slant_path_km(elev_deg, height_km):
    """Path length through the rain layer at this elevation."""
    el = max(float(elev_deg), 5.0)
    path = height_km / np.sin(np.radians(el))
    return min(float(path), MAX_SLANT_PATH_KM)


def severity_for(atten_db):
    """Rain severity from mean attenuation."""
    if atten_db < RAIN_SEVERITY["light"]:
        return "none"
    if atten_db < RAIN_SEVERITY["moderate"]:
        return "light"
    if atten_db < RAIN_SEVERITY["heavy"]:
        return "moderate"
    return "heavy"


# ------------------------------------------------------------
# FETCH — the only network step. Run once, save the CSV.
# ------------------------------------------------------------

def fetch_weather(df, out_path="data/weather_hourly.csv",
                  verbose=True, source="archive"):
    """Download hourly precipitation for the dates in df
    (from its rise_utc column) and save weather_hourly.csv.
    Raises / exits non-zero on any failure — a failed
    fetch must never silently become 0 mm/h."""
    need = ["ground_station", "rise_utc"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing columns (is this link_capacity.csv?): "
            f"{missing}")
    if df.empty:
        raise ValueError("input file has 0 rows")

    rise = pd.to_datetime(df["rise_utc"])
    start_date = rise.min().date().isoformat()
    end_date = rise.max().date().isoformat()
    if verbose:
        print(f"  Dates in file   : {start_date} to {end_date}")
        print(f"  Source          : "
              f"{WEATHER_SOURCES[source]['label']}")

    rows = []
    for gs_name, coords in STATION_COORDS.items():
        if gs_name not in set(df["ground_station"]):
            continue
        params = {
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": WEATHER_SOURCES[source]["variable"],
            "timezone": "UTC",
        }
        try:
            resp = requests.get(WEATHER_SOURCES[source]["url"], params=params,
                                timeout=30)
        except Exception as e:
            raise ValueError(
                f"weather fetch failed for {gs_name}: {e} — "
                f"nothing was saved, try again later")
        if resp.status_code != 200:
            raise ValueError(
                f"weather fetch failed for {gs_name}: "
                f"HTTP {resp.status_code} — nothing was saved")
        data = resp.json()
        if "error" in data:
            raise ValueError(
                f"weather fetch failed for {gs_name}: "
                f"{data['error']} — nothing was saved")
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        precip = hourly.get(WEATHER_SOURCES[source]["variable"], [])
        if not times or len(times) != len(precip):
            raise ValueError(
                f"weather fetch for {gs_name} returned "
                f"unusable data — nothing was saved")
        if any(p is None for p in precip):
            raise ValueError(
                f"weather fetch for {gs_name} has missing "
                f"hours — nothing was saved, do not fill 0")
        for t_str, p in zip(times, precip):
            # Archive time is "2026-11-17T22:00" (no Z).
            # Store the full UTC timestamp, with seconds
            # and Z, so the date can never be lost.
            ts = pd.Timestamp(t_str, tz="UTC")
            rows.append({
                "ground_station": gs_name,
                "time_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "precipitation_mm": float(p),
                "source": WEATHER_SOURCES[source][
                    "source_value"],
            })
        if verbose:
            wet = sum(1 for p in precip if p > 0)
            print(f"   {gs_name:<20} {len(times)} hours, "
                  f"max {max(precip):.1f} mm/h, "
                  f"total {sum(precip):.1f} mm, "
                  f"{wet} wet hours")
    out = pd.DataFrame(rows).sort_values(
        ["ground_station", "time_utc"])
    out.to_csv(out_path, index=False)
    print(f"  ✅ Saved to {out_path} ({len(out):,} rows)")
    return out


# ------------------------------------------------------------
# APPLY — offline. Join by (station, full UTC hour).
# ------------------------------------------------------------

def load_weather(path):
    """weather_hourly.csv -> dict {(station, hour): mm/h}.
    The key is the FULL UTC hour, not the hour of day."""
    w = pd.read_csv(path)
    need = ["ground_station", "time_utc", "precipitation_mm"]
    missing = [c for c in need if c not in w.columns]
    if missing:
        raise ValueError(
            f"missing columns in {path}: {missing}")
    w["time_utc"] = pd.to_datetime(w["time_utc"], utc=True)
    if w["precipitation_mm"].isna().any():
        raise ValueError(
            f"{path} has missing precipitation values — "
            f"re-run --fetch, do not fill 0")
    if (w["precipitation_mm"] < 0).any():
        raise ValueError(f"{path} has negative precipitation")
    return {(r["ground_station"], r["time_utc"]): float(
        r["precipitation_mm"])
        for _, r in w.iterrows()}


def add_rain(df, weather, band="ku", freq_ghz=None,
             bandwidth_mhz=None, eirp_dbw=EIRP_DBW,
             gt_dbk=GT_DBK):
    """Add rain columns + rain capacity to a link_capacity
    DataFrame. weather is the dict from load_weather().
    Raises ValueError (plain message) if any pass has no
    weather hour — never silently 0."""
    need = ["window_id", "ground_station", "rise_utc",
            "duration_min", "range_km_profile", "elev_profile",
            "capacity_gb"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing columns (is this link_capacity.csv?): "
            f"{missing}")
    if df.empty:
        raise ValueError("input file has 0 rows")

    band_cfg = BANDS[band]
    freq = freq_ghz if freq_ghz is not None \
        else band_cfg["freq_ghz"]
    bw = bandwidth_mhz if bandwidth_mhz is not None \
        else band_cfg["bandwidth_mhz"]
    # ITU coefficients are tabulated at the band frequency;
    # for Ka use the 18.2 GHz interpolated pair.
    itu = ITU_COEFFS[band]

    df = df.copy()
    df["rise_utc"] = pd.to_datetime(df["rise_utc"], utc=True)
    elev = _parse_profiles(df["elev_profile"])
    rng = _parse_profiles(df["range_km_profile"])
    if rng.shape != elev.shape:
        raise ValueError(
            f"elev and range profiles have different shapes: "
            f"{elev.shape} vs {rng.shape}")

    # Rain rate per pass: the hour its rise falls in.
    # Key is (station, full UTC hour) — the date matters.
    hours = df["rise_utc"].dt.floor("h")
    rates = np.zeros(len(df), dtype=float)
    missing_keys = []
    n_missing = 0
    for i, (gs, h) in enumerate(zip(df["ground_station"],
                                    hours)):
        key = (gs, h)
        if key not in weather:
            n_missing += 1
            if len(missing_keys) < 5:
                missing_keys.append(
                    f"{gs} {h.strftime('%Y-%m-%dT%H:%M:%SZ')}")
            continue
        rates[i] = weather[key]
    if missing_keys:
        raise ValueError(
            f"weather is missing for {n_missing:,} passes — "
            f"first missing hours: "
            f"{'; '.join(missing_keys)}. Re-run --fetch for "
            f"the dates in this file; do not fill 0.")

    # Attenuation per sample: gamma(R) * hR / sin(elev).
    # Same R for all 12 samples of a pass (hourly rain),
    # different path per sample (elevation changes).
    gamma = np.where(
        rates > 0,
        itu["k"] * np.power(np.maximum(rates, 0.0),
                            itu["alpha"]),
        0.0)                                   # (n_passes,)
    heights = np.array([
        rain_height_km(STATION_COORDS[gs]["lat"])
        for gs in df["ground_station"]])       # (n_passes,)
    elev_safe = np.maximum(elev, 5.0)
    path = np.minimum(
        heights[:, None] / np.sin(np.radians(elev_safe)),
        MAX_SLANT_PATH_KM)                     # (n, samples)
    atten = gamma[:, None] * path              # (n, samples) dB

    # Re-run the SAME Shannon capacity formula as
    # link_budget.py, with rain loss as atmosphere loss.
    dur = df["duration_min"].to_numpy(dtype=float)
    rain = capacity_for_ranges(
        rng, dur, freq, bw, eirp_dbw, gt_dbk,
        EFFICIENCY, MAX_SE_BPS_HZ, atmos_db=atten)
    lo = capacity_for_ranges(
        rng, dur, freq, bw, eirp_dbw - SENSITIVITY_DB, gt_dbk,
        EFFICIENCY, MAX_SE_BPS_HZ, atmos_db=atten)["capacity_gb"]
    hi = capacity_for_ranges(
        rng, dur, freq, bw, eirp_dbw + SENSITIVITY_DB, gt_dbk,
        EFFICIENCY, MAX_SE_BPS_HZ, atmos_db=atten)["capacity_gb"]

    df["rainfall_rate_mmhr"] = np.round(rates, 1)
    df["rain_attenuation_db"] = np.round(atten.mean(axis=1), 2)
    df["rain_attenuation_max_db"] = np.round(
        atten.max(axis=1), 2)
    df["rain_severity"] = [severity_for(a)
                           for a in atten.mean(axis=1)]
    df["capacity_rain_gb"] = np.round(rain["capacity_gb"], 3)
    df["capacity_rain_gb_minus3db"] = np.round(lo, 3)
    df["capacity_rain_gb_plus3db"] = np.round(hi, 3)
    df["mean_rate_rain_mbps"] = np.round(
        rain["mean_rate_mbps"], 1)
    return df


# ------------------------------------------------------------
# SELF-TEST — run this before the real file. No network.
# Hand-built numbers, so the answer is known in advance.
# ------------------------------------------------------------

def self_test():
    print("Self-test: ITU rain formulas + capacity, no network")
    # 1. Specific attenuation, Ku 12 GHz (P.838-3 average).
    g10 = itu_gamma_db_per_km(10.0, "ku")
    print(f"  gamma Ku, R=10 mm/h : {g10:.3f} dB/km "
          f"(expect ~0.344)")
    assert abs(g10 - 0.344) < 0.01, f"Ku gamma wrong: {g10}"
    assert itu_gamma_db_per_km(0.0, "ku") == 0.0
    g10ka = itu_gamma_db_per_km(10.0, "ka")
    print(f"  gamma Ka, R=10 mm/h : {g10ka:.3f} dB/km "
          f"(expect ~0.831)")
    assert abs(g10ka - 0.831) < 0.02, f"Ka gamma wrong: {g10ka}"
    assert g10ka > g10, "Ka must fade more than Ku at same rain"

    # 2. Rain height, P.839-2 latitude model + 0.36 km.
    for gs, expect in [("San Jose, CA", 4.28),
                       ("London, UK", 3.22),
                       ("Hyderabad, India", 5.36)]:
        h = rain_height_km(STATION_COORDS[gs]["lat"])
        print(f"  rain height {gs:<18} {h:.2f} km "
              f"(expect {expect})")
        assert abs(h - expect) < 0.02, f"rain height {gs}: {h}"

    # 3. Slant path + attenuation on a typical pass.
    h_sj = rain_height_km(37.3382)
    path = slant_path_km(36.8, h_sj)
    atten = g10 * path
    print(f"  R=10, peak 36.8 deg : path {path:.2f} km, "
          f"atten {atten:.2f} dB (expect ~2.46 dB)")
    assert abs(atten - 2.46) < 0.05
    graz = g10 * slant_path_km(10.5, h_sj)
    print(f"  R=10, grazing 10.5 deg: atten {graz:.2f} dB "
          f"(expect ~6.87 dB)")
    assert graz > atten, "grazing pass must fade more"

    # 4. Capacity: same synthetic pass, dry vs R=10 rain.
    # Dry must equal the clear-sky capacity exactly;
    # rain must lower it, never to zero.
    n = 12
    elev = 10.0 + (36.8 - 10.0) * np.sin(
        np.pi * np.arange(n) / (n - 1))
    rng = slant_range_km(elev)[None, :]
    clear = capacity_for_ranges(
        rng, np.array([5.89]), 12.0, 250.0)["capacity_gb"][0]
    atten_arr = np.full((1, n), atten)
    rainy = capacity_for_ranges(
        rng, np.array([5.89]), 12.0, 250.0,
        atmos_db=atten_arr)["capacity_gb"][0]
    print(f"  synthetic typical pass: clear {clear:.2f} GB, "
          f"R=10 rain {rainy:.2f} GB")
    assert 0 < rainy < clear, \
        f"rain must lower capacity: clear {clear}, rain {rainy}"

    # 5. Alignment test: two passes at the same
    # hour of day on DIFFERENT dates must get different
    # rain. Hour-only keys would give them the same.
    weather = {
        ("San Jose, CA",
         pd.Timestamp("2026-11-17T22:00:00Z")): 10.0,
        ("San Jose, CA",
         pd.Timestamp("2026-11-18T22:00:00Z")): 0.0,
    }
    test_df = pd.DataFrame({
        "window_id": [0, 1],
        "ground_station": ["San Jose, CA", "San Jose, CA"],
        "rise_utc": ["2026-11-17T22:03:00Z",
                     "2026-11-18T22:03:00Z"],
        "duration_min": [5.89, 5.89],
        "range_km_profile": [";".join(f"{x:.1f}" for x in
                                      slant_range_km(elev))] * 2,
        "elev_profile": [";".join(f"{x:.1f}" for x in elev)] * 2,
        "capacity_gb": [clear, clear],
    })
    out = add_rain(test_df, weather, band="ku")
    r0, r1 = out["rainfall_rate_mmhr"].tolist()
    print(f"  date test: 17 Nov rate {r0} mm/h, "
          f"18 Nov rate {r1} mm/h (must differ)")
    assert r0 == 10.0 and r1 == 0.0, \
        f"date was lost in the join: {r0}, {r1}"
    assert out["capacity_rain_gb"].iloc[0] < \
        out["capacity_rain_gb"].iloc[1], \
        "rainy pass must carry less than the dry pass"
    # 6. Forecast source is separate and labelled.
    assert WEATHER_SOURCES["forecast"]["variable"] == \
        "precipitation_previous_day1"
    assert WEATHER_SOURCES["archive"]["variable"] == \
        "precipitation"
    assert "not actual rain" in \
        WEATHER_SOURCES["forecast"]["label"]
    print("  forecast source: previous_day1, labelled "
          "forecast, separate from actual archive rain")
    print("  ✅ SELF-TEST PASSED — formulas, rain height, "
          "capacity and the date join all behave as designed")
    return 0


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

# All runs made by a plain "python weather.py" with no
# file names. --fetch fetches both weather files;
# without --fetch it applies rain to Starlink Ku,
# Starlink Ka and OneWeb Ku. A run is skipped, with
# a plain reason, if its input or weather file does
# not exist yet. A failed fetch stops nothing else
# silently: it is printed, and the other fetch is
# still tried, but the run returns 1 so the archive
# wait is not missed.
ALL_FETCH_RUNS = [
    ("Starlink", "data/link_capacity.csv",
     "data/weather_hourly.csv"),
    ("OneWeb", "data/link_capacity_oneweb.csv",
     "data/weather_hourly_oneweb.csv"),
]

ALL_APPLY_RUNS = [
    ("Starlink Ku", "data/link_capacity.csv",
     "data/link_capacity_rain.csv",
     "data/link_capacity_rain_sched.csv",
     "data/weather_hourly.csv", "ku"),
    ("Starlink Ka", "data/link_capacity_ka.csv",
     "data/link_capacity_ka_rain.csv",
     "data/link_capacity_ka_rain_sched.csv",
     "data/weather_hourly.csv", "ka"),
    ("OneWeb Ku", "data/link_capacity_oneweb.csv",
     "data/link_capacity_oneweb_rain.csv",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/weather_hourly_oneweb.csv", "ku"),
]


ALL_FORECAST_FETCH_RUNS = [
    ("Starlink forecast", "data/link_capacity.csv",
     "data/weather_forecast_hourly.csv"),
    ("OneWeb forecast", "data/link_capacity_oneweb.csv",
     "data/weather_forecast_hourly_oneweb.csv"),
]

ALL_FORECAST_APPLY_RUNS = [
    ("Starlink Ku forecast", "data/link_capacity.csv",
     "data/link_capacity_rain_forecast.csv",
     "data/link_capacity_rain_forecast_sched.csv",
     "data/weather_forecast_hourly.csv", "ku"),
    ("Starlink Ka forecast", "data/link_capacity_ka.csv",
     "data/link_capacity_ka_rain_forecast.csv",
     "data/link_capacity_ka_rain_forecast_sched.csv",
     "data/weather_forecast_hourly.csv", "ka"),
    ("OneWeb Ku forecast", "data/link_capacity_oneweb.csv",
     "data/link_capacity_oneweb_rain_forecast.csv",
     "data/link_capacity_oneweb_rain_forecast_sched.csv",
     "data/weather_forecast_hourly_oneweb.csv", "ku"),
]


def fetch_one(inp, weather_path, source="archive"):
    """One fetch. Returns 0, 1, or 2 if skipped."""
    import os
    if not os.path.exists(inp):
        print(f"SKIPPED: {inp} does not exist yet — "
              f"run link_budget.py first.")
        return 2
    try:
        df = pd.read_csv(inp)
    except FileNotFoundError:
        print(f"❌ {inp} not found.")
        return 1
    print("=" * 60)
    print("  SatCacheGuard — Weather fetch ")
    print("=" * 60)
    try:
        fetch_weather(df, weather_path, source=source)
    except ValueError as e:
        print(f"❌ {e}")
        if source == "forecast":
            print("   Nothing was saved for this file. "
                  "Check the internet connection and run "
                  "this step again. Do not re-run the "
                  "window steps.")
        else:
            print("   Nothing was saved for this file. "
                  "The archive is about 5 days behind: "
                  "wait and run this step again later, or "
                  "use python weather.py --fetch-forecast "
                  "for forecast rain with no wait. Do not "
                  "re-run the window steps.")
        return 1
    return 0


def apply_one(inp, out, sched_out, weather_path, band, source_label="actual archive rain"):
    """One rain apply. Returns 0, 1, or 2 if skipped."""
    import os
    if not os.path.exists(inp):
        print(f"SKIPPED: {inp} does not exist yet — "
              f"run link_budget.py first.")
        return 2
    if not os.path.exists(weather_path):
        print(f"SKIPPED: {weather_path} does not exist yet "
              f"— run the matching weather fetch first.")
        return 2
    try:
        df = pd.read_csv(inp)
    except FileNotFoundError:
        print(f"❌ {inp} not found.")
        return 1

    print("=" * 60)
    print("  SatCacheGuard — Weather / rain fade ")
    print("=" * 60)
    print(f"  Band            : {band.upper()} "
          f"({ITU_COEFFS[band]['freq_ghz']:g} GHz, "
          f"ITU-R P.838-3)")
    print(f"  Rain height     : P.839-2 latitude model + 0.36 km")
    print(f"  Weather file    : {weather_path} "
          f"(no network in this step)")
    print(f"  Rain source     : {source_label}")

    try:
        weather = load_weather(weather_path)
    except (FileNotFoundError, ValueError) as e:
        print(f"❌ {e}")
        print(f"   Run this first: python weather.py --fetch")
        return 1

    try:
        df = add_rain(df, weather, band=band)
    except ValueError as e:
        print(f"❌ {e}")
        return 1

    wet = (df["rainfall_rate_mmhr"] > 0).sum()
    print(f"\n  Windows         : {len(df):,}")
    print(f"  Wet windows     : {wet:,} "
          f"({100.0 * wet / len(df):.1f}%)")
    print(f"  Mean rain rate  : "
          f"{df['rainfall_rate_mmhr'].mean():.2f} mm/h "
          f"(max {df['rainfall_rate_mmhr'].max():.1f})")
    print(f"  Mean attenuation: "
          f"{df['rain_attenuation_db'].mean():.2f} dB "
          f"(max {df['rain_attenuation_db'].max():.2f})")
    print(f"  Mean capacity   : clear "
          f"{df['capacity_gb'].mean():.2f} GB -> rain "
          f"{df['capacity_rain_gb'].mean():.2f} GB")
    print(f"  Median capacity : clear "
          f"{df['capacity_gb'].median():.2f} GB -> rain "
          f"{df['capacity_rain_gb'].median():.2f} GB")
    print(f"\n  Mean rain capacity by ground station:")
    for gs, sub in df.groupby("ground_station"):
        print(f"    {gs:20s} {sub['capacity_rain_gb'].mean():6.2f} GB "
              f"(clear {sub['capacity_gb'].mean():.2f}, "
              f"atten {sub['rain_attenuation_db'].mean():.2f} dB, "
              f"{int((sub['rainfall_rate_mmhr'] > 0).sum()):,} wet)")
    print(f"\n  Severity (mean attenuation):")
    for sev in ["none", "light", "moderate", "heavy"]:
        n = int((df["rain_severity"] == sev).sum())
        print(f"    {sev:<10} {n:,} windows")

    bad = int((df["capacity_rain_gb"] <= 0).sum()
              + df["capacity_rain_gb"].isna().sum())
    if bad:
        print(f"\n  ⚠️  {bad:,} windows with zero/NaN rain capacity")
    else:
        print(f"\n  ✅ All {len(df):,} windows have rain capacity "
              f"> 0, no NaN")

    df.to_csv(out, index=False)
    print(f"  ✅ Saved to {out} ({len(df):,} rows)")
    # Scheduler-ready copy: scheduler.py reads
    # "capacity_gb", so this copy puts the rain capacity
    # there. The clear-sky file is never overwritten.
    sched_df = df.copy()
    sched_df["capacity_gb"] = sched_df["capacity_rain_gb"]
    sched_df.to_csv(sched_out, index=False)
    print(f"  ✅ Scheduler copy saved to {sched_out}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default=None,
                        help="one file only; no --in/--out/"
                             "--sched-out/--weather/--band "
                             "runs Starlink Ku, Starlink Ka "
                             "and OneWeb Ku")
    parser.add_argument("--out", default=None)
    parser.add_argument("--sched-out", default=None,
                        help="same rows, with capacity_rain_gb "
                             "copied into capacity_gb so "
                             "scheduler.py can read it")
    parser.add_argument("--weather", default=None)
    parser.add_argument("--band", choices=["ku", "ka"],
                        default=None)
    parser.add_argument("--fetch", action="store_true",
                        help="download hourly precipitation "
                             "for the dates in the capacity "
                             "file (network, once)")
    parser.add_argument("--fetch-forecast",
                        action="store_true",
                        help="download FORECAST rain "
                             "(previous_day1, made 24 h "
                             "before) with no archive wait; "
                             "saved separately from actual "
                             "archive rain")
    parser.add_argument("--forecast", action="store_true",
                        help="apply FORECAST rain; saved "
                             "separately, actual rain files "
                             "are not overwritten")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    # One explicit file/band argument means one run,
    # exactly as before. No such argument means all
    # runs, in order, so the step name alone shows
    # where a failure happened.
    single = args.inp is not None or args.out is not None \
        or args.sched_out is not None \
        or args.weather is not None or args.band is not None

    if args.fetch or args.fetch_forecast:
        source = "forecast" if args.fetch_forecast \
            else "archive"
        if single:
            runs = [("Single run",
                     args.inp or "data/link_capacity.csv",
                     args.weather or (
                         "data/weather_forecast_hourly.csv"
                         if source == "forecast"
                         else "data/weather_hourly.csv"))]
        elif source == "forecast":
            runs = [(label, inp, weather_path)
                    for label, inp, weather_path
                    in ALL_FORECAST_FETCH_RUNS]
        else:
            runs = [(label, inp, weather_path)
                    for label, inp, weather_path
                    in ALL_FETCH_RUNS]
        failed = []
        skipped = []
        for label, inp, weather_path in runs:
            print(f"\n--- Weather fetch: {label} ---")
            code = fetch_one(inp, weather_path, source=source)
            if code == 2:
                skipped.append(label)
            elif code != 0:
                failed.append(label)
        if skipped:
            print(f"\nSkipped {len(skipped)} fetch(es) "
                  f"whose capacity file does not exist yet:")
            for label in skipped:
                print(f"  - {label}")
        if failed:
            print(f"\nFetch failed for: "
                  f"{', '.join(failed)}. Nothing was saved "
                  f"for those files.")
            if source == "archive":
                print("Wait for the archive and run this "
                      "step again, or use --fetch-forecast "
                      "for forecast rain with no wait.")
            return 1
        if source == "forecast":
            print(f"\n  Next: apply the forecast rain:")
            print(f"    python weather.py --forecast")
        else:
            print(f"\n  Next: run without --fetch to apply it:")
            print(f"    python weather.py")
        return 0

    if single:
        runs = [("Single run",
                 args.inp or "data/link_capacity.csv",
                 args.out or "data/link_capacity_rain.csv",
                 args.sched_out
                 or "data/link_capacity_rain_sched.csv",
                 args.weather or "data/weather_hourly.csv",
                 args.band or "ku")]
    elif args.forecast:
        runs = [(label, inp, out, sched_out, weather_path, band)
                for label, inp, out, sched_out, weather_path,
                band in ALL_FORECAST_APPLY_RUNS]
    else:
        runs = [(label, inp, out, sched_out, weather_path, band)
                for label, inp, out, sched_out, weather_path,
                band in ALL_APPLY_RUNS]
    skipped = []
    for label, inp, out, sched_out, weather_path, band in runs:
        print(f"\n--- Weather apply: {label} ---")
        code = apply_one(
            inp, out, sched_out, weather_path, band,
            source_label=(
                "FORECAST rain (previous_day1, made 24 h "
                "before; not actual rain)"
                if args.forecast
                else "actual archive rain"))
        if code == 2:
            skipped.append(label)
            continue
        if code != 0:
            print(f"❌ Stopped at: {label}")
            return code
    if skipped:
        print(f"\nSkipped {len(skipped)} apply run(s) whose "
              f"input or weather file does not exist yet:")
        for label in skipped:
            print(f"  - {label}")
    print(f"\n  Next step: scheduler.py (no file names) "
          f"re-runs in clear sky and in rain.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
