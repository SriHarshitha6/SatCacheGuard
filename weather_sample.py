# SatCacheGuard — Weather sample for ML
# (WEATHER_SAMPLE_ML, WEATHER_SAMPLE_HORIZONS)
#
# Purpose: collect many days of forecast rain and actual
# rain for the same hours, so ML can learn forecast error.
# Forecast = Open-Meteo Previous Runs previous_day1
# (made 24 h before). Actual = Open-Meteo Archive.
# The two are saved in separate files, never mixed.
#
# Default: last 30 complete days ending 7 days ago, so
# archive actual rain should already exist. No waiting
# for fresh dates. Past weather is paired later with
# pass geometry as a stated sensitivity sample.
#
# Run:
#   python weather_sample.py --self-test
#   python weather_sample.py
# Uses requests + pandas, same libraries as weather.py.

import argparse
import datetime as dt
import os
import sys

import pandas as pd
import requests

from weather import (
    STATION_COORDS, WEATHER_SOURCES, PREVIOUS_RUNS_URL,
)


def sample_dates(days=30, end_lag_days=7, today=None):
    """Return (start, end) ISO dates for the sample."""
    today = today or dt.date.today()
    end = today - dt.timedelta(days=end_lag_days)
    start = end - dt.timedelta(days=days - 1)
    return start.isoformat(), end.isoformat()


def fetch_source(source, start_date, end_date):
    """Fetch one source for all stations. Returns rows.
    Raises ValueError on any failure; never fills 0."""
    cfg = WEATHER_SOURCES[source]
    rows = []
    for gs_name, coords in STATION_COORDS.items():
        params = {
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": cfg["variable"],
            "timezone": "UTC",
        }
        resp = requests.get(cfg["url"], params=params,
                            timeout=60)
        if resp.status_code != 200:
            raise ValueError(
                f"{source} fetch failed for {gs_name}: "
                f"HTTP {resp.status_code} — nothing saved")
        data = resp.json()
        if "error" in data:
            raise ValueError(
                f"{source} fetch failed for {gs_name}: "
                f"{data['error']} — nothing saved")
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        precip = hourly.get(cfg["variable"], [])
        if not times or len(times) != len(precip):
            raise ValueError(
                f"{source} fetch for {gs_name} returned "
                f"unusable data — nothing saved")
        if any(p is None for p in precip):
            raise ValueError(
                f"{source} fetch for {gs_name} has "
                f"missing hours — nothing saved")
        for t_str, p in zip(times, precip):
            ts = pd.Timestamp(t_str, tz="UTC")
            rows.append({
                "ground_station": gs_name,
                "time_utc": ts.strftime(
                    "%Y-%m-%dT%H:%M:%SZ"),
                "precipitation_mm": float(p),
                "source": cfg["source_value"],
            })
    return pd.DataFrame(rows).sort_values(
        ["ground_station", "time_utc"])


def fetch_forecast_horizon(days_before, start_date,
                           end_date):
    """Forecast made days_before days before rain hour.
    WEATHER_SAMPLE_HORIZONS"""
    variable = f"precipitation_previous_day{days_before}"
    rows = []
    for gs_name, coords in STATION_COORDS.items():
        params = {
            "latitude": coords["lat"],
            "longitude": coords["lon"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": variable,
            "timezone": "UTC",
        }
        resp = requests.get(
            PREVIOUS_RUNS_URL, params=params, timeout=60)
        if resp.status_code != 200:
            raise ValueError(
                f"forecast day{days_before} fetch failed "
                f"for {gs_name}: HTTP {resp.status_code} "
                f"— nothing saved")
        data = resp.json()
        if "error" in data:
            raise ValueError(
                f"forecast day{days_before} fetch failed "
                f"for {gs_name}: {data['error']} "
                f"— nothing saved")
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        precip = hourly.get(variable, [])
        if not times or len(times) != len(precip) \
                or any(p is None for p in precip):
            raise ValueError(
                f"forecast day{days_before} fetch for "
                f"{gs_name} returned unusable data "
                f"— nothing saved")
        for t_str, p in zip(times, precip):
            ts = pd.Timestamp(t_str, tz="UTC")
            rows.append({
                "ground_station": gs_name,
                "time_utc": ts.strftime(
                    "%Y-%m-%dT%H:%M:%SZ"),
                "precipitation_mm": float(p),
                "source": f"forecast_previous_day"
                          f"{days_before}",
            })
    return pd.DataFrame(rows).sort_values(
        ["ground_station", "time_utc"])


def compare(actual, forecast):
    """Per-station forecast error summary."""
    a = actual.rename(
        columns={"precipitation_mm": "actual_mm"})
    f = forecast.rename(
        columns={"precipitation_mm": "forecast_mm"})
    m = a.merge(
        f[["ground_station", "time_utc", "forecast_mm"]],
        on=["ground_station", "time_utc"], how="inner")
    if len(m) != len(a) or len(m) != len(f):
        raise ValueError(
            "actual and forecast hours do not match: "
            f"actual {len(a)}, forecast {len(f)}, "
            f"matched {len(m)}")
    m["error_mm"] = m["forecast_mm"] - m["actual_mm"]
    rows = []
    for gs, sub in m.groupby("ground_station"):
        rows.append({
            "ground_station": gs,
            "hours": len(sub),
            "actual_total_mm": sub["actual_mm"].sum(),
            "forecast_total_mm":
                sub["forecast_mm"].sum(),
            "mean_error_mm": sub["error_mm"].mean(),
            "mean_abs_error_mm":
                sub["error_mm"].abs().mean(),
            "actual_wet_hours":
                int((sub["actual_mm"] > 0).sum()),
            "forecast_wet_hours":
                int((sub["forecast_mm"] > 0).sum()),
        })
    return pd.DataFrame(rows), m


def self_test():
    start, end = sample_dates(
        days=30, end_lag_days=7,
        today=dt.date(2026, 12, 14))
    assert (start, end) == ("2026-11-08", "2026-12-07"), \
        (start, end)
    actual = pd.DataFrame({
        "ground_station": ["London, UK"] * 2,
        "time_utc": ["2026-12-01T00:00:00Z",
                     "2026-12-01T01:00:00Z"],
        "precipitation_mm": [0.0, 2.0],
        "source": ["archive"] * 2,
    })
    forecast = pd.DataFrame({
        "ground_station": ["London, UK"] * 2,
        "time_utc": ["2026-12-01T00:00:00Z",
                     "2026-12-01T01:00:00Z"],
        "precipitation_mm": [1.0, 1.0],
        "source": ["forecast_previous_day1"] * 2,
    })
    summary, _ = compare(actual, forecast)
    row = summary.iloc[0]
    assert row["actual_total_mm"] == 2.0
    assert row["forecast_total_mm"] == 2.0
    assert row["mean_abs_error_mm"] == 1.0
    print("Self-test: sample dates and forecast-error "
          "calculation match hand-computed numbers")
    print("  ✅ Self-test PASSED")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()

    start, end = sample_dates(days=args.days)
    print("=" * 60)
    print("  SatCacheGuard — Weather sample for ML")
    print("=" * 60)
    print(f"  Dates: {start} to {end} ({args.days} days)")
    print("  Forecasts: previous_day1, day3, day7 "
          "(made 1, 3, 7 days before)")
    print("  Actual: archive rain, saved separately")
    try:
        actual = fetch_source("archive", start, end)
        forecasts = {
            1: fetch_source("forecast", start, end),
            3: fetch_forecast_horizon(3, start, end),
            7: fetch_forecast_horizon(7, start, end),
        }
        summaries = {
            h: compare(actual, f)[0]
            for h, f in forecasts.items()}
    except ValueError as e:
        print(f"❌ {e}")
        return 1
    os.makedirs("data", exist_ok=True)
    actual.to_csv("data/weather_sample_actual.csv",
                  index=False)
    forecasts[1].to_csv(
        "data/weather_sample_forecast.csv", index=False)
    forecasts[3].to_csv(
        "data/weather_sample_forecast_day3.csv",
        index=False)
    forecasts[7].to_csv(
        "data/weather_sample_forecast_day7.csv",
        index=False)
    for horizon in [1, 3, 7]:
        print(f"\n  Forecast error, made {horizon} "
              f"day(s) before, by station:")
        for _, r in summaries[horizon].iterrows():
            print(
                f"   {r['ground_station']:<20} "
                f"actual {r['actual_total_mm']:.1f} mm, "
                f"forecast {r['forecast_total_mm']:.1f} "
                f"mm, mean abs error "
                f"{r['mean_abs_error_mm']:.3f} mm/h, "
                f"wet hours actual "
                f"{int(r['actual_wet_hours'])}, forecast "
                f"{int(r['forecast_wet_hours'])}")
    print(f"\n  ✅ Saved data/weather_sample_actual.csv "
          f"({len(actual):,} rows)")
    print(f"  ✅ Saved data/weather_sample_forecast.csv "
          f"({len(forecasts[1]):,} rows)")
    print(f"  ✅ Saved "
          f"data/weather_sample_forecast_day3.csv "
          f"({len(forecasts[3]):,} rows)")
    print(f"  ✅ Saved "
          f"data/weather_sample_forecast_day7.csv "
          f"({len(forecasts[7]):,} rows)")
    print("\n  Next: build ML jobs from many weather "
          "days. Do not mix forecast and actual files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
