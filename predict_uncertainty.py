# SatCacheGuard — ML under rain-forecast uncertainty
# (PREDICT_UNCERTAINTY_ML, PREDICT_UNCERTAINTY_BOUNDARY,
#  PREDICT_UNCERTAINTY_CORRECTION,
#  PREDICT_UNCERTAINTY_HORIZON,
#  PREDICT_UNCERTAINTY_ALL_HORIZONS,
#  PREDICT_UNCERTAINTY_LOOKAHEAD)
#
# Question: at decision time, forecast rain is known but
# actual rain is not. Can ML warn that a job will fail
# under actual rain, better than simple baselines?
#
# Design, leakage-free:
#   Features: job size, deadline, station, start hour,
#     early passes, and FORECAST rain / forecast capacity
#     only. Forecast capacity over the full deadline is
#     known at decision time, so it is a fair feature and
#     also the physics-on-forecast baseline.
#   Label: scheduler success under ACTUAL archive rain.
#     Actual rain/capacity are never features.
#   Sample: many past weather days from
#     weather_sample.py paired with the saved pass
#     geometry. This is a stated weather sensitivity
#     sample: geometry date and weather date differ.
#     Real-time use replaces sample weather with live
#     forecast first and actual outcome later, same
#     columns.
#   Split: by weather date. Train on earlier weather
#     days, test on later weather days. No same date in
#     both. No random shuffle.
#   Baselines ML must beat: Model A (size/deadline/
#     station/hour), early forecast-capacity rule, and
#     physics scheduler run on forecast rain.
#   Ablation: Model B without forecast-total features.
#
# Run:
#   python predict_uncertainty.py --self-test
#   python predict_uncertainty.py
# No file names: runs OneWeb Ku 1 h, Starlink Ka 1 h,
# Starlink Ku 30 min, in that order.
# Libraries: numpy + pandas + stdlib, same as predict.py.

import argparse
import os
import sys

import numpy as np
import pandas as pd

from link_budget import (
    BANDS, EIRP_DBW, GT_DBK, EFFICIENCY, MAX_SE_BPS_HZ,
    capacity_for_ranges, _parse_profiles,
)
from predict import (
    _design, _standardise, _sigmoid, _metrics,
    fit_logistic,
)
from weather import (
    STATION_COORDS, ITU_COEFFS, MAX_SLANT_PATH_KM,
    rain_height_km,
)

REGIMES = [
    ("OneWeb Ku, forecast vs actual, 1 h",
     "data/link_capacity_oneweb.csv", "ku", 1.0,
     [14.0, 20.0, 24.0, 28.0, 30.0, 50.0], 30.0,
     "data/predictions_uncertainty_oneweb_T1.csv"),
    ("Starlink Ka, forecast vs actual, 1 h",
     "data/link_capacity_ka.csv", "ka", 1.0,
     [14.0, 20.0, 24.0, 28.0, 30.0, 50.0], 30.0,
     "data/predictions_uncertainty_starlink_ka_T1.csv"),
    ("Starlink Ku, forecast vs actual, 30 min",
     "data/link_capacity.csv", "ku", 0.5,
     [14.0, 20.0, 24.0, 28.0, 30.0, 50.0], 10.0,
     "data/predictions_uncertainty_starlink_ku_T0.5.csv"),
]

FEATURES_A = ["size_gb", "deadline_hours", "start_hour"]


def out_for_horizon(out_path, horizon):
    """Separate result file per forecast horizon.
    PREDICT_UNCERTAINTY_HORIZON"""
    if horizon == 1:
        return out_path
    return out_path.replace(".csv", f"_day{horizon}.csv")
FORECAST_TOTAL_FEATURES = [
    "forecast_total_capacity_gb", "forecast_margin_gb",
    "forecast_success",
]
FEATURES_B = FEATURES_A + [
    "n_early_passes", "early_forecast_capacity_gb",
    "first_forecast_capacity_gb",
    "first_pass_peak_elev_deg", "first_pass_duration_min",
    "wait_first_pass_min", "gap_to_second_pass_min",
    "mean_early_peak_elev_deg", "max_early_peak_elev_deg",
    "early_forecast_rain_mmhr",
    "forecast_rain_deadline_mean_mmhr",
    "forecast_rain_deadline_max_mmhr",
] + FORECAST_TOTAL_FEATURES
FEATURES_B_NO_TOTAL = [
    f for f in FEATURES_B
    if f not in FORECAST_TOTAL_FEATURES]


def load_weather_sample(path):
    """Return {(station, Timestamp hour): mm/h} and dates."""
    w = pd.read_csv(path)
    need = ["ground_station", "time_utc",
            "precipitation_mm", "source"]
    missing = [c for c in need if c not in w.columns]
    if missing:
        raise ValueError(f"missing columns in {path}: {missing}")
    w["time_utc"] = pd.to_datetime(w["time_utc"], utc=True)
    if w["precipitation_mm"].isna().any():
        raise ValueError(f"{path} has missing rain values")
    lookup = {(r["ground_station"], r["time_utc"]):
              float(r["precipitation_mm"])
              for _, r in w.iterrows()}
    dates = sorted(w["time_utc"].dt.date.unique())
    return lookup, dates, sorted(w["source"].unique())


def rain_capacity(df, elev, rng, rates, band):
    """Capacity under one rain-rate value per pass.
    Same ITU + Shannon formula as weather.py."""
    itu = ITU_COEFFS[band]
    gamma = np.where(
        rates > 0,
        itu["k"] * np.power(np.maximum(rates, 0.0),
                            itu["alpha"]),
        0.0)
    heights = np.array([
        rain_height_km(STATION_COORDS[gs]["lat"])
        for gs in df["ground_station"]])
    path = np.minimum(
        heights[:, None] / np.sin(
            np.radians(np.maximum(elev, 5.0))),
        MAX_SLANT_PATH_KM)
    atten = gamma[:, None] * path
    cfg = BANDS[band]
    out = capacity_for_ranges(
        rng, df["duration_min"].to_numpy(dtype=float),
        cfg["freq_ghz"], cfg["bandwidth_mhz"],
        EIRP_DBW, GT_DBK, EFFICIENCY, MAX_SE_BPS_HZ,
        atmos_db=atten)
    return np.round(out["capacity_gb"], 3)


def lookahead_total(rises, sets, caps, start, end,
                    size_gb=np.inf):
    """Best one-antenna capacity in [start, end), DP.
    Matches scheduler.py lookahead main.
    PREDICT_UNCERTAINTY_LOOKAHEAD"""
    lo = np.searchsorted(rises, start, side="left")
    hi = np.searchsorted(rises, end, side="left")
    idx = [i for i in range(lo, hi) if sets[i] <= end]
    if not idx:
        return 0.0, lo, hi
    idx = sorted(idx, key=lambda i: sets[i])
    r = rises[idx]
    e = sets[idx]
    c = caps[idx]
    pred = np.searchsorted(e, r, side="right")
    best = np.zeros(len(idx) + 1, dtype=float)
    for i in range(1, len(idx) + 1):
        best[i] = max(best[i - 1],
                      c[i - 1] + best[pred[i - 1]])
    return float(min(best[-1], size_gb)), lo, hi

def build_jobs_for_day(df, forecast_caps, actual_caps,
                       forecast_rates, sample_date,
                       sizes, deadline_hours,
                       early_minutes):
    """Jobs for one weather day. Features forecast only,
    label actual only."""
    base_midnight = df["rise_utc"].min().normalize()
    t0 = df["rise_utc"].min()
    horizon_h = ((df["set_utc"].max() - t0)
                 .total_seconds() / 3600.0)
    n_blocks = max(1, int(horizon_h // deadline_hours))
    rows = []
    # Pre-split by station with numpy arrays for speed.
    station_data = {}
    for gs, idx in df.groupby("ground_station").groups.items():
        pos = np.array(sorted(idx))
        sub = df.loc[pos]
        station_data[gs] = {
            "pos": pos,
            "rises": sub["rise_utc"].to_numpy(
                dtype="datetime64[ns]").astype("int64"),
            "sets": sub["set_utc"].to_numpy(
                dtype="datetime64[ns]").astype("int64"),
            "peak": sub["peak_elev_deg"].to_numpy(dtype=float),
            "dur": sub["duration_min"].to_numpy(dtype=float),
        }
    for gs, sd in station_data.items():
        pos = sd["pos"]
        fcaps = forecast_caps[pos]
        acaps = actual_caps[pos]
        frates = forecast_rates[pos]
        for k in range(n_blocks):
            start = t0 + pd.Timedelta(
                hours=k * deadline_hours)
            end = start + pd.Timedelta(hours=deadline_hours)
            start_ns = start.value
            end_ns = end.value
            forecast_total, lo, hi = lookahead_total(
                sd["rises"], sd["sets"], fcaps,
                start_ns, end_ns)
            early_end = start + pd.Timedelta(
                minutes=early_minutes)
            early_total, elo, ehi = lookahead_total(
                sd["rises"], sd["sets"], fcaps,
                start_ns, early_end.value)
            # Forecast rain over the deadline, from passes
            # starting in the block (known at decision).
            block_rates = frates[lo:hi]
            if len(block_rates):
                rain_mean = float(block_rates.mean())
                rain_max = float(block_rates.max())
            else:
                rain_mean = 0.0
                rain_max = 0.0
            if ehi > elo:
                first_cap = float(fcaps[elo])
                first_peak = float(sd["peak"][elo])
                first_dur = float(sd["dur"][elo])
                wait_min = ((sd["rises"][elo] - start_ns)
                            / 60e9)
                gap_min = (
                    (sd["rises"][elo + 1] - sd["sets"][elo])
                    / 60e9) if ehi > elo + 1 else -1.0
                mean_peak = float(sd["peak"][elo:ehi].mean())
                max_peak = float(sd["peak"][elo:ehi].max())
                early_rain = float(frates[elo:ehi].mean())
            else:
                first_cap = first_peak = first_dur = 0.0
                wait_min = float(early_minutes)
                gap_min = -1.0
                mean_peak = max_peak = early_rain = 0.0
            for size in sizes:
                actual_total, _, _ = lookahead_total(
                    sd["rises"], sd["sets"], acaps,
                    start_ns, end_ns, size_gb=size)
                rows.append({
                    "weather_date": str(sample_date),
                    "ground_station": gs,
                    "job_block": k,
                    "job_start_utc": start,
                    "size_gb": float(size),
                    "deadline_hours": float(deadline_hours),
                    "start_hour": int(start.hour),
                    "n_early_passes": int(ehi - elo),
                    "early_forecast_capacity_gb":
                        round(early_total, 3),
                    "first_forecast_capacity_gb":
                        round(first_cap, 3),
                    "first_pass_peak_elev_deg":
                        round(first_peak, 1),
                    "first_pass_duration_min":
                        round(first_dur, 2),
                    "wait_first_pass_min":
                        round(float(wait_min), 2),
                    "gap_to_second_pass_min":
                        round(float(gap_min), 2),
                    "mean_early_peak_elev_deg":
                        round(mean_peak, 1),
                    "max_early_peak_elev_deg":
                        round(max_peak, 1),
                    "early_forecast_rain_mmhr":
                        round(early_rain, 3),
                    "forecast_rain_deadline_mean_mmhr":
                        round(rain_mean, 3),
                    "forecast_rain_deadline_max_mmhr":
                        round(rain_max, 3),
                    "forecast_total_capacity_gb":
                        round(forecast_total, 3),
                    "forecast_margin_gb":
                        round(forecast_total - size, 3),
                    "forecast_success":
                        int(forecast_total >= size),
                    # Label only. Never a feature.
                    "success": int(actual_total >= size),
                })
    return pd.DataFrame(rows)


def build_all_jobs(cap_path, band, sizes, deadline_hours,
                   early_minutes, actual_lookup,
                   forecast_lookup, sample_dates):
    df = pd.read_csv(cap_path)
    df["rise_utc"] = pd.to_datetime(df["rise_utc"], utc=True)
    df["set_utc"] = pd.to_datetime(df["set_utc"], utc=True)
    df = df.sort_values(
        ["ground_station", "rise_utc"]).reset_index(drop=True)
    elev = _parse_profiles(df["elev_profile"])
    rng = _parse_profiles(df["range_km_profile"])
    base_midnight = df["rise_utc"].min().normalize()
    # Hour offset of each pass from base midnight, so a
    # weather day can replace the calendar date while
    # preserving UTC hour and day offset.
    hour_offset = (
        (df["rise_utc"].dt.floor("h") - base_midnight)
        .dt.total_seconds() // 3600).astype(int)
    stations = df["ground_station"].to_numpy()
    all_jobs = []
    for sample_date in sample_dates:
        day0 = pd.Timestamp(sample_date, tz="UTC")
        rates = {}
        for name, lookup in [("forecast", forecast_lookup),
                             ("actual", actual_lookup)]:
            vals = np.empty(len(df), dtype=float)
            for i, (gs, off) in enumerate(
                    zip(stations, hour_offset)):
                key = (gs, day0 + pd.Timedelta(hours=int(off)))
                if key not in lookup:
                    raise ValueError(
                        f"{name} weather missing for {key}")
                vals[i] = lookup[key]
            rates[name] = vals
        forecast_caps = rain_capacity(
            df, elev, rng, rates["forecast"], band)
        actual_caps = rain_capacity(
            df, elev, rng, rates["actual"], band)
        jobs = build_jobs_for_day(
            df, forecast_caps, actual_caps,
            rates["forecast"], sample_date, sizes,
            deadline_hours, early_minutes)
        all_jobs.append(jobs)
    return pd.concat(all_jobs, ignore_index=True)


def run_models(jobs, test_fraction=0.3):
    """Split by weather date, train A/B/ablation."""
    dates = sorted(jobs["weather_date"].unique())
    n_test_dates = max(1, int(round(
        len(dates) * test_fraction)))
    test_dates = set(dates[-n_test_dates:])
    train = jobs[~jobs["weather_date"].isin(test_dates)]
    test = jobs[jobs["weather_date"].isin(test_dates)]
    if train.empty or test.empty:
        raise ValueError("date split produced empty set")
    y_train = train["success"].to_numpy()
    y_test = test["success"].to_numpy()
    results = {
        "train_dates": [d for d in dates
                        if d not in test_dates],
        "test_dates": sorted(test_dates),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_failure_rate": float(1 - y_train.mean()),
        "test_failure_rate": float(1 - y_test.mean()),
    }
    out = jobs.copy()
    out["pred_success"] = np.nan
    out["prob_success"] = np.nan
    for name, feats in [
            ("A_size_deadline_station", FEATURES_A),
            ("B_forecast_uncertainty", FEATURES_B),
            ("B_no_forecast_total", FEATURES_B_NO_TOTAL)]:
        # Design on train+test for same station columns,
        # standardise from train only.
        both = pd.concat([train, test], ignore_index=True)
        x_all, _ = _design(both, feats)
        x_tr, x_te, _, _ = _standardise(
            x_all[:len(train)], x_all[len(train):])
        w, b = fit_logistic(x_tr, y_train)
        prob = _sigmoid(x_te @ w + b)
        pred = (prob >= 0.5).astype(int)
        acc, prec, rec, tp, pf, tf = _metrics(y_test, pred)
        results[name] = {
            "accuracy": acc, "failure_precision": prec,
            "failure_recall": rec, "n_fail_pred": pf,
            "n_fail_test": tf}
        if name == "B_forecast_uncertainty":
            mask = out["weather_date"].isin(test_dates)
            # test rows keep original order within jobs;
            # assign by matching index order of test.
            out.loc[test.index, "pred_success"] = pred
            out.loc[test.index, "prob_success"] = np.round(
                prob, 3)
    baselines = {
        "baseline_always_success":
            np.ones_like(y_test),
        "baseline_early_forecast_rule": (
            test["early_forecast_capacity_gb"].to_numpy()
            >= test["size_gb"].to_numpy()).astype(int),
        "baseline_physics_on_forecast":
            test["forecast_success"].to_numpy(dtype=int),
    }
    for name, pred in baselines.items():
        acc, prec, rec, tp, pf, tf = _metrics(y_test, pred)
        results[name] = {
            "accuracy": acc, "failure_precision": prec,
            "failure_recall": rec, "n_fail_pred": pf,
            "n_fail_test": tf}
    return out, results


def self_test():
    for feats in [FEATURES_A, FEATURES_B,
                  FEATURES_B_NO_TOTAL]:
        assert not any("actual" in f for f in feats), \
            "leakage: actual rain must not be a feature"
    # Synthetic jobs: forecast margin decides label with
    # noise by date; model must beat always-success and
    # date split must not share dates.
    rows = []
    rng = np.random.default_rng(7)
    for d in range(10):
        for i in range(40):
            margin = rng.normal(0, 5)
            success = int(margin + rng.normal(0, 1) >= 0)
            rows.append({
                "weather_date": f"2026-11-{d + 1:02d}",
                "ground_station": "London, UK",
                "size_gb": 14.0, "deadline_hours": 1.0,
                "start_hour": i % 24,
                "n_early_passes": 3,
                "early_forecast_capacity_gb": 5.0,
                "first_forecast_capacity_gb": 5.0,
                "first_pass_peak_elev_deg": 40.0,
                "first_pass_duration_min": 10.0,
                "wait_first_pass_min": 1.0,
                "gap_to_second_pass_min": 2.0,
                "mean_early_peak_elev_deg": 40.0,
                "max_early_peak_elev_deg": 50.0,
                "early_forecast_rain_mmhr": 1.0,
                "forecast_rain_deadline_mean_mmhr": 1.0,
                "forecast_rain_deadline_max_mmhr": 2.0,
                "forecast_total_capacity_gb": 14 + margin,
                "forecast_margin_gb": margin,
                "forecast_success": int(margin >= 0),
                "success": success,
            })
    jobs = pd.DataFrame(rows)
    out, res = run_models(jobs)
    assert not set(res["train_dates"]) & set(
        res["test_dates"]), "date leakage in split"
    acc_b = res["B_forecast_uncertainty"]["accuracy"]
    print("Self-test: 400 synthetic jobs, 10 weather days")
    print(f"  Model B accuracy (test dates): {acc_b:.3f}")
    print(f"  Train dates {res['train_dates'][0]} to "
          f"{res['train_dates'][-1]}, test dates "
          f"{res['test_dates'][0]} to "
          f"{res['test_dates'][-1]}")
    assert acc_b >= 0.80
    print("  ✅ Self-test PASSED")
    return 0


def run_one(label, cap_path, band, deadline, sizes, early,
            out_path, actual_lookup, forecast_lookup,
            sample_dates):
    if not os.path.exists(cap_path):
        print(f"SKIPPED: {cap_path} does not exist yet.")
        return 2
    df = pd.read_csv(cap_path, usecols=["rise_utc"])
    print(f"  Building jobs: {len(sample_dates)} weather "
          f"days x {len(df):,} passes. This can take "
          f"a few minutes for Starlink.")
    jobs = build_all_jobs(
        cap_path, band, sizes, deadline, early,
        actual_lookup, forecast_lookup, sample_dates)
    out, res = run_models(jobs)
    print("=" * 60)
    print("  SatCacheGuard — ML under forecast uncertainty")
    print("=" * 60)
    print(f"  Weather days    : train "
          f"{res['train_dates'][0]} to "
          f"{res['train_dates'][-1]} "
          f"({len(res['train_dates'])} days), test "
          f"{res['test_dates'][0]} to "
          f"{res['test_dates'][-1]} "
          f"({len(res['test_dates'])} days)")
    print(f"  Jobs            : {len(jobs):,} "
          f"(train {res['n_train']:,}, "
          f"test {res['n_test']:,})")
    print(f"  Failure rate    : train "
          f"{100 * res['train_failure_rate']:.1f}%, test "
          f"{100 * res['test_failure_rate']:.1f}%")
    for name in ["A_size_deadline_station",
                 "B_forecast_uncertainty",
                 "B_no_forecast_total",
                 "baseline_always_success",
                 "baseline_early_forecast_rule",
                 "baseline_physics_on_forecast"]:
        r = res[name]
        print(f"  {name}: accuracy {r['accuracy']:.3f}, "
              f"failure precision "
              f"{r['failure_precision']:.3f}, recall "
              f"{r['failure_recall']:.3f} "
              f"({r['n_fail_pred']} failures predicted, "
              f"{r['n_fail_test']} true in test)")
    print("  Decision rule: ML is major only if Model B "
          "beats Model A AND physics-on-forecast on "
          "test weather days.")
    out.to_csv(out_path, index=False)
    print(f"  ✅ Saved to {out_path} ({len(out):,} rows)")
    return 0


def boundary_analysis(horizon=1):
    """Read saved uncertainty predictions, test rows
    only, and compare Model B vs physics-on-forecast
    on hard jobs near the success boundary.
    PREDICT_UNCERTAINTY_BOUNDARY"""
    for label, cap, band, deadline, sizes, early, out \
            in REGIMES:
        out = out_for_horizon(out, horizon)
        print(f"\n--- {label}, forecast day{horizon} ---")
        if not os.path.exists(out):
            print(f"SKIPPED: {out} does not exist yet.")
            continue
        df = pd.read_csv(out)
        test = df[df["pred_success"].notna()].copy()
        if test.empty:
            print("No test predictions found.")
            continue
        same = float((test["pred_success"]
                      == test["forecast_success"]).mean())
        print(f"Test jobs: {len(test):,}; Model B and "
              f"physics-on-forecast agree on "
              f"{100 * same:.2f}%")
        for limit in [0.5, 1.0, 2.0, 5.0, 10.0]:
            sub = test[test["forecast_margin_gb"].abs()
                       <= limit]
            if sub.empty:
                print(f"  |margin| <= {limit:g} GB: 0 jobs")
                continue
            acc_b = float((sub["pred_success"]
                           == sub["success"]).mean())
            acc_p = float((sub["forecast_success"]
                           == sub["success"]).mean())
            fail_rate = float(1 - sub["success"].mean())
            print(f"  |margin| <= {limit:g} GB: "
                  f"{len(sub):,} jobs, failure "
                  f"{100 * fail_rate:.1f}%, Model B "
                  f"{acc_b:.3f}, physics-forecast "
                  f"{acc_p:.3f}")
        print("  By station, |margin| <= 5 GB:")
        near = test[test["forecast_margin_gb"].abs() <= 5.0]
        for gs, sub in near.groupby("ground_station"):
            acc_b = float((sub["pred_success"]
                           == sub["success"]).mean())
            acc_p = float((sub["forecast_success"]
                           == sub["success"]).mean())
            print(f"    {gs}: {len(sub):,} jobs, "
                  f"failure "
                  f"{100 * (1 - sub['success'].mean()):.1f}%, "
                  f"Model B {acc_b:.3f}, "
                  f"physics-forecast {acc_p:.3f}")
        # Probability calibration in 5 bins.
        print("  Model B probability calibration:")
        bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0001]
        test["prob_bin"] = pd.cut(
            test["prob_success"], bins=bins,
            include_lowest=True)
        for b, sub in test.groupby(
                "prob_bin", observed=True):
            print(f"    prob {b}: {len(sub):,} jobs, "
                  f"actual success "
                  f"{100 * sub['success'].mean():.1f}%")
    print("\nMeaning: if Model B only ties physics-"
          "on-forecast even near the boundary, ML is "
          "not major yet. Harder sampling is needed: "
          "near-boundary job sizes, longer forecast "
          "horizon, or heavier-rain days.")
    return 0


CORRECTION_FEATURES = [
    "margin_clipped_gb", "size_gb", "start_hour",
    "early_forecast_rain_mmhr",
    "forecast_rain_deadline_mean_mmhr",
    "forecast_rain_deadline_max_mmhr",
    "n_early_passes", "wait_first_pass_min",
]


def _correction_frame(df, band_gb=5.0):
    out = df.copy()
    out["margin_clipped_gb"] = out[
        "forecast_margin_gb"].clip(-band_gb, band_gb)
    return out


def _fit_correction(train, test, l2):
    both = pd.concat([train, test], ignore_index=True)
    x_all, _ = _design(both, CORRECTION_FEATURES)
    x_tr, x_te, _, _ = _standardise(
        x_all[:len(train)], x_all[len(train):])
    w, b = fit_logistic(
        x_tr, train["success"].to_numpy(), l2=l2)
    prob = _sigmoid(x_te @ w + b)
    return prob


def correction_analysis(band_gb=5.0, horizon=1):
    """Train a forecast-error correction model only on
    near-boundary jobs from saved CSVs. Outside the
    band, physics-on-forecast is already strong and
    is kept. L2 is chosen on later train dates only,
    never on test dates.
    PREDICT_UNCERTAINTY_CORRECTION"""
    for label, cap, band, deadline, sizes, early, out \
            in REGIMES:
        out = out_for_horizon(out, horizon)
        print(f"\n--- {label}, forecast day{horizon} ---")
        if not os.path.exists(out):
            print(f"SKIPPED: {out} does not exist yet.")
            continue
        df = _correction_frame(pd.read_csv(out), band_gb)
        dates = sorted(df["weather_date"].unique())
        n_test_dates = max(1, int(round(len(dates) * 0.3)))
        test_dates = set(dates[-n_test_dates:])
        train_all = df[~df["weather_date"].isin(test_dates)]
        test_all = df[df["weather_date"].isin(test_dates)]
        train = train_all[
            train_all["forecast_margin_gb"].abs() <= band_gb]
        test_near = test_all[
            test_all["forecast_margin_gb"].abs() <= band_gb]
        print(f"Band |margin| <= {band_gb:g} GB: "
              f"train {len(train):,} jobs, "
              f"test {len(test_near):,} jobs")
        if train["success"].nunique() < 2 \
                or test_near.empty:
            print("Not enough near-boundary classes.")
            continue
        # Choose L2 on later train dates only.
        train_dates = sorted(train["weather_date"].unique())
        n_val = max(1, int(round(len(train_dates) * 0.3)))
        val_dates = set(train_dates[-n_val:])
        inner_train = train[
            ~train["weather_date"].isin(val_dates)]
        inner_val = train[
            train["weather_date"].isin(val_dates)]
        best_l2, best_acc = None, -1.0
        for l2 in [1.0, 10.0, 50.0, 200.0]:
            prob = _fit_correction(
                inner_train, inner_val, l2)
            pred = (prob >= 0.5).astype(int)
            acc = float((pred == inner_val[
                "success"].to_numpy()).mean())
            print(f"  validation L2={l2:g}: "
                  f"accuracy {acc:.3f}")
            if acc > best_acc:
                best_l2, best_acc = l2, acc
        prob = _fit_correction(train, test_near, best_l2)
        pred = (prob >= 0.5).astype(int)
        y = test_near["success"].to_numpy()
        acc_c, prec_c, rec_c, _, pf_c, tf = _metrics(y, pred)
        phys = test_near["forecast_success"].to_numpy(
            dtype=int)
        acc_p, prec_p, rec_p, _, pf_p, _ = _metrics(y, phys)
        print(f"  Chosen L2={best_l2:g} from validation")
        print(f"  Near-boundary test: correction "
              f"accuracy {acc_c:.3f}, failure precision "
              f"{prec_c:.3f}, recall {rec_c:.3f} "
              f"({pf_c} failures predicted, {tf} true)")
        print(f"  Near-boundary test: physics-forecast "
              f"accuracy {acc_p:.3f}, failure precision "
              f"{prec_p:.3f}, recall {rec_p:.3f} "
              f"({pf_p} failures predicted, {tf} true)")
        # Hybrid overall: correction inside band,
        # physics outside band.
        hybrid = test_all["forecast_success"].to_numpy(
            dtype=int).copy()
        near_mask = (test_all["forecast_margin_gb"].abs()
                     <= band_gb).to_numpy()
        hybrid[near_mask] = pred
        y_all = test_all["success"].to_numpy()
        acc_h = float((hybrid == y_all).mean())
        acc_phys_all = float((
            test_all["forecast_success"].to_numpy(
                dtype=int) == y_all).mean())
        print(f"  Overall test hybrid: {acc_h:.3f}; "
              f"physics-forecast: {acc_phys_all:.3f}")
    print("\nMeaning: correction ML earns a place only "
          "if it beats physics-on-forecast near the "
          "boundary on test weather days.")
    return 0



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--boundary", action="store_true",
                        help="analyse saved predictions "
                             "near success boundary; "
                             "no rebuilding jobs")
    parser.add_argument("--horizon", type=int, default=None,
                        choices=[1, 3, 7],
                        help="one horizon only; plain run "
                             "does day1, day3, day7")
    parser.add_argument("--correction", action="store_true",
                        help="train near-boundary forecast-"
                             "error correction model from "
                             "saved predictions")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    horizons = ([args.horizon] if args.horizon
                else [1, 3, 7])
    if args.boundary:
        codes = [boundary_analysis(h) for h in horizons]
        return 0 if all(c == 0 for c in codes) else 1
    if args.correction:
        codes = [correction_analysis(horizon=h)
                 for h in horizons]
        return 0 if all(c == 0 for c in codes) else 1
    codes = [run_horizon(h) for h in horizons]
    return 0 if all(c == 0 for c in codes) else 1


def run_horizon(horizon):
    """One forecast horizon, all regimes. Plain run
    calls this for day1, day3, day7.
    PREDICT_UNCERTAINTY_ALL_HORIZONS"""
    forecast_path = (
        "data/weather_sample_forecast.csv"
        if horizon == 1 else
        f"data/weather_sample_forecast_day"
        f"{horizon}.csv")
    for path in ["data/weather_sample_actual.csv",
                 forecast_path]:
        if not os.path.exists(path):
            print(f"❌ {path} not found. Run "
                  f"weather_sample.py first.")
            return 1
    actual_lookup, actual_dates, actual_src = \
        load_weather_sample("data/weather_sample_actual.csv")
    forecast_lookup, forecast_dates, forecast_src = \
        load_weather_sample(forecast_path)
    print(f"Actual source: {actual_src}; "
          f"forecast source: {forecast_src}")
    if actual_src != ["archive"] or forecast_src != [
            f"forecast_previous_day{horizon}"]:
        print("❌ Weather sample sources are wrong. "
              "Forecast and actual must stay separate.")
        return 1
    # Start dates need the next day too, because passes
    # cross midnight in the saved geometry.
    dates = [d for d in actual_dates
             if d in forecast_dates]
    sample_dates = []
    date_set = set(dates)
    for d in dates:
        nxt = (pd.Timestamp(d) + pd.Timedelta(days=1)).date()
        if nxt in date_set:
            sample_dates.append(d)
    print(f"Weather sample: {len(dates)} days, "
          f"{len(sample_dates)} usable start days")
    failed = []
    for label, cap, band, deadline, sizes, early, out \
            in REGIMES:
        print(f"\n--- {label}, forecast "
              f"day{horizon} ---")
        try:
            code = run_one(
                label, cap, band, deadline, sizes, early,
                out_for_horizon(out, horizon),
                actual_lookup, forecast_lookup,
                sample_dates)
        except ValueError as e:
            print(f"❌ {e}")
            code = 1
        if code != 0:
            failed.append(label)
    if failed:
        print(f"\nNot completed: {', '.join(failed)}")
        return 1
    return 0



if __name__ == "__main__":
    sys.exit(main())
