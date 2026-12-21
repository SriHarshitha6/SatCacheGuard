# SatCacheGuard — Dashboard ( DASHBOARD_MAIN_ONLY_SIMPLE, DASHBOARD_ALL_VIEWS, DASHBOARD_SAT_COUNT_FIX, DASHBOARD_SIMPLE_ONE_PAGE, DASHBOARD_ML_HORIZONS)
#
# Purpose: show the results the project programs already made.
# This dashboard makes NO predictions itself. It loads
# CSV files from data/, shows their numbers, and stops
# there. The scheduler is the truth; the prediction
# files only show predictions that predict.py already
# saved. There is no live model, no feature engineering,
# no network call, and no carbon or rain calculation
# in this file.
#
# The dashboard reads saved results only.
# Every number here comes from a saved CSV, joined
# on window_id where a join is needed at all. Most
# sections read ONE file each, so no join is needed.
#
# Libraries: streamlit + pandas only. Streamlit was
# already in requirements.txt, so
# this is not a new library for the project. No
# sklearn, no joblib, no plotly needed: charts use
# Streamlit's built-in bar_chart.
#
# Run with (from the project folder):
#   streamlit run dashboard.py
# Run the pipeline first, in order, so the CSVs exist:
#   explore_satellites.py, contact_windows.py,
#   link_budget.py, weather.py, scheduler.py,
#   carbon.py, predict.py
# Missing files are shown as "not run yet", never
# as zero. A missing file must not look like a result.
#
# Self-test (no Streamlit needed, plain Python):
#   python dashboard.py --self-test
# It checks the summary functions on small synthetic
# tables with hand-computed numbers.

import glob
import os
import sys

import pandas as pd


# ------------------------------------------------------------
# SUMMARY FUNCTIONS (pure pandas, no Streamlit)
# ------------------------------------------------------------

def summarize_capacity(df):
    """Mean/median capacity, rate, and per-station means."""
    if df.empty:
        raise ValueError("capacity file has 0 rows")
    by_station = (
        df.groupby("ground_station")["capacity_gb"]
        .agg(["count", "mean"])
        .rename(columns={"count": "passes",
                         "mean": "mean_capacity_gb"})
        .reset_index()
    )
    return {
        "windows": int(len(df)),
        "mean_capacity_gb": float(df["capacity_gb"].mean()),
        "median_capacity_gb": float(df["capacity_gb"].median()),
        "mean_rate_mbps": float(df["mean_rate_mbps"].mean()),
        "mean_snr_db": float(df["mean_snr_db"].mean()),
        "by_station": by_station,
    }


def summarize_schedule(df):
    """Per-size scheduler summary: completion, passes,
    shortfall. Success is 1/0 in the saved file."""
    if df.empty:
        raise ValueError("schedule file has 0 rows")
    out = (
        df.groupby("size_gb")
        .agg(jobs=("success", "size"),
             completion_pct=("success",
                             lambda s: 100.0 * s.mean()),
             mean_passes=("passes_used", "mean"),
             mean_shortfall_gb=("shortfall_gb", "mean"))
        .reset_index()
    )
    return out


def summarize_predictions(df):
    """Model B results on TEST jobs only. Train jobs
    carry pred_success NaN in the saved file and are
    never counted here. Failure = success 0, and a
    predicted failure = pred_success 0."""
    test = df[df["pred_success"].notna()].copy()
    if test.empty:
        raise ValueError("no test predictions in file "
                         "(pred_success is all empty)")
    y_true = test["success"].to_numpy()
    y_pred = test["pred_success"].to_numpy(dtype=int)
    acc = float((y_true == y_pred).mean())
    pred_fail = int((y_pred == 0).sum())
    true_fail = int((y_true == 0).sum())
    tp_fail = int(((y_true == 0) & (y_pred == 0)).sum())
    prec = tp_fail / pred_fail if pred_fail else 0.0
    rec = tp_fail / true_fail if true_fail else 0.0
    return {
        "n_jobs": int(len(df)),
        "n_test": int(len(test)),
        "test_failure_rate_pct": 100.0 * (1.0 - y_true.mean()),
        "accuracy": acc,
        "failure_precision": float(prec),
        "failure_recall": float(rec),
        "n_fail_test": true_fail,
        "n_fail_pred": pred_fail,
    }


def summarize_uncertainty(df):
    """Model B vs physics-on-forecast on test jobs.
    DASHBOARD_ML_HORIZONS"""
    test = df[df["pred_success"].notna()].copy()
    if test.empty:
        raise ValueError("no test predictions in file")
    y = test["success"].to_numpy()
    return {
        "n_test": int(len(test)),
        "model_b_accuracy": float(
            (y == test["pred_success"].to_numpy(
                dtype=int)).mean()),
        "physics_accuracy": float(
            (y == test["forecast_success"].to_numpy(
                dtype=int)).mean()),
    }


def summarize_carbon(df):
    """Per-station mean/total carbon from the saved
    carbon file. The range columns are kept: the
    low/high energy assumption is part of the result."""
    if df.empty:
        raise ValueError("carbon file has 0 rows")
    out = (
        df.groupby("ground_station")
        .agg(jobs=("carbon_g", "size"),
             mean_carbon_g=("carbon_g", "mean"),
             mean_carbon_low_g=("carbon_g_low", "mean"),
             mean_carbon_high_g=("carbon_g_high", "mean"),
             carbon_per_gb_g=("carbon_per_gb_g", "first"),
             grid_intensity=("grid_intensity_gco2e_per_kwh",
                             "first"))
        .reset_index()
    )
    total = float(df["carbon_g"].sum())
    return out, total


def short_name(name):
    """'Hyderabad, India' -> 'Hyderabad'. Short names
    are far easier to read in charts and tables."""
    return str(name).split(",")[0].strip()


def count_satellites(path="data/satellites.txt"):
    """Count TLE satellites: lines starting '1 '."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", errors="ignore") as f:
        return sum(1 for line in f if line.startswith("1 "))


def self_test():
    """Hand-computed checks on synthetic tables."""
    cap = pd.DataFrame([
        {"ground_station": "London, UK", "capacity_gb": 10.0,
         "mean_rate_mbps": 100.0, "mean_snr_db": 0.0},
        {"ground_station": "London, UK", "capacity_gb": 20.0,
         "mean_rate_mbps": 200.0, "mean_snr_db": 2.0},
        {"ground_station": "Hyderabad, India",
         "capacity_gb": 15.0, "mean_rate_mbps": 150.0,
         "mean_snr_db": 1.0},
    ])
    s = summarize_capacity(cap)
    assert s["windows"] == 3
    assert abs(s["mean_capacity_gb"] - 15.0) < 1e-9
    assert abs(s["mean_rate_mbps"] - 150.0) < 1e-9

    sched = pd.DataFrame([
        {"size_gb": 14.0, "success": 1, "passes_used": 2,
         "shortfall_gb": 0.0},
        {"size_gb": 14.0, "success": 0, "passes_used": 3,
         "shortfall_gb": 5.0},
    ])
    summ = summarize_schedule(sched)
    assert abs(float(summ.iloc[0]["completion_pct"]) - 50.0) < 1e-9
    assert abs(float(summ.iloc[0]["mean_shortfall_gb"]) - 2.5) < 1e-9

    pred = pd.DataFrame([
        {"success": 1, "pred_success": 1.0},
        {"success": 0, "pred_success": 0.0},
        {"success": 0, "pred_success": 1.0},
        # Train row: no prediction, must be ignored.
        {"success": 1, "pred_success": float("nan")},
    ])
    p = summarize_predictions(pred)
    assert p["n_test"] == 3
    assert abs(p["accuracy"] - 2.0 / 3.0) < 1e-9
    assert abs(p["failure_precision"] - 1.0) < 1e-9
    assert abs(p["failure_recall"] - 0.5) < 1e-9

    assert short_name("Hyderabad, India") == "Hyderabad"
    assert short_name("London") == "London"
    assert VIEWS["OneWeb — Ku (sparse comparison)"]["tle"] \
        == "data/satellites_oneweb.txt"
    assert VIEWS["Starlink — Ku (main)"]["tle"] \
        == "data/satellites.txt"
    assert [v[0] for v in SIMPLE_VIEWS] == [
        "Starlink Ku", "Starlink Ka", "OneWeb Ku"]

    carb = pd.DataFrame([
        {"ground_station": "London, UK", "carbon_g": 100.0,
         "carbon_g_low": 30.0, "carbon_g_high": 300.0,
         "carbon_per_gb_g": 12.96,
         "grid_intensity_gco2e_per_kwh": 216.0},
    ])
    _, total = summarize_carbon(carb)
    assert abs(total - 100.0) < 1e-9
    print("Self-test: capacity, schedule, prediction, "
          "carbon summaries all match hand-computed numbers")
    print("  ✅ Self-test PASSED")
    return 0


# ------------------------------------------------------------
# FILE SETS — one view per constellation / band.
# Each entry is a file that may not exist yet.
# ------------------------------------------------------------

VIEWS = {
    "Starlink — Ku (main)": {
        "tle": "data/satellites.txt",
        "windows": "data/contact_windows.csv",
        "capacity": "data/link_capacity.csv",
        "capacity_rain": "data/link_capacity_rain.csv",
        "schedule": "data/schedule_results_rain.csv",
        "schedule_fallback": "data/schedule_results.csv",
        "carbon": "data/carbon_results_rain.csv",
        "carbon_fallback": "data/carbon_results.csv",
    },
    "Starlink — Ka (comparison)": {
        "tle": "data/satellites.txt",
        "windows": "data/contact_windows.csv",
        "capacity": "data/link_capacity_ka.csv",
        "capacity_rain": "data/link_capacity_ka_rain.csv",
        "schedule": "data/schedule_results_ka_rain.csv",
        "schedule_fallback": "data/schedule_results_ka.csv",
        "carbon": "data/carbon_results_ka_rain.csv",
        "carbon_fallback": "data/carbon_results_ka.csv",
    },
    "OneWeb — Ku (sparse comparison)": {
        "tle": "data/satellites_oneweb.txt",
        "windows": "data/contact_windows_oneweb.csv",
        "capacity": "data/link_capacity_oneweb.csv",
        "capacity_rain": "data/link_capacity_oneweb_rain.csv",
        "schedule": "data/schedule_results_oneweb_rain.csv",
        "schedule_fallback": "data/schedule_results_oneweb.csv",
        "carbon": "data/carbon_results_oneweb_rain.csv",
        "carbon_fallback": "data/carbon_results_oneweb.csv",
    },
}


def pick(path, fallback=None):
    """First existing file, or None. Missing is shown
    as 'not run yet', never as zero."""
    if path and os.path.exists(path):
        return path
    if fallback and os.path.exists(fallback):
        return fallback
    return None



def load_view(files):
    """Load one view's saved results. Missing = None,
    never zero. Pure pandas, no Streamlit."""
    out = {"satellites": count_satellites(files["tle"])}
    cap_path = pick(files["capacity"])
    if cap_path is None:
        return None
    cap = pd.read_csv(cap_path)
    out["capacity"] = summarize_capacity(cap)
    out["capacity_path"] = cap_path
    rise = pd.to_datetime(cap["rise_utc"], errors="coerce")
    out["date_start"] = rise.min()
    out["date_end"] = rise.max()
    rain_path = pick(files["capacity_rain"])
    out["rain"] = None
    if rain_path is not None:
        rain = pd.read_csv(rain_path, usecols=[
            "capacity_gb", "capacity_rain_gb"])
        out["rain"] = {
            "clear_gb": float(rain["capacity_gb"].mean()),
            "rain_gb": float(
                rain["capacity_rain_gb"].mean()),
            "path": rain_path,
        }
    sched_path = pick(files["schedule"],
                      files["schedule_fallback"])
    out["schedule"] = None
    if sched_path is not None:
        sched = pd.read_csv(sched_path)
        out["schedule"] = {
            "summary": summarize_schedule(sched),
            "jobs": int(len(sched)),
            "deadline_h": float(
                sched["deadline_hours"].iloc[0]),
            "path": sched_path,
        }
    carbon_path = pick(files["carbon"],
                       files["carbon_fallback"])
    out["carbon"] = None
    if carbon_path is not None:
        carb = pd.read_csv(carbon_path)
        csum, total = summarize_carbon(carb)
        out["carbon"] = {
            "summary": csum, "total_kg": total / 1000.0,
            "path": carbon_path,
        }
    return out


SIMPLE_VIEWS = [
    ("Starlink Ku", "Main project",
     "Starlink — Ku (main)"),
    ("Starlink Ka", "Band comparison",
     "Starlink — Ka (comparison)"),
    ("OneWeb Ku", "Sparse comparison",
     "OneWeb — Ku (sparse comparison)"),
]


def main():
    import streamlit as st

    st.set_page_config(page_title="SatCacheGuard",
                       page_icon="🛰️", layout="wide")
    st.title("🛰️ SatCacheGuard")
    st.write(
        "Did satellite passes deliver each cache job "
        "by its deadline? This page only shows saved "
        "results. It makes no prediction itself.")

    views = {}
    cols = st.columns(3)
    for col, (name, role, key) in zip(cols, SIMPLE_VIEWS):
        data = load_view(VIEWS[key])
        views[name] = data
        with col:
            st.subheader(name)
            st.caption(role)
            if data is None:
                st.info("Not run yet.")
                continue
            sats = data["satellites"]
            st.metric(
                "Satellites",
                f"{sats:,}" if sats is not None
                else "unknown")
            st.metric(
                "Passes",
                f"{data['capacity']['windows']:,}")
            st.metric(
                "Data per pass",
                f"{data['capacity']['mean_capacity_gb']:.2f} GB")
            if data["rain"] is not None:
                st.metric(
                    "Data per pass in rain",
                    f"{data['rain']['rain_gb']:.2f} GB")
            if data["schedule"] is not None:
                summ = data["schedule"]["summary"]
                worst = summ["completion_pct"].min()
                st.metric(
                    "Jobs finished by deadline",
                    f"{worst:.0f}%"
                    if (summ["completion_pct"] == worst).all()
                    else f"{worst:.0f}% or more")
                for _, row in summ.iterrows():
                    st.write(
                        f"{row['size_gb']:g} GB job: "
                        f"{row['completion_pct']:.0f}% "
                        f"finished, "
                        f"{row['mean_passes']:.1f} passes")
            if data["carbon"] is not None:
                st.metric(
                    "Carbon, all jobs",
                    f"{data['carbon']['total_kg']:.2f} kg")

    st.divider()
    st.subheader("What this means")
    st.write(
        "• At the main 6-hour deadline, jobs finish "
        "in clear sky and in rain in all three views, "
        "when the scheduler file is present.")
    st.write(
        "• Ka passes carry less data than Ku passes, "
        "so Ka jobs need more passes.")
    st.write(
        "• OneWeb has far fewer satellites and passes "
        "than Starlink. Failures appear only in hard "
        "tests: short deadline and very big jobs.")
    st.write(
        "• Carbon is a report only. It does not change "
        "any scheduler choice. Always read its range "
        "in Details, not one number alone.")

    with st.expander("Details (tables, ML test, limits)"):
        for name, role, key in SIMPLE_VIEWS:
            data = views[name]
            st.subheader(name)
            if data is None:
                st.write("Not run yet.")
                continue
            st.caption(
                f"Dates: {data['date_start']} to "
                f"{data['date_end']} • "
                f"Capacity file: {data['capacity_path']}")
            by_station = data["capacity"][
                "by_station"].copy()
            by_station["Station"] = by_station[
                "ground_station"].map(short_name)
            st.dataframe(
                by_station[["Station", "passes",
                            "mean_capacity_gb"]].rename(
                    columns={
                        "passes": "Passes",
                        "mean_capacity_gb":
                            "Mean GB per pass"}),
                hide_index=True, width="stretch")
            if data["schedule"] is not None:
                st.caption(
                    "Scheduler file: "
                    f"{data['schedule']['path']} • "
                    f"{data['schedule']['jobs']} jobs • "
                    f"deadline "
                    f"{data['schedule']['deadline_h']:g} h")
                st.dataframe(
                    data["schedule"]["summary"].rename(
                        columns={
                            "size_gb": "Job size (GB)",
                            "jobs": "Jobs",
                            "completion_pct":
                                "Finished (%)",
                            "mean_passes": "Mean passes",
                            "mean_shortfall_gb":
                                "Mean shortfall (GB)"}),
                    hide_index=True, width="stretch")
            if data["carbon"] is not None:
                st.caption(
                    "Carbon file: "
                    f"{data['carbon']['path']}")
                csum = data["carbon"]["summary"].copy()
                csum["Station"] = csum[
                    "ground_station"].map(short_name)
                st.dataframe(
                    csum[["Station", "jobs",
                          "mean_carbon_g",
                          "mean_carbon_low_g",
                          "mean_carbon_high_g",
                          "carbon_per_gb_g"]].rename(
                        columns={
                            "jobs": "Jobs",
                            "mean_carbon_g":
                                "Mean carbon (g/job)",
                            "mean_carbon_low_g":
                                "Low (g)",
                            "mean_carbon_high_g":
                                "High (g)",
                            "carbon_per_gb_g":
                                "g per GB"}),
                    hide_index=True, width="stretch")

        st.subheader("ML early-prediction test")
        pred_files = sorted(
            f for f in glob.glob("data/predictions*.csv")
            if "uncertainty" not in f)
        if not pred_files:
            st.write("Not run yet.")
        for path in pred_files:
            try:
                p = summarize_predictions(
                    pd.read_csv(path))
            except (ValueError, KeyError) as e:
                st.warning(f"{path}: cannot summarise ({e})")
                continue
            st.write(
                f"{path}: Model B accuracy "
                f"{p['accuracy']:.3f} on "
                f"{p['n_test']:,} test jobs; failure "
                f"precision {p['failure_precision']:.3f}, "
                f"recall {p['failure_recall']:.3f}.")
        st.subheader("ML forecast-uncertainty test")
        unc_files = sorted(glob.glob(
            "data/predictions_uncertainty*.csv"))
        if not unc_files:
            st.write("Not run yet.")
        for path in unc_files:
            try:
                u = summarize_uncertainty(
                    pd.read_csv(path))
            except (ValueError, KeyError) as e:
                st.warning(f"{path}: cannot summarise ({e})")
                continue
            st.write(
                f"{path}: Model B "
                f"{u['model_b_accuracy']:.3f}, "
                f"physics-on-forecast "
                f"{u['physics_accuracy']:.3f} on "
                f"{u['n_test']:,} test jobs.")
        st.caption(
            "ML is integrated and tested, not the main "
            "tool. This version is optimisation-first; "
            "physics scheduler is the truth. ML shows "
            "small day-7 signal only.")
        st.caption(
            "Limits: calibrated link budget "
            "(EIRP+G/T = 30 dB, not a SpaceX spec); "
            "archive rain is model grid-cell output, "
            "not a rain gauge; carbon range; lossless "
            "handover assumption; no real operator "
            "logs; results are model-based.")

if __name__ == "__main__":
    if "--self-test" in sys.argv:
        sys.exit(self_test())
    main()
