# SatCacheGuard — PREDICT_STALE_GUARD
# SatCacheGuard — Early risk prediction ( final layer)
# PREDICT_LOOKAHEAD_LABEL
#
# Purpose: at the START of a sync job, predict whether the job
# will finish by its deadline. This is an early warning, not
# a replacement for the scheduler. The scheduler (scheduler.py)
# is the truth: it adds up real capacity over the whole
# deadline. This file only asks: can we guess that outcome
# early, from what is known at the start?
#
# Label-validity design:
#   * The label is the scheduler outcome for the whole job
#     (success = capacity by the deadline reaches D).
#   * The features use ONLY passes starting in the first
#     --early-minutes of the job, plus the job size, the
#     deadline, the station, and the start time. They never
#     use the total capacity over the whole deadline, never
#     use later passes, and never use the label itself.
#     Using the full-deadline total as a feature would be
#     label leakage: the label IS that total
#     reaching D, so the model would just re-learn it.
#   * The split is by TIME, not random: train on earlier
#     jobs, test on later jobs. A random split would let
#     the model learn from neighbouring jobs in the same
#     hour and flatter the score.
#   * Two baselines are reported on the same test jobs:
#     always say success, and the simple early-capacity
#     rule (early capacity alone reaches D). If the ML
#     model does not beat both, it has earned no place
#     in project reporting. That decision rule is in the header
#     of this file on purpose.
#
# Real-world limit, stated plainly: orbit timing from TLEs
# is predictable, so in a perfect world the scheduler
# calculation alone would be enough and ML would add
# nothing. ML can only help where the world is uncertain
# (rain forecast, link quality, a satellite being busy).
# This file tests ML on simulated capacity only, so a
# good score here does NOT prove it will work on a real
# operator feed. That limit is documented in the README.
#
# Libraries: pandas + numpy + stdlib only, the same as
# link_budget.py / scheduler.py. No sklearn: the logistic
# regression below is written in numpy so the file runs
# on the same Windows setup with nothing new to install.
#
# Usage:
#   python predict.py --self-test
#   python predict.py --in data/link_capacity_oneweb_rain_sched.csv \
#       --sizes 14 20 24 28 30 50 --deadline-hours 1 \
#       --out data/predictions_oneweb_rain_T1.csv
#   (Defaults --in data/link_capacity.csv --sizes 1.5 6 14
#    --deadline-hours 6 are the Starlink primary run; use
#    explicit paths for OneWeb, as with the other steps,
#    so Starlink files are not overwritten.)
#
# Output: one row per job, with the early features, the
# scheduler label, and the model prediction + probability
# on test jobs (train jobs carry prediction NaN). The
# summary printed to the screen is the result to report;
# the CSV is the audit trail.

import argparse
import sys

import numpy as np
import pandas as pd

DEFAULT_SIZES_GB = [1.5, 6.0, 14.0]
DEFAULT_DEADLINE_HOURS = 6.0
DEFAULT_EARLY_MINUTES = 30.0
DEFAULT_TEST_FRACTION = 0.3


def _lookahead_capacity(passes, size_gb, deadline_end):
    """Best one-antenna capacity by deadline, DP.
    Label truth matches scheduler.py lookahead main.
    PREDICT_LOOKAHEAD_LABEL"""
    block = passes[passes["set_utc"] <= deadline_end]
    if block.empty:
        return 0.0
    block = block.sort_values("set_utc")
    rises = block["rise_utc"].to_numpy(
        dtype="datetime64[ns]").astype("int64")
    sets = block["set_utc"].to_numpy(
        dtype="datetime64[ns]").astype("int64")
    caps = block["capacity_gb"].to_numpy(dtype=float)
    pred = np.searchsorted(sets, rises, side="right")
    best = np.zeros(len(block) + 1, dtype=float)
    for i in range(1, len(block) + 1):
        best[i] = max(best[i - 1],
                      caps[i - 1] + best[pred[i - 1]])
    return float(min(best[-1], size_gb))

def build_jobs(df, sizes_gb, deadline_hours, early_minutes):
    """One row per job, with leakage-free early features.

    Jobs start at t0 + k*T, one per station per T-block,
    the same block rule as scheduler.py. The label is the
    lookahead success over the FULL deadline. Every feature
    comes from passes starting in the first `early_minutes`
    of the job only, plus size / deadline / station / time.
    The full-deadline total capacity is NEVER a feature:
    it is only used, through _lookahead_capacity, to make
    the label.
    """
    need = ["ground_station", "rise_utc", "set_utc",
            "capacity_gb", "duration_min", "peak_elev_deg"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing columns (is this a link_capacity file?): "
            f"{missing}")
    if df.empty:
        raise ValueError("input file has 0 rows")

    df = df.copy()
    df["rise_utc"] = pd.to_datetime(df["rise_utc"])
    df["set_utc"] = pd.to_datetime(df["set_utc"])
    df = df.sort_values(["ground_station", "rise_utc"])
    if "rainfall_rate_mmhr" not in df.columns:
        df["rainfall_rate_mmhr"] = 0.0

    t0 = df["rise_utc"].min()
    t_end = df["set_utc"].max()
    horizon_h = (t_end - t0).total_seconds() / 3600.0
    n_blocks = max(1, int(horizon_h // deadline_hours))
    early = pd.Timedelta(minutes=early_minutes)

    rows = []
    for gs, sub in df.groupby("ground_station"):
        for k in range(n_blocks):
            start = t0 + pd.Timedelta(hours=k * deadline_hours)
            end = start + pd.Timedelta(hours=deadline_hours)
            block = sub[(sub["rise_utc"] >= start)
                        & (sub["rise_utc"] < end)]
            if block.empty:
                continue
            # Early subset: passes STARTING in the first
            # early_minutes. Their full predicted capacity
            # is known at the start from the TLE profile,
            # so it is a start-time feature, not a look
            # into the outcome.
            early_block = block[block["rise_utc"] < start + early]
            for size in sizes_gb:
                total = _lookahead_capacity(block, size, end)
                label = 1 if total >= size else 0
                early_cap = _lookahead_capacity(early_block, size,
                                             start + early)
                if len(early_block):
                    first = early_block.iloc[0]
                    first_cap = float(first["capacity_gb"])
                    first_peak = float(first["peak_elev_deg"])
                    first_dur = float(first["duration_min"])
                    first_rain = float(first["rainfall_rate_mmhr"])
                    wait_min = ((first["rise_utc"] - start)
                                .total_seconds() / 60.0)
                    if len(early_block) > 1:
                        second = early_block.iloc[1]
                        gap_min = ((second["rise_utc"]
                                    - first["set_utc"])
                                   .total_seconds() / 60.0)
                    else:
                        gap_min = -1.0
                    mean_peak = float(early_block["peak_elev_deg"].mean())
                    max_peak = float(early_block["peak_elev_deg"].max())
                    early_rain = float(early_block["rainfall_rate_mmhr"].mean())
                else:
                    first_cap = 0.0
                    first_peak = 0.0
                    first_dur = 0.0
                    first_rain = 0.0
                    wait_min = early_minutes
                    gap_min = -1.0
                    mean_peak = 0.0
                    max_peak = 0.0
                    early_rain = 0.0
                rows.append({
                    "ground_station": gs,
                    "job_block": k,
                    "job_start_utc": start,
                    "deadline_utc": end,
                    "size_gb": float(size),
                    "deadline_hours": float(deadline_hours),
                    "start_hour": int(start.hour),
                    "n_early_passes": int(len(early_block)),
                    "early_capacity_gb": round(early_cap, 3),
                    "first_pass_capacity_gb": round(first_cap, 3),
                    "first_pass_peak_elev_deg": round(first_peak, 1),
                    "first_pass_duration_min": round(first_dur, 2),
                    "first_pass_rain_mmhr": round(first_rain, 1),
                    "wait_first_pass_min": round(wait_min, 2),
                    "gap_to_second_pass_min": round(gap_min, 2),
                    "mean_early_peak_elev_deg": round(mean_peak, 1),
                    "max_early_peak_elev_deg": round(max_peak, 1),
                    "early_rain_mean_mmhr": round(early_rain, 2),
                    # Label only. Never a feature.
                    "success": int(label),
                })
    jobs = pd.DataFrame(rows)
    if jobs.empty:
        raise ValueError("no jobs built — check the input file")
    return jobs


# Feature sets. "capacity_gb" and any full-deadline total
# must never appear here: that is the leakage guard, in
# code, not just in words. build_jobs() does not even
# carry a total-capacity column, so it cannot leak.
FEATURES_A = ["size_gb", "deadline_hours", "start_hour"]
FEATURES_B = FEATURES_A + [
    "n_early_passes", "early_capacity_gb",
    "first_pass_capacity_gb", "first_pass_peak_elev_deg",
    "first_pass_duration_min", "first_pass_rain_mmhr",
    "wait_first_pass_min", "gap_to_second_pass_min",
    "mean_early_peak_elev_deg", "max_early_peak_elev_deg",
    "early_rain_mean_mmhr",
]


def _design(jobs, features):
    """Features + station one-hot. Returns (X, names)."""
    cols = list(features)
    x_parts = [jobs[cols].to_numpy(dtype=float)]
    names = list(cols)
    stations = sorted(jobs["ground_station"].unique())
    for st in stations[1:]:
        x_parts.append((jobs["ground_station"] == st)
                       .to_numpy(dtype=float)[:, None])
        names.append(f"station={st}")
    return np.hstack(x_parts), names


def _standardise(x_train, x_test):
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (x_train - mu) / sd, (x_test - mu) / sd, mu, sd


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logistic(x, y, l2=1.0, lr=0.1, steps=500):
    """Logistic regression in numpy, no new library.

    Deterministic: weights start at zero, fixed step
    count. Raises if the training labels have only one
    class — a model cannot learn success vs failure
    from successes alone, and saying so is the check.
    """
    y = y.astype(float)
    if len(np.unique(y)) < 2:
        raise ValueError(
            "training labels have only one class "
            f"({int(y[0])}); add harder jobs (shorter "
            "deadline / bigger size / Ka) so failures "
            "appear before training an ML model")
    n, d = x.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(steps):
        p = _sigmoid(x @ w + b)
        err = p - y
        w -= lr * (x.T @ err / n + l2 * w / n)
        b -= lr * err.mean()
    return w, b


def _metrics(y_true, y_pred):
    """Accuracy + failure-class (label 0) precision/recall."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    acc = float((y_true == y_pred).mean())
    tp_fail = int(((y_true == 0) & (y_pred == 0)).sum())
    pred_fail = int((y_pred == 0).sum())
    true_fail = int((y_true == 0).sum())
    prec = tp_fail / pred_fail if pred_fail else 0.0
    rec = tp_fail / true_fail if true_fail else 0.0
    return acc, prec, rec, tp_fail, pred_fail, true_fail


def run_predict(jobs, test_fraction=0.3):
    """Temporal split, two models, two baselines.

    Jobs are sorted by start time; the last
    `test_fraction` are the test set. No shuffling.
    Returns (jobs_with_predictions, summary_dict).
    """
    jobs = jobs.sort_values(
        ["job_start_utc", "ground_station", "size_gb"]
    ).reset_index(drop=True)
    n = len(jobs)
    n_test = max(1, int(round(n * test_fraction)))
    n_train = n - n_test
    train = jobs.iloc[:n_train]
    test = jobs.iloc[n_train:]
    y_train = train["success"].to_numpy()
    y_test = test["success"].to_numpy()

    out = jobs.copy()
    out["pred_success"] = np.nan
    out["prob_success"] = np.nan

    # Baselines on the test set, same early info only.
    always = np.ones_like(y_test)
    early_rule = (test["early_capacity_gb"].to_numpy()
                  >= test["size_gb"].to_numpy()).astype(int)

    results = {}
    for name, feats in [("A_size_deadline_station", FEATURES_A),
                        ("B_plus_early_passes", FEATURES_B)]:
        x_all, _ = _design(jobs, feats)
        x_tr, x_te, _, _ = _standardise(
            x_all[:n_train], x_all[n_train:])
        w, b = fit_logistic(x_tr, y_train)
        prob = _sigmoid(x_te @ w + b)
        pred = (prob >= 0.5).astype(int)
        acc, prec, rec, tp, pf, tf = _metrics(y_test, pred)
        results[name] = {
            "accuracy": acc, "failure_precision": prec,
            "failure_recall": rec, "n_test": int(n_test),
            "n_fail_test": tf, "n_fail_pred": pf,
        }
        if name == "B_plus_early_passes":
            out.loc[out.index[n_train:], "pred_success"] = pred
            out.loc[out.index[n_train:], "prob_success"] = np.round(prob, 3)
    results["baseline_always_success"] = {
        "accuracy": float((y_test == always).mean())}
    acc, prec, rec, tp, pf, tf = _metrics(y_test, early_rule)
    results["baseline_early_capacity_rule"] = {
        "accuracy": acc, "failure_precision": prec,
        "failure_recall": rec}
    results["n_train"] = int(n_train)
    results["n_test"] = int(n_test)
    results["train_failure_rate"] = float(1.0 - y_train.mean())
    results["test_failure_rate"] = float(1.0 - y_test.mean())
    return out, results


def self_test():
    """Synthetic check: one pass per job, so the label is
    exactly early capacity reaching D. The model must
    learn that, the early-capacity rule must be perfect,
    and the full-deadline total must not be a feature."""
    assert "capacity_gb" not in FEATURES_A + FEATURES_B, \
        "leakage: total capacity must not be a feature"
    assert not any("total" in f for f in FEATURES_A + FEATURES_B), \
        "leakage: no total-capacity feature allowed"

    rows = []
    base = pd.Timestamp("2026-11-23 00:00", tz="UTC")
    wid = 0
    # One pass per station per hour-block. Even blocks carry
    # 20 GB (succeed), odd blocks 2 GB (fail). Two passes
    # in one block would be added together by the greedy
    # scheduler, so capacity must vary BY BLOCK, not
    # within a block.
    for block in range(20):
        cap = 20.0 if block % 2 == 0 else 2.0
        for gs in ["Station A", "Station B"]:
            wid += 1
            start = base + pd.Timedelta(hours=block)
            rows.append({
                "window_id": wid,
                "ground_station": gs,
                "rise_utc": start + pd.Timedelta(minutes=5),
                "set_utc": start + pd.Timedelta(minutes=15),
                "capacity_gb": cap,
                "duration_min": 10.0,
                "peak_elev_deg": 40.0,
                "rainfall_rate_mmhr": 0.0,
            })
    df = pd.DataFrame(rows)
    jobs = build_jobs(df, sizes_gb=[10.0], deadline_hours=1.0,
                      early_minutes=30.0)
    # Horizon is rise-min to set-max, so only 19 full
    # 1-hour blocks fit: 19 blocks x 2 stations = 38 jobs,
    # 10 even blocks succeed (20) and 9 odd fail (18).
    assert len(jobs) == 38, f"expected 38 jobs, got {len(jobs)}"
    assert jobs["success"].sum() == 20, \
        "synthetic labels are wrong — stop here"
    out, res = run_predict(jobs, test_fraction=0.3)
    acc_b = res["B_plus_early_passes"]["accuracy"]
    acc_rule = res["baseline_early_capacity_rule"]["accuracy"]
    print("Self-test: 38 synthetic jobs, 20 succeed / 18 fail")
    print(f"  Model B accuracy (test): {acc_b:.3f} (expect >= 0.90)")
    print(f"  Early-capacity rule:     {acc_rule:.3f} (expect 1.000)")
    print(f"  Train failure rate: {res['train_failure_rate']:.2f}, "
          f"test: {res['test_failure_rate']:.2f}")
    assert acc_rule == 1.0, "early-capacity rule must be perfect here"
    assert acc_b >= 0.90, "logistic model did not learn the split"
    assert out["pred_success"].notna().sum() == res["n_test"], \
        "predictions must cover exactly the test jobs"
    print("  ✅ Self-test PASSED")
    return 0


# All runs made by a plain "python predict.py" with
# no file names. Each line is (label, input file,
# output file, deadline hours, job sizes, early
# window minutes). These are the three failure
# reported regimes: the primary 6-hour run
# has no failures, so predict.py correctly refuses
# there, and that refusal is NOT one of these runs.
# A run is skipped, with a plain reason, if its
# input file does not exist yet. A refusal to train
# (only one class of labels) is reported and does
# not stop the other runs.
ALL_RUNS = [
    ("OneWeb Ku, rain, 1 h",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/predictions_oneweb_rain_T1.csv",
     1.0, [14.0, 20.0, 24.0, 28.0, 30.0, 50.0], 30.0),
    ("Starlink Ka, rain, 1 h",
     "data/link_capacity_ka_rain_sched.csv",
     "data/predictions_starlink_ka_rain_T1.csv",
     1.0, [14.0, 20.0, 24.0, 28.0, 30.0, 50.0], 30.0),
    ("Starlink Ku, rain, 30 min",
     "data/link_capacity_rain_sched.csv",
     "data/predictions_starlink_ku_rain_T0.5.csv",
     0.5, [14.0, 20.0, 24.0, 28.0, 30.0, 50.0], 10.0),
]


def run_one(inp, out, sizes, deadline_hours, early_minutes,
            test_fraction):
    """One prediction run. Returns 0, 1, or 2 if skipped."""
    import os
    if not os.path.exists(inp):
        print(f"SKIPPED: {inp} does not exist yet — "
              f"run link_budget.py / weather.py first.")
        return 2
    try:
        df = pd.read_csv(inp)
    except FileNotFoundError:
        print(f"❌ {inp} not found.")
        return 1
    try:
        jobs = build_jobs(df, sizes, deadline_hours,
                          early_minutes)
        out_df, res = run_predict(jobs, test_fraction)
    except ValueError as e:
        # PREDICT_STALE_GUARD: remove stale prediction
        # file so dashboard cannot show old greedy-label
        # ML numbers for a regime that now refuses.
        if os.path.exists(out):
            os.remove(out)
            print(f"Removed stale {out}")
        print(f"❌ {e}")
        print("   This is the guard working: no failure "
              "examples to learn from in this regime. "
              "The scheduler result still stands.")
        return 1

    print("=" * 60)
    print("  SatCacheGuard — Early risk prediction ")
    print("=" * 60)
    print(f"  Jobs            : {len(jobs)} "
          f"(train {res['n_train']}, test {res['n_test']}, "
          f"split by time, no shuffling)")
    print(f"  Early window    : first {early_minutes:g} min "
          f"of each job only — no later passes used")
    print(f"  Failure rate    : train "
          f"{100 * res['train_failure_rate']:.1f}%, test "
          f"{100 * res['test_failure_rate']:.1f}%")
    for name in ["A_size_deadline_station", "B_plus_early_passes"]:
        r = res[name]
        print(f"  {name}: accuracy {r['accuracy']:.3f}, "
              f"failure precision {r['failure_precision']:.3f}, "
              f"failure recall {r['failure_recall']:.3f} "
              f"({r['n_fail_pred']} failures predicted, "
              f"{r['n_fail_test']} true in test)")
    print(f"  Baseline always-success: accuracy "
          f"{res['baseline_always_success']['accuracy']:.3f}")
    r = res["baseline_early_capacity_rule"]
    print(f"  Baseline early-capacity rule: accuracy "
          f"{r['accuracy']:.3f}, failure precision "
          f"{r['failure_precision']:.3f}, failure recall "
          f"{r['failure_recall']:.3f}")
    print("  Decision rule: ML earns a place in the project "
          "only if Model B beats BOTH baselines on test jobs.")
    out_df.to_csv(out, index=False)
    print(f"  ✅ Saved to {out} ({len(out_df)} rows)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default=None,
                        help="one run only; no --in/--out/"
                             "--sizes/--deadline-hours/"
                             "--early-minutes runs all three "
                             "failure regimes")
    parser.add_argument("--out", default=None)
    parser.add_argument("--sizes", type=float, nargs="+",
                        default=None)
    parser.add_argument("--deadline-hours", type=float,
                        default=None)
    parser.add_argument("--early-minutes", type=float,
                        default=None)
    parser.add_argument("--test-fraction", type=float,
                        default=DEFAULT_TEST_FRACTION)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not 0.05 <= args.test_fraction <= 0.5:
        print("❌ --test-fraction must be between 0.05 and 0.5")
        return 1

    if args.inp is None and args.out is None \
            and args.sizes is None \
            and args.deadline_hours is None \
            and args.early_minutes is None:
        runs = [(label, inp, out, t, s, e)
                for label, inp, out, t, s, e in ALL_RUNS]
    else:
        runs = [("Single run",
                 args.inp or "data/link_capacity.csv",
                 args.out or "data/predictions.csv",
                 args.deadline_hours
                 if args.deadline_hours is not None
                 else DEFAULT_DEADLINE_HOURS,
                 args.sizes or DEFAULT_SIZES_GB,
                 args.early_minutes
                 if args.early_minutes is not None
                 else DEFAULT_EARLY_MINUTES)]

    skipped = []
    refused = []
    for label, inp, out, deadline, sizes, early in runs:
        print(f"\n--- {label} ---")
        code = run_one(inp, out, sizes, deadline, early,
                       args.test_fraction)
        if code == 2:
            skipped.append(label)
            continue
        if code != 0:
            refused.append(label)
            continue
    if skipped:
        print(f"\nSkipped {len(skipped)} run(s) whose input "
              f"file does not exist yet:")
        for label in skipped:
            print(f"  - {label}")
    if refused:
        print(f"\nNot trained {len(refused)} run(s) "
              f"(guard: only one class of labels):")
        for label in refused:
            print(f"  - {label}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
