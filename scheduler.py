# ============================================================
# SatCacheGuard — Scheduler (per-job sync, one antenna)
# SCHEDULER_LOOKAHEAD_BASELINE, SCHEDULER_LOOKAHEAD_MAIN
#
# Reads data/link_capacity.csv (every pass with its
# capacity C in GB, from link_budget.py) and answers the
# failure question from failure_definition_v2.md:
#   a job of size D fails if sum(C before deadline T) < D.
#
# How it works, in plain words:
#   - A job is one cache update for one ground station.
#     Size D (GB), deadline T (hours). Default D is the
#     three movie sizes 1.5 / 6 / 14 GB, T is 6 hours.
#   - Jobs start at the beginning of each T-hour block,
#     one job per station per block. For T = 6 hours in a
#     24-hour file that is 4 jobs per station, 20 jobs
#     per size. Jobs in different blocks do not compete
#     for the antenna; inside one block, they do.
#   - Inside a block, the scheduler takes passes in
#     time order (earliest first) and adds their C until
#     D is reached or the deadline passes. It is greedy
#     and simple on purpose, so the result is easy to
#     check by hand.
#   - ONE ANTENNA RULE (the point of this file): a ground
#     station can follow only one satellite at a time.
#     If a pass overlaps a pass already taken, it is
#     skipped, even if it is big. Adding up C over ALL
#     passes in the block, ignoring overlap, is only an
#     upper bound — the "sum-all" baseline below prints
#     it, so results can show how optimistic it is.
#
# What this file reports, per job:
#   - success (1/0): finished by the deadline?
#   - completion time: when D was reached, or blank
#   - passes used: how many passes it took
#   - capacity used: sum(C) of the passes actually used
#   - shortfall: D - capacity by the deadline (0 if done)
#   - delay: extra time after T until the job finally
#     finishes, using later passes (0 if done on time)
#
# Baselines (for run provenance, so one number is not alone):
#   - greedy (this scheduler): earliest first, one antenna.
#   - sum-all: add up every pass in the block, ignoring
#     overlap. Upper bound only, not achievable.
#   - lookahead: best non-overlapping pass set by
#     dynamic programming. Achievable upper bound for
#     one antenna; shows greedy optimality gap.
#   - first-pass-only: the job must fit in the first pass
#     in its block, or it fails.
#     why resumability matters (Reviewer 1).
#
# Design basis: job-level failure, resumable multi-pass delivery,
#     and scheduler outcomes from real windows and capacity.
#   - What is NOT here yet: rain (weather.py will lower
#     C), carbon (a later objective), and the OneWeb
#     sparse comparison (same code, different input file).
#     Clear-sky, dense Starlink only, for now.
#
# Run:
#   python scheduler.py --self-test
#   python scheduler.py --in data/test_capacity.csv --out data/test_schedule.csv
#   python scheduler.py
#
# Uses only numpy, pandas and the standard library —
# the same libraries as contact_windows.py. No network.
# T and D are parameters, not hard-coded: change them
# with --deadline-hours and --sizes. link_budget.py
# does not need them at all.
# ============================================================

import argparse
import sys

import numpy as np
import pandas as pd

# ------------------------------------------------------------
# CONFIGURATION — defaults from failure_definition_v2.md.
# Change them with the --flags below; every value used is
# printed in the summary.
# ------------------------------------------------------------

DEFAULT_SIZES_GB = [1.5, 6.0, 14.0]   # Standard / HD / 4K movie
DEFAULT_DEADLINE_HOURS = 6.0          # primary T (sensitivity: 3, 12, 24)


# ------------------------------------------------------------
# ONE JOB, GREEDY, ONE ANTENNA
# ------------------------------------------------------------

def greedy_job(passes, size_gb, deadline_end):
    """passes: DataFrame for one station + one block, sorted
    by rise_utc, with capacity_gb, rise_utc, set_utc.
    deadline_end: Timestamp — job must finish by this time.
    Returns a dict: success, passes_used, capacity_gb,
    shortfall_gb, completion_utc (or None), delay_hours.
    Greedy earliest-first, skipping any pass that overlaps
    the last pass taken (one antenna)."""
    taken_end = None
    used = 0
    capacity = 0.0
    completion = None

    for _, p in passes.iterrows():
        if capacity >= size_gb:
            break
        if p["set_utc"] <= deadline_end and p["rise_utc"] < deadline_end:
            # Pass must end by the deadline to count fully.
            # A pass that runs past the deadline is skipped
            # here on purpose: C is for the whole pass, and
            # splitting a pass across the deadline would
            # need a part-pass capacity the file does not
            # carry. This is conservative, and it is stated.
            if taken_end is not None and p["rise_utc"] < taken_end:
                continue  # overlaps the pass already taken
            taken_end = p["set_utc"]
            used += 1
            capacity += float(p["capacity_gb"])
            if capacity >= size_gb:
                completion = p["set_utc"]

    # Delay: if it failed, keep taking later passes (after
    # the deadline, same one-antenna rule) until D is met.
    delay_hours = 0.0
    if completion is None:
        extra = 0.0
        for _, p in passes.iterrows():
            if p["rise_utc"] < deadline_end:
                continue
            if taken_end is not None and p["rise_utc"] < taken_end:
                continue
            taken_end = p["set_utc"]
            used += 1
            extra += float(p["capacity_gb"])
            if capacity + extra >= size_gb:
                delay_hours = ((p["set_utc"] - deadline_end)
                               .total_seconds() / 3600.0)
                completion = p["set_utc"]
                break
        if completion is None:
            # Never finishes inside this file: delay is
            # unknown, shortfall is what is left.
            delay_hours = float("nan")

    return {
        "success": 1 if completion is not None
                   and completion <= deadline_end else 0,
        "passes_used": used,
        "capacity_gb": round(capacity, 3),
        "shortfall_gb": round(max(size_gb - capacity, 0.0), 3),
        "completion_utc": completion,
        "delay_hours": delay_hours,
    }


def lookahead_chosen(passes, deadline_end):
    """Best non-overlapping pass set ending by deadline.
    DP weighted interval scheduling, reconstruct chosen.
    SCHEDULER_LOOKAHEAD_MAIN"""
    block = passes[passes["set_utc"] <= deadline_end]
    if block.empty:
        return block, 0.0
    block = block.sort_values("set_utc").reset_index(drop=True)
    rises = block["rise_utc"].to_numpy(
        dtype="datetime64[ns]").astype("int64")
    sets = block["set_utc"].to_numpy(
        dtype="datetime64[ns]").astype("int64")
    caps = block["capacity_gb"].to_numpy(dtype=float)
    pred = np.searchsorted(sets, rises, side="right")
    best = np.zeros(len(block) + 1, dtype=float)
    take = np.zeros(len(block) + 1, dtype=bool)
    for i in range(1, len(block) + 1):
        take_val = caps[i - 1] + best[pred[i - 1]]
        if take_val > best[i - 1]:
            best[i] = take_val
            take[i] = True
        else:
            best[i] = best[i - 1]
    chosen_idx = []
    i = len(block)
    while i > 0:
        if take[i]:
            chosen_idx.append(i - 1)
            i = int(pred[i - 1])
        else:
            i -= 1
    chosen = block.iloc[sorted(chosen_idx)].sort_values(
        "rise_utc")
    return chosen, float(best[-1])


def schedule_job(passes, size_gb, deadline_end,
                 later_passes=None):
    """Main scheduler: lookahead best one-antenna set.
    Pass must end by deadline to count fully. If job
    fails, delay uses lookahead over later passes in
    same station file when provided."""
    chosen, total = lookahead_chosen(passes, deadline_end)
    capacity = 0.0
    used = 0
    completion = None
    for _, p in chosen.iterrows():
        if capacity >= size_gb:
            break
        used += 1
        capacity += float(p["capacity_gb"])
        if capacity >= size_gb:
            completion = p["set_utc"]
    success = int(total >= size_gb)
    delay_hours = 0.0
    if not success:
        delay_hours = float("nan")
        if later_passes is not None and len(later_passes):
            # Earliest later end time where lookahead
            # capacity from job start reaches D.
            ends = sorted(later_passes.loc[
                later_passes["set_utc"] > deadline_end,
                "set_utc"].unique())
            lo, hi = 0, len(ends) - 1
            found = None
            while lo <= hi:
                mid = (lo + hi) // 2
                _, cap = lookahead_chosen(
                    later_passes, pd.Timestamp(ends[mid]))
                if cap >= size_gb:
                    found = ends[mid]
                    hi = mid - 1
                else:
                    lo = mid + 1
            if found is not None:
                completion = pd.Timestamp(found)
                delay_hours = (
                    (completion - deadline_end)
                    .total_seconds() / 3600.0)
    return {
        "success": success,
        "passes_used": used if success else len(chosen),
        "capacity_gb": round(capacity if success else total, 3),
        "shortfall_gb": round(max(size_gb - total, 0.0), 3),
        "completion_utc": completion,
        "delay_hours": delay_hours,
    }


def sum_all_baseline(passes, size_gb, deadline_end):
    """Upper bound: add up every pass ending by the deadline,
    ignoring overlap. Returns 1 if that sum reaches D."""
    total = passes.loc[passes["set_utc"] <= deadline_end,
                       "capacity_gb"].sum()
    return 1 if total >= size_gb else 0


def first_pass_baseline(passes, size_gb, deadline_end):
    """First-pass baseline: the job must fit in the first pass in the
    block, or it fails. Returns 1 if the first pass alone
    reaches D."""
    in_block = passes.loc[passes["set_utc"] <= deadline_end]
    if in_block.empty:
        return 0
    return 1 if float(in_block.iloc[0]["capacity_gb"]) >= size_gb \
        else 0


def lookahead_capacity(passes, deadline_end):
    """Best one-antenna capacity by deadline."""
    _, total = lookahead_chosen(passes, deadline_end)
    return total


# ------------------------------------------------------------
# WHOLE FILE
# ------------------------------------------------------------

def run_schedule(df, sizes_gb, deadline_hours):
    """df: link_capacity.csv. Returns (jobs DataFrame,
    summary dict). Jobs start at t0 + k*T, one per station
    per T-block, where t0 is the earliest rise_utc."""
    need = ["window_id", "ground_station", "rise_utc",
            "set_utc", "capacity_gb"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(
            f"missing columns (is this link_capacity.csv?): "
            f"{missing}")
    if df.empty:
        raise ValueError("input file has 0 rows")

    df = df.copy()
    df["rise_utc"] = pd.to_datetime(df["rise_utc"])
    df["set_utc"] = pd.to_datetime(df["set_utc"])
    df = df.sort_values(["ground_station", "rise_utc"])

    t0 = df["rise_utc"].min()
    t_end = df["set_utc"].max()
    horizon_h = (t_end - t0).total_seconds() / 3600.0
    n_blocks = max(1, int(horizon_h // deadline_hours))

    rows = []
    for gs, sub in df.groupby("ground_station"):
        for k in range(n_blocks):
            start = t0 + pd.Timedelta(hours=k * deadline_hours)
            end = start + pd.Timedelta(hours=deadline_hours)
            block = sub[(sub["rise_utc"] >= start)
                        & (sub["rise_utc"] < end)]
            if block.empty:
                continue
            lookahead_cap = lookahead_capacity(block, end)
            for size in sizes_gb:
                r = schedule_job(block, size, end, later_passes=sub[sub["rise_utc"] >= start])
                rows.append({
                    "ground_station": gs,
                    "job_block": k,
                    "job_start_utc": start,
                    "deadline_utc": end,
                    "size_gb": size,
                    "deadline_hours": deadline_hours,
                    "success": r["success"],
                    "passes_used": r["passes_used"],
                    "capacity_gb": r["capacity_gb"],
                    "shortfall_gb": r["shortfall_gb"],
                    "completion_utc": r["completion_utc"],
                    "delay_hours": r["delay_hours"],
                    "sum_all_success": sum_all_baseline(
                        block, size, end),
                    "first_pass_success": first_pass_baseline(
                        block, size, end),
                    "lookahead_capacity_gb":
                        round(lookahead_cap, 3),
                    "lookahead_success":
                        int(lookahead_cap >= size),
                    "greedy_success":
                        greedy_job(block, size, end)["success"],
                })

    jobs = pd.DataFrame(rows)
    summary = {}
    for size in sizes_gb:
        s = jobs[jobs["size_gb"] == size]
        summary[size] = {
            "n_jobs": len(s),
            "completion_pct": 100.0 * s["success"].mean()
                              if len(s) else 0.0,
            "mean_passes_used": s["passes_used"].mean()
                                if len(s) else 0.0,
            "mean_shortfall_gb": s["shortfall_gb"].mean()
                                if len(s) else 0.0,
            "sum_all_pct": 100.0 * s["sum_all_success"].mean()
                           if len(s) else 0.0,
            "first_pass_pct": 100.0
                              * s["first_pass_success"].mean()
                              if len(s) else 0.0,
            "lookahead_pct": 100.0
                             * s["lookahead_success"].mean()
                             if len(s) else 0.0,
            "greedy_pct": 100.0
                          * s["greedy_success"].mean()
                          if len(s) else 0.0,
        }
    return jobs, summary, n_blocks


# ------------------------------------------------------------
# SELF-TEST — run this before the real file.
# Hand-built passes, so the answer is known in advance.
# ------------------------------------------------------------

def self_test():
    print("Self-test: hand-built passes, known answers")
    # Station A: three passes, 5 GB each, back to back,
    # no overlap. Job D = 12 GB, T = 6 h.
    # Greedy needs 3 passes (15 GB), succeeds.
    # First-pass-only fails (5 < 12). Sum-all also succeeds.
    base = pd.Timestamp("2026-11-18 00:00:00", tz="UTC")
    rows = []
    for i, cap in enumerate([5.0, 5.0, 5.0]):
        rows.append({
            "window_id": i, "ground_station": "Test Station",
            "rise_utc": base + pd.Timedelta(hours=i),
            "set_utc": base + pd.Timedelta(hours=i, minutes=30),
            "capacity_gb": cap})
    # Station B: one overlapping pair, 8 GB + 8 GB at the
    # same time, then nothing. Job D = 12 GB.
    # One antenna can take only one of them (8 GB), so
    # greedy FAILS with shortfall 4 GB. Sum-all would
    # wrongly say success (16 GB). This is the point.
    for i, cap in enumerate([8.0, 8.0]):
        rows.append({
            "window_id": 10 + i, "ground_station": "Overlap Station",
            "rise_utc": base,
            "set_utc": base + pd.Timedelta(minutes=30),
            "capacity_gb": cap})
    # Station C: greedy takes small early pass blocking
    # big pass; lookahead skips small and succeeds.
    rows += [
        {"window_id": 20, "ground_station": "Lookahead Station",
         "rise_utc": base,
         "set_utc": base + pd.Timedelta(minutes=30),
         "capacity_gb": 2.0},
        {"window_id": 21, "ground_station": "Lookahead Station",
         "rise_utc": base + pd.Timedelta(minutes=10),
         "set_utc": base + pd.Timedelta(minutes=40),
         "capacity_gb": 12.0},
    ]
    df = pd.DataFrame(rows)
    jobs, summary, n_blocks = run_schedule(
        df, sizes_gb=[12.0], deadline_hours=6.0)
    print(jobs[["ground_station", "size_gb", "success",
                "passes_used", "capacity_gb", "shortfall_gb",
                "sum_all_success", "first_pass_success",
                "lookahead_success", "greedy_success"]]
          .to_string(index=False))
    a = jobs[jobs["ground_station"] == "Test Station"].iloc[0]
    b = jobs[jobs["ground_station"] == "Overlap Station"].iloc[0]
    assert a["success"] == 1 and a["passes_used"] == 3, \
        f"Test Station should succeed in 3 passes, got {a}"
    assert a["first_pass_success"] == 0, \
        "first-pass-only should fail the 12 GB job"
    assert b["success"] == 0 and b["shortfall_gb"] == 4.0, \
        f"Overlap Station should fail with 4 GB shortfall, got {b}"
    assert b["sum_all_success"] == 1, \
        "sum-all should wrongly succeed on overlapping passes"
    c = jobs[jobs["ground_station"]
             == "Lookahead Station"].iloc[0]
    assert c["success"] == 1 and c["greedy_success"] == 0, \
        "lookahead main should beat greedy on Station C"
    print("  ✅ SELF-TEST PASSED — greedy, one-antenna, "
          "lookahead, and baselines behave as designed")
    return 0


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

# All runs made by a plain "python scheduler.py" with
# no file names. Each line is (label, input file,
# output file, deadline hours, job sizes). The first
# line is the primary run; the rest are the rain and
# failure-hunt runs reported by the project. A run is
# skipped, with a plain reason, if its input file
# does not exist yet (for example a rain file before
# weather.py has run). Skipped runs do not stop the
# other runs.
ALL_RUNS = [
    ("Starlink Ku, clear sky, 6 h",
     "data/link_capacity.csv", "data/schedule_results.csv",
     6.0, [1.5, 6.0, 14.0]),
    ("Starlink Ku, rain, 6 h",
     "data/link_capacity_rain_sched.csv",
     "data/schedule_results_rain.csv", 6.0, [1.5, 6.0, 14.0]),
    ("Starlink Ka, clear sky, 6 h",
     "data/link_capacity_ka.csv", "data/schedule_results_ka.csv",
     6.0, [1.5, 6.0, 14.0]),
    ("Starlink Ka, rain, 6 h",
     "data/link_capacity_ka_rain_sched.csv",
     "data/schedule_results_ka_rain.csv",
     6.0, [1.5, 6.0, 14.0]),
    ("Starlink Ka, rain, 3 h",
     "data/link_capacity_ka_rain_sched.csv",
     "data/schedule_results_ka_rain_T3.csv",
     3.0, [1.5, 6.0, 14.0]),
    ("Starlink Ku, rain, 1 h, big sizes",
     "data/link_capacity_rain_sched.csv",
     "data/schedule_results_starlink_ku_rain_T1_big.csv",
     1.0, [14.0, 20.0, 24.0, 28.0, 30.0, 50.0]),
    ("OneWeb Ku, clear sky, 6 h",
     "data/link_capacity_oneweb.csv",
     "data/schedule_results_oneweb.csv",
     6.0, [1.5, 6.0, 14.0]),
    ("OneWeb Ku, rain, 6 h",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/schedule_results_oneweb_rain.csv",
     6.0, [1.5, 6.0, 14.0]),
    ("OneWeb Ku, rain, 1 h",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/schedule_results_oneweb_rain_T1.csv",
     1.0, [1.5, 6.0, 14.0]),
    ("OneWeb Ku, rain, 1 h, big sizes",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/schedule_results_oneweb_rain_T1_big.csv",
     1.0, [14.0, 30.0, 50.0]),
    ("OneWeb Ku, rain, 3 h, big sizes",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/schedule_results_oneweb_rain_T3_big.csv",
     3.0, [14.0, 30.0, 50.0]),
    ("OneWeb Ku, rain, 1 h, middle sizes",
     "data/link_capacity_oneweb_rain_sched.csv",
     "data/schedule_results_oneweb_rain_T1_mid.csv",
     1.0, [20.0, 24.0, 28.0]),
]


def run_one(inp, out, deadline_hours, sizes):
    """One scheduler run. Returns 0, 1, or 2 if skipped."""
    import os
    if not os.path.exists(inp):
        print(f"SKIPPED: {inp} does not exist yet — "
              f"run link_budget.py / weather.py first.")
        return 2
    print("=" * 60)
    print("  SatCacheGuard — Scheduler ")
    print("=" * 60)
    print(f"  Deadline T      : {deadline_hours:g} hours "
          f"(primary; sensitivity: 3, 12, 24)")
    print(f"  Job sizes D     : {sizes} GB")
    print(f"  Rule            : lookahead best set, one antenna, "
          f"no overlapping passes")

    try:
        df = pd.read_csv(inp)
    except FileNotFoundError:
        print(f"❌ {inp} not found.")
        return 1

    try:
        jobs, summary, n_blocks = run_schedule(
            df, sizes, deadline_hours)
    except ValueError as e:
        print(f"❌ {e}")
        return 1

    print(f"\n  Jobs            : {len(jobs)} "
          f"({n_blocks} blocks x "
          f"{jobs['ground_station'].nunique()} stations x "
          f"{len(sizes)} sizes)")
    for size in sizes:
        s = summary[size]
        print(f"\n  D = {size:g} GB ({s['n_jobs']} jobs):")
        print(f"    Sync completion (lookahead) : "
              f"{s['completion_pct']:.1f}%")
        print(f"    Mean passes used         : "
              f"{s['mean_passes_used']:.1f}")
        print(f"    Mean shortfall           : "
              f"{s['mean_shortfall_gb']:.2f} GB")
        print(f"    Sum-all baseline         : "
              f"{s['sum_all_pct']:.1f}% (upper bound, ignores overlap)")
        print(f"    First-pass-only baseline : "
              f"{s['first_pass_pct']:.1f}% (first-pass only, no resume)")
        print(f"    Greedy baseline          : "
              f"{s['greedy_pct']:.1f}% (earliest first)")

    jobs.to_csv(out, index=False)
    print(f"\n  ✅ Saved to {out} ({len(jobs):,} rows)")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="inp", default=None,
                        help="one run only; no --in/--out/"
                             "--deadline-hours/--sizes runs "
                             "all Starlink/OneWeb, clear/rain runs")
    parser.add_argument("--out", default=None)
    parser.add_argument("--deadline-hours", type=float,
                        default=None)
    parser.add_argument("--sizes", type=float, nargs="+",
                        default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if args.inp is None and args.out is None \
            and args.deadline_hours is None \
            and args.sizes is None:
        runs = [(label, inp, out, t, s)
                for label, inp, out, t, s in ALL_RUNS]
    else:
        runs = [("Single run",
                 args.inp or "data/link_capacity.csv",
                 args.out or "data/schedule_results.csv",
                 args.deadline_hours if args.deadline_hours
                 is not None else DEFAULT_DEADLINE_HOURS,
                 args.sizes or DEFAULT_SIZES_GB)]

    skipped = []
    for label, inp, out, deadline, sizes in runs:
        print(f"\n--- {label} ---")
        code = run_one(inp, out, deadline, sizes)
        if code == 2:
            skipped.append(label)
            continue
        if code != 0:
            print(f"❌ Stopped at: {label}")
            return code
    if skipped:
        print(f"\nSkipped {len(skipped)} run(s) whose input "
              f"file does not exist yet:")
        for label in skipped:
            print(f"  - {label}")
    print(f"\n  Next step: weather.py will lower C for rain, "
          f"then re-run this file to see completion fall.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
