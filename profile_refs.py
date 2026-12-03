"""Step 4b: profile EvalPerf reference solutions and each ground truth once -> data/refs.json.
Also checks that every ground truth passes its tests."""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
import scoring


def one(t, ptask):
    tid = t["task_id"]
    ref_costs = []
    for sol in ptask["reference"]:
        c = scoring.measure_cost(tid, sol, rounds=3)
        ref_costs.append(c)
    gt_ok, fail = scoring.check_correct(tid, t["gt_code"])
    gt_cost = scoring.measure_cost(tid, t["gt_code"], rounds=3)
    return tid, dict(
        ref_costs=ref_costs,
        ref_scores=list(ptask["scores"]),
        gt_passed=gt_ok,
        gt_fail=fail,
        gt_cost=gt_cost,
    )


def main():
    with open(config.TASKS_PATH) as f:
        tasks = json.load(f)
    _, _, ptasks, _ = scoring.load_data()
    out = {"_mode": config.EFFICIENCY_MODE}
    bad = []
    with ThreadPoolExecutor(max_workers=config.SCORE_WORKERS) as ex:
        futs = [ex.submit(one, t, ptasks[t["task_id"]]) for t in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            tid, r = fu.result()
            if None in r["ref_costs"]:
                # a reference that errors is treated as infinitely slow so it never matches
                r["ref_costs"] = [c if c is not None else float("inf") for c in r["ref_costs"]]
                bad.append(tid)
            out[tid] = r
            print(f"[{i}/{len(tasks)}] {tid}: gt_passed={r['gt_passed']} gt_cost={r['gt_cost']}")
    # Ground-truth DPS, for reference
    for t in tasks:
        r = out[t["task_id"]]
        r["gt_dps"], r["gt_dps_norm"], _ = scoring.dps_from_cost(r["gt_cost"], r["ref_costs"], r["ref_scores"])
    with open(config.REFS_PATH, "w") as f:
        json.dump(out, f, indent=1)
    n_fail = sum(not out[t["task_id"]]["gt_passed"] for t in tasks)
    gt_dps = [out[t["task_id"]]["gt_dps"] for t in tasks]
    print(f"\nGround truths passing all tests: {len(tasks) - n_fail}/{len(tasks)}")
    print(f"Mean ground-truth DPS: {sum(gt_dps) / len(gt_dps):.1f}")
    if bad:
        print(f"Tasks with a reference that errored while profiling (ignored): {bad}")
    if n_fail:
        print("Ground truths that FAIL (these tasks will be dropped by the loop):",
              [t["task_id"] for t in tasks if not out[t["task_id"]]["gt_passed"]])
    print(f"Wrote {config.REFS_PATH}")


if __name__ == "__main__":
    main()
