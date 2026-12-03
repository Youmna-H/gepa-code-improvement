"""Step 3: build data/tasks.json (118 EvalPerf tasks with ground truth) and data/split.json (30/20/rest)."""
import json
import random
from collections import defaultdict

from evalplus.data import get_evalperf_data
from evalplus.evalperf import get_evalplus_data

import config


def main():
    print("Loading EvalPlus (HumanEval+ / MBPP+) and computing expected outputs (first time: a few minutes)...")
    problems, _ = get_evalplus_data()
    print("Loading EvalPerf tasks...")
    ptasks = get_evalperf_data()

    tasks, missing = [], []
    for tid in sorted(ptasks):
        p = problems.get(tid)
        if p is None:
            missing.append(tid)
            continue
        tasks.append(
            dict(
                task_id=tid,
                source=tid.split("/")[0],
                entry_point=p["entry_point"],
                description=p["prompt"].strip(),
                gt_code=p["prompt"] + p["canonical_solution"],
            )
        )
    if missing:
        print(f"WARNING: {len(missing)} EvalPerf tasks not found in EvalPlus and skipped: {missing}")

    # Stratified split by source (HumanEval / Mbpp), largest-remainder allocation, fixed seed.
    rng = random.Random(config.SPLIT_SEED)
    groups = defaultdict(list)
    for t in tasks:
        groups[t["source"]].append(t["task_id"])
    n = len(tasks)
    want = {"train": config.N_TRAIN, "dev": config.N_DEV, "test": n - config.N_TRAIN - config.N_DEV}
    split = {"train": [], "dev": [], "test": []}
    for src in sorted(groups):
        ids = sorted(groups[src])
        rng.shuffle(ids)
        groups[src] = ids
    for name in ("train", "dev"):
        left_n = sum(len(g) for g in groups.values())  # tasks not yet assigned
        raw = {s: want[name] * len(groups[s]) / left_n for s in groups}
        alloc = {s: int(raw[s]) for s in groups}
        left = want[name] - sum(alloc.values())
        for s in sorted(groups, key=lambda s: raw[s] - alloc[s], reverse=True)[:left]:
            alloc[s] += 1
        for s in groups:
            split[name] += groups[s][: alloc[s]]
            groups[s] = groups[s][alloc[s]:]
    for s in groups:
        split["test"] += groups[s]
    for k in split:
        split[k] = sorted(split[k])

    with open(config.TASKS_PATH, "w") as f:
        json.dump(tasks, f, indent=1)
    with open(config.SPLIT_PATH, "w") as f:
        json.dump(split, f, indent=1)

    print(f"Tasks: {len(tasks)}  (" + ", ".join(f"{s}: {sum(t['source'] == s for t in tasks)}" for s in sorted({t['source'] for t in tasks})) + ")")
    for k, v in split.items():
        srcs = defaultdict(int)
        for tid in v:
            srcs[tid.split("/")[0]] += 1
        print(f"  {k:5s}: {len(v):3d}  {dict(srcs)}")
    print(f"Wrote {config.TASKS_PATH} and {config.SPLIT_PATH}")


if __name__ == "__main__":
    main()
