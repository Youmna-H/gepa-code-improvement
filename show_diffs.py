"""See what changed in each round: per-round status and the diff against the previous round.

  python show_diffs.py smoke            # any run name in runs/, e.g. seed_dev_9b, gepa_test_9b
"""
import difflib, json, sys
name = sys.argv[1] if len(sys.argv) > 1 else "smoke"
gt = {t["task_id"]: t["gt_code"] for t in json.load(open("data/tasks.json"))}
for line in open(f"runs/{name}.jsonl"):
    r = json.loads(line)
    prev = gt[r["task_id"]]
    print("=" * 70, "\n", r["task_id"], "seed", r["seed"], "task score", round(r["score"], 3))
    for x in r["rounds"]:
        print(f"--- round {x['k']}: changed={x['changed']} passed={x['passed']} dps={x['dps']:.1f} cost_ratio={x['cost_ratio']}")
        if x["code"] and x["changed"]:
            print("\n".join(difflib.unified_diff(prev.splitlines(), x["code"].splitlines(), "before", "after", lineterm="", n=1)))
        if x["code"]:
            prev = x["code"]
