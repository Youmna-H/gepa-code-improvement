"""Experiment 2, step 1: pick the source prompt for the cross-model test.

The source is the model whose own GEPA prompt gave the biggest improvement over the seed prompt
in Experiment 1. Its prompt is copied to prompts/transfer.txt and then run on the other models.

  python pick_source.py            # improvement measured on the test split (Experiment 1 results)
  python pick_source.py --by dev   # improvement measured on dev during GEPA (check that both agree)
"""
import argparse
import json
import os
import shutil

import config


def mean_score(name):
    with open(os.path.join(config.RUNS_DIR, f"{name}.jsonl")) as f:
        res = [json.loads(l) for l in f]
    return sum(r["score"] for r in res) / len(res)


def improvement(model, by):
    if by == "test":
        seed, gepa = (os.path.join(config.RUNS_DIR, f"{a}_test_{model}.jsonl") for a in ("seed", "gepa"))
        if not (os.path.exists(seed) and os.path.exists(gepa)):
            return None
        s, g = mean_score(f"seed_test_{model}"), mean_score(f"gepa_test_{model}")
    else:
        path = os.path.join(config.RUNS_DIR, f"gepa_{model}", "candidates.json")
        if not os.path.exists(path):
            return None
        with open(path) as f:
            cands = json.load(f)
        s, g = cands[0]["dev_score"], max(c["dev_score"] for c in cands)
    return dict(seed=s, gepa=g, gain=g - s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by", choices=["test", "dev"], default="test")
    a = ap.parse_args()
    gains = {m: improvement(m, a.by) for m in config.MODELS}
    gains = {m: v for m, v in gains.items() if v}
    assert gains, "no Experiment 1 results found; run Steps 6 and 7 for each model first"
    missing = [m for m in config.MODELS if m not in gains]
    print(f"Improvement of each model's own GEPA prompt over the seed prompt ({a.by} split, mean score):")
    for m, v in sorted(gains.items(), key=lambda kv: -kv[1]["gain"]):
        print(f"  {m:8s} seed {v['seed']:.3f} -> GEPA {v['gepa']:.3f}   gain {v['gain']:+.3f}")
    if missing:
        print(f"WARNING: no results yet for {missing}; the pick may change once they are done.")
    src = max(gains, key=lambda m: gains[m]["gain"])
    if a.by == "test":
        shutil.copy(os.path.join(config.PROMPTS_DIR, f"gepa_{src}.txt"), os.path.join(config.PROMPTS_DIR, "transfer.txt"))
        with open(os.path.join(config.RUNS_DIR, "transfer_source.json"), "w") as f:
            json.dump({"source": src, "by": a.by, "gains": gains}, f, indent=1)
        print(f"\nSource: {src} ({config.MODELS[src]['hf']}). Its prompt is copied to prompts/transfer.txt.")
        print("Run it on: " + ", ".join(m for m in config.MODELS if m != src))
    else:
        print(f"\nOn dev the source would be: {src} (nothing written; the test-split pick is the one used).")


if __name__ == "__main__":
    main()
