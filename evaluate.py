"""Run the K-round loop for one prompt, one solver model and one split; save results.

Examples:
  python evaluate.py --name seed_dev_9b   --solver 9b --split dev --seeds 0
  python evaluate.py --name gepa_test_9b  --solver 9b --prompt-file prompts/gepa_9b.txt --split test --seeds 0 1 2
  python evaluate.py --name transfer_test_4b --solver 4b --prompt-file prompts/transfer.txt --split test --seeds 0 1 2
  python evaluate.py --name unchanged_test --unchanged --split test --seeds 0
  (add --user-file prompts/gepa_<name>_user.txt if GEPA also evolved the user instruction)
"""
import argparse
import json
import os
import time

import config
import loop
import watchdog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="output name, saved as runs/<name>.jsonl")
    ap.add_argument("--solver", default=None, help="solver model key: " + ", ".join(config.MODELS))
    ap.add_argument("--prompt-file", default=os.path.join(config.PROMPTS_DIR, "seed.txt"), help="system prompt")
    ap.add_argument("--user-file", default=None, help="user instruction (default: config.USER_INSTRUCTION)")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--rounds", type=int, default=config.K_ROUNDS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (for smoke tests)")
    ap.add_argument("--unchanged", action="store_true", help="no model: ground truth kept every round")
    a = ap.parse_args()
    config.set_models(solver=a.solver)
    watchdog.start(config.RUNS_DIR)

    prompt = "" if a.unchanged else open(a.prompt_file).read().strip()
    user_instr = open(a.user_file).read().strip() if a.user_file else config.USER_INSTRUCTION
    tasks = loop.load_tasks(a.split)[: a.limit]
    out_path = os.path.join(config.RUNS_DIR, f"{a.name}.jsonl")
    who = "no model" if a.unchanged else f"solver {config.MODELS[config.SOLVER]['hf']}"
    print(f"{a.name}: {len(tasks)} {a.split} tasks x {len(a.seeds)} seed(s) x {a.rounds} rounds, {who}")
    t0 = time.time()
    all_res = []
    with open(out_path, "w") as f:
        for s in a.seeds:
            res = loop.run_many(tasks, prompt, K=a.rounds, seed=s, unchanged=a.unchanged, user_instruction=user_instr)
            for r in res:
                r["arm"] = a.name
                r["solver"] = None if a.unchanged else config.SOLVER
                f.write(json.dumps(r) + "\n")
            all_res += res
            print(f"  seed {s}: mean score {sum(r['score'] for r in res) / len(res):.3f}  ({time.time() - t0:.0f}s so far)")
    print(f"\n{'round':>5} {'%correct':>9} {'meanDPS':>8} {'%changed':>9}")
    for row in loop.summarize(all_res, a.rounds):
        print(f"{row['round']:>5} {row['pct_correct']:>9.1f} {row['mean_dps']:>8.1f} {row['pct_changed']:>9.1f}")
    print(f"\nMean GEPA-style score: {sum(r['score'] for r in all_res) / len(all_res):.3f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
