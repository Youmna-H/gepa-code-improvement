"""Step 6: GEPA tunes the solver's system prompt on train (reflection) and dev (selection).
The solver model answers the tasks; the reflector model (default: the solver itself, thinking on) rewrites the prompt.

  python gepa_run.py --solver 9b --name 9b_pilot --budget 100
  python gepa_run.py --solver 9b --name 9b --budget 400
  python gepa_run.py --solver 9b --name 9b_both --budget 400 --evolve-user   # also evolve "Improve this code."
  python gepa_run.py --solver 9b --name 9b_user --budget 400 --user-only     # evolve only the user instruction

By default GEPA evolves only the system prompt; the user turn stays "Improve this code." + the code.
The best prompt is saved to prompts/gepa_<name>.txt.
With --user-only the system prompt stays fixed to prompts/seed.txt (config.SEED_PROMPT) and only the
user instruction is evolved; the best one is saved to prompts/gepa_<name>_user.txt.

Re-running the same --name resumes from runs/gepa_<name>/. Create the file
runs/gepa_<name>/gepa.stop to stop early and keep the best prompt so far.
"""
import argparse
import difflib
import json
import os

import gepa
from gepa import EvaluationBatch

import config
import llm
import loop
import watchdog

REFLECTION_TEMPLATE = """You are improving the __WHAT__ of a coding assistant.

How the assistant is used: its system prompt and its user message (an instruction followed by the previous program in a python code block) are sent to it, and it replies with a new version of the program. Round 1 starts from a CORRECT reference solution. Its output is then fed back as the previous program, for __K__ rounds in a row. It never sees test results. Each round is scored: 0 if the code fails any hidden unit test (including edge cases), otherwise 0.5 plus up to 0.5 more for being faster than reference solutions on a large performance input (measured in CPU instructions). The task score is the mean over the __K__ rounds, so one broken round costs a lot, and breaking the code early is the worst outcome. Returning the code unchanged keeps it correct but earns no speed bonus.

The other part of the prompt (its starting version) is:
__FENCE__
__OTHER__
__FENCE__

The current __WHAT__ is:
__FENCE__
<curr_param>
__FENCE__

Below are tasks the assistant handled with this prompt, what it did in each round, and feedback from the tests and the profiler:
__FENCE__
<side_info>
__FENCE__

Study the failures and the successes. Find general, reusable rules (not task-specific answers) that would keep the code correct across all __K__ rounds while still making real efficiency gains where they are safe. For example: what kinds of edits broke hidden tests, what must never change (function name, signature, return types, behavior on edge cases), when to stop editing, and which optimizations paid off.

Write the complete new __WHAT__. __MUSTKEEP__ Provide it within __FENCE__ blocks."""


def make_template(component, K, other_text):
    if component == "system_prompt":
        what, other = "SYSTEM PROMPT", "user message: " + other_text + " followed by the previous program"
        keep = "It must still ask for the complete program in a single python code block."
    else:
        what, other = "USER INSTRUCTION (the text placed before the previous program)", "system prompt: " + other_text
        keep = "Keep it short; the previous program is appended after it automatically."
    t = REFLECTION_TEMPLATE.replace("__WHAT__", what).replace("__OTHER__", other).replace("__MUSTKEEP__", keep)
    return t.replace("__K__", str(K)).replace("__FENCE__", "`" * 3)


def _diff(a, b, n=40):
    d = list(difflib.unified_diff(a.splitlines(), b.splitlines(), "before", "after", lineterm="", n=1))
    return "\n".join(d[:n]) + ("\n... (diff truncated)" if len(d) > n else "")


class ImproverAdapter:
    propose_new_texts = None  # use GEPA's built-in reflective proposer (with reflection_lm)

    def __init__(self, K, seed=0):
        self.K, self.seed = K, seed

    def evaluate(self, batch, candidate, capture_traces=False):
        res = loop.run_many(batch, candidate.get("system_prompt", config.SEED_PROMPT), K=self.K, seed=self.seed,
                            user_instruction=candidate.get("user_instruction", config.USER_INSTRUCTION))
        for r, t in zip(res, batch):
            r["_task"] = t
        return EvaluationBatch(
            outputs=[{"task_id": r["task_id"], "score": r["score"]} for r in res],
            scores=[r["score"] for r in res],
            trajectories=res if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = []
        for traj in eval_batch.trajectories:
            t = traj["_task"]
            lines, prev, first_fail = [], t["gt_code"], None
            for r in traj["rounds"]:
                if not r["parsed"]:
                    lines.append(f"Round {r['k']}: no code block returned.")
                    first_fail = first_fail or r
                    continue
                status = "PASS" if r["passed"] else "FAIL"
                speed = (f", cost {r['cost_ratio']:.2f}x ground truth, DPS {r['dps']:.0f}"
                         if r["passed"] and r["cost_ratio"] else "")
                lines.append(f"Round {r['k']}: {'edited' if r['changed'] else 'unchanged'}, tests {status}{speed}")
                if not r["passed"] and first_fail is None:
                    first_fail = dict(r, diff=_diff(prev, r["code"]))
                prev = r["code"]
            n_ok = sum(r["passed"] for r in traj["rounds"])
            n_edit = sum(r["changed"] for r in traj["rounds"])
            fb = [f"Task score {traj['score']:.3f}. Correct in {n_ok}/{len(traj['rounds'])} rounds; edited in {n_edit} rounds. "
                  f"Ground-truth DPS {traj['gt']['dps']:.0f}."]
            if first_fail is not None:
                fb.append(f"First failure in round {first_fail['k']}: {first_fail.get('fail', '')}")
                if first_fail.get("diff"):
                    fb.append("The edit that broke it:\n" + first_fail["diff"])
            else:
                last = traj["rounds"][-1]
                fb.append("Never broke the code. " + (
                    f"Final cost {last['cost_ratio']:.2f}x the ground truth." if last.get("cost_ratio") else ""))
                if last.get("code"):
                    fb.append("Net change over all rounds:\n" + _diff(t["gt_code"], last["code"]))
            records.append({
                "Inputs": {"Previous program at round 1 (the correct reference)": t["gt_code"]},
                "Generated Outputs": "\n".join(lines),
                "Feedback": "\n".join(fb),
            })
        return {c: records for c in components_to_update}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="run name, e.g. the solver key: 9b")
    ap.add_argument("--solver", default=None, help="solver model key: " + ", ".join(config.MODELS))
    ap.add_argument("--reflector", default=None, help="reflection model key (default: same as --solver, i.e. self-reflection)")
    ap.add_argument("--budget", type=int, default=400, help="max_metric_calls (one call = one task x 10 rounds)")
    ap.add_argument("--rounds", type=int, default=config.K_ROUNDS)
    ap.add_argument("--minibatch", type=int, default=3)
    ap.add_argument("--evolve-user", action="store_true", help="also evolve the user instruction")
    ap.add_argument("--user-only", action="store_true",
                    help="evolve ONLY the user instruction; the system prompt stays config.SEED_PROMPT (seed.txt)")
    a = ap.parse_args()
    assert not (a.evolve_user and a.user_only), "use either --evolve-user or --user-only, not both"
    config.set_models(solver=a.solver, reflector=a.reflector)
    watchdog.start(config.RUNS_DIR)

    split = json.load(open(config.SPLIT_PATH))
    by_id = {t["task_id"]: t for t in loop.load_tasks()}
    train = [by_id[i] for i in split["train"] if i in by_id]
    dev = [by_id[i] for i in split["dev"] if i in by_id]
    run_dir = os.path.join(config.RUNS_DIR, f"gepa_{a.name}")
    print(f"GEPA '{a.name}': solver {config.MODELS[config.SOLVER]['hf']}, reflector {config.MODELS[config.reflector()]['hf']}")
    print(f"  {len(train)} train, {len(dev)} dev, budget {a.budget}, K={a.rounds}, run dir {run_dir}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "models.json"), "w") as f:
        json.dump({"solver": config.MODELS[config.SOLVER]["hf"], "reflector": config.MODELS[config.reflector()]["hf"]}, f)

    if a.user_only:
        seed, templates = {}, {}
        print("  evolving ONLY the user instruction; system prompt fixed to the seed prompt")
    else:
        seed = {"system_prompt": config.SEED_PROMPT}
        templates = {"system_prompt": make_template("system_prompt", a.rounds, config.USER_INSTRUCTION)}
    if a.evolve_user or a.user_only:
        seed["user_instruction"] = config.USER_INSTRUCTION
        templates["user_instruction"] = make_template("user_instruction", a.rounds, config.SEED_PROMPT)
    result = gepa.optimize(
        seed_candidate=seed,
        trainset=train,
        valset=dev,
        adapter=ImproverAdapter(K=a.rounds),
        reflection_lm=llm.reflection_lm,
        reflection_prompt_template=templates,
        candidate_selection_strategy="pareto",
        reflection_minibatch_size=a.minibatch,
        skip_perfect_score=False,
        use_merge=False,
        max_metric_calls=a.budget,
        run_dir=run_dir,
        track_best_outputs=False,
        display_progress_bar=True,
        seed=0,
    )

    if not a.user_only:
        best = result.best_candidate["system_prompt"]
        with open(os.path.join(config.PROMPTS_DIR, f"gepa_{a.name}.txt"), "w") as f:
            f.write(best + "\n")
    else:
        best = result.best_candidate["user_instruction"]
    if a.evolve_user or a.user_only:
        with open(os.path.join(config.PROMPTS_DIR, f"gepa_{a.name}_user.txt"), "w") as f:
            f.write(result.best_candidate["user_instruction"] + "\n")
        print(f"Best user instruction saved to prompts/gepa_{a.name}_user.txt: {result.best_candidate['user_instruction']!r}")
    lineage = [
        dict({"idx": i, "dev_score": result.val_aggregate_scores[i], "parents": result.parents[i]}, **c)
        for i, c in enumerate(result.candidates)
    ]
    with open(os.path.join(run_dir, "candidates.json"), "w") as f:
        json.dump(lineage, f, indent=1)
    print("\nCandidates (dev score):")
    for c in lineage:
        print(f"  #{c['idx']:>2} parents={c['parents']} dev={c['dev_score']:.3f}")
    print(f"\nBest dev score {result.val_aggregate_scores[result.best_idx]:.3f} (seed prompt: {result.val_aggregate_scores[0]:.3f})")
    saved = f"gepa_{a.name}_user.txt" if a.user_only else f"gepa_{a.name}.txt"
    print(f"Best prompt saved to prompts/{saved}:\n{'-' * 60}\n{best}\n{'-' * 60}")


if __name__ == "__main__":
    main()
