"""Step 8: tables and figures.

  python report.py --solver 9b     # one model: seed vs own GEPA prompt (Exp. 1) vs transferred prompt (Exp. 2) vs unchanged
  python report.py --all           # one table across all solvers that have results
  python report.py --solver 9b --suffix _k100   # runs named seed_test_9b_k100, gepa_test_9b_k100, ...

Arms picked up when their run file exists (<s> = solver key, <x> = --suffix):
  seed_test_<s><x>, gepa_test_<s><x>, hand_test_<s><x>, gepa_user_test_<s><x> (or <s>_user<x>),
  transfer_test_<s><x>, and unchanged_test (any number of rounds; stretched to K, since it never changes).
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, wilcoxon

import config

ARM_LABELS = {"seed": "Seed prompt", "gepa": "Own GEPA prompt (Exp. 1)", "hand": "Handcrafted user prompt",
              "gepa_user": "GEPA on the user prompt only", "transfer": "GEPA prompt from the source model",
              "unchanged": "Unchanged (ground truth)"}
COLORS = {"seed": "#d1495b", "gepa": "#2e86ab", "hand": "#00b894", "gepa_user": "#6a4ce2", "transfer": "#edae49",
          "unchanged": "#8a8a8a"}


def transfer_label():
    path = os.path.join(config.RUNS_DIR, "transfer_source.json")
    if os.path.exists(path):
        with open(path) as f:
            src = json.load(f)["source"]
        ARM_LABELS["transfer"] = f"GEPA prompt tuned on {src} (Exp. 2)"


def run_path(name):
    return os.path.join(config.RUNS_DIR, f"{name}.jsonl")


def load(name):
    with open(run_path(name)) as f:
        return [json.loads(l) for l in f]


def arms_for(solver, suffix=""):
    x = suffix
    user = f"gepa_user_test_{solver}{x}"
    if not os.path.exists(run_path(user)):
        user = f"{solver}_user{x}"  # name used for the first 9B run
    arms = {"seed": f"seed_test_{solver}{x}", "gepa": f"gepa_test_{solver}{x}", "hand": f"hand_test_{solver}{x}",
            "gepa_user": user, "transfer": f"transfer_test_{solver}{x}", "unchanged": "unchanged_test"}
    return {k: v for k, v in arms.items() if os.path.exists(run_path(v))}


def fit_rounds(runs, K):
    """Stretch or cut the unchanged reference to K rounds; every round of it is the same."""
    out = []
    for r in runs:
        rr = r["rounds"][:K]
        rr = rr + [rr[-1]] * (K - len(rr))
        out.append(dict(r, rounds=rr, score=sum(x["score"] for x in rr) / K))
    return out


def round_ticks(K, labels=10):
    if K <= 20:
        return list(range(1, K + 1))
    step = max(1, K // labels)
    return [1] + list(range(step, K + 1, step)) + ([K] if K % step else [])


def per_round(res, K):
    n = len(res)
    correct = [100 * sum(r["rounds"][k]["passed"] for r in res) / n for k in range(K)]
    dps = [sum(r["rounds"][k]["dps"] for r in res) / n for k in range(K)]
    return correct, dps


def by_task(res, fn):
    d = defaultdict(list)
    for r in res:
        d[r["task_id"]].append(fn(r))
    return {k: sum(v) / len(v) for k, v in d.items()}


def summary_row(res):
    last = [r["rounds"][-1] for r in res]
    allr = [x for r in res for x in r["rounds"]]
    faster = [x for x in last if x["passed"] and x.get("cost_ratio") and x["cost_ratio"] < 0.95]
    return dict(
        runs=len(res),
        correct_final=100 * sum(x["passed"] for x in last) / len(last),
        survived_all=100 * sum(all(x["passed"] for x in r["rounds"]) for r in res) / len(res),
        dps_final=sum(x["dps"] for x in last) / len(last),
        faster_final=100 * len(faster) / len(last),
        changed=100 * sum(x["changed"] for x in allr) / len(allr),
        score=sum(r["score"] for r in res) / len(res),
    )


HEAD = ("| Correct at round K (%) | Correct in every round (%) | Mean DPS at round K | "
        "Faster than ground truth at round K (%) | Rounds with an edit (%) | Mean score |")


def fmt(r):
    return (f"{r['correct_final']:.1f} | {r['survived_all']:.1f} | {r['dps_final']:.1f} | "
            f"{r['faster_final']:.1f} | {r['changed']:.1f} | {r['score']:.3f} |")


def paired(base, other, label, base_label="seed"):
    s = by_task(base, lambda r: r["score"])
    g = by_task(other, lambda r: r["score"])
    common = sorted(set(s) & set(g))
    diffs = [g[t] - s[t] for t in common]
    out = [f"\n## {label} vs {base_label} (paired over tasks, averaged over seeds)\n",
           f"- Tasks: {len(common)}. Mean score difference ({label} minus {base_label}): {sum(diffs) / len(diffs):+.3f}."]
    if any(diffs):
        w = wilcoxon([g[t] for t in common], [s[t] for t in common])
        out.append(f"- Wilcoxon signed-rank on per-task score: statistic {w.statistic:.1f}, p = {w.pvalue:.4f}.")
    sc = by_task(base, lambda r: float(r["rounds"][-1]["passed"]))
    gc = by_task(other, lambda r: float(r["rounds"][-1]["passed"]))
    b = sum(1 for t in common if gc[t] > sc[t])
    c = sum(1 for t in common if gc[t] < sc[t])
    if b + c:
        out.append(f"- Correct at round K: {label} better on {b} tasks, {base_label} better on {c}; "
                   f"sign test p = {binomtest(b, b + c, 0.5).pvalue:.4f}.")
    return out


def one_solver(solver, out_root, suffix=""):
    arms = arms_for(solver, suffix)
    assert "seed" in arms, f"missing {run_path(f'seed_test_{solver}{suffix}')}"
    data = {k: load(v) for k, v in arms.items()}
    K = len(data["seed"][0]["rounds"])
    if "unchanged" in data:
        data["unchanged"] = fit_rounds(data["unchanged"], K)
    for k, res in data.items():
        assert all(len(r["rounds"]) == K for r in res), \
            f"{arms[k]} does not have {K} rounds like {arms['seed']}; rerun it with --rounds {K} or use --suffix"
    print("Arms: " + ", ".join(f"{ARM_LABELS[k]} = {v}" for k, v in arms.items()) + "\n")
    out = os.path.join(out_root, solver + suffix)
    os.makedirs(out, exist_ok=True)
    md = [f"# Solver {config.MODELS[solver]['hf']}: test split, K = {K} rounds\n",
          "| Arm | Runs " + HEAD, "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, res in data.items():
        r = summary_row(res)
        md.append(f"| {ARM_LABELS[k]} | {r['runs']} | " + fmt(r))
    for k in ("gepa", "hand", "gepa_user", "transfer"):
        if k in data:
            md += paired(data["seed"], data[k], ARM_LABELS[k])
    # GEPA arms against the handcrafted prompt
    for k in ("gepa", "gepa_user"):
        if k in data and "hand" in data:
            md += paired(data["hand"], data[k], ARM_LABELS[k], ARM_LABELS["hand"])
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))

    xs = list(range(1, K + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4) if K <= 20 else (14, 4.5))
    for k, res in data.items():
        cor, dps = per_round(res, K)
        kw = dict(label=ARM_LABELS[k], color=COLORS[k], marker="o" if K <= 20 else None, linewidth=2 if K <= 20 else 1.5)
        if k == "unchanged":
            kw.update(linestyle="--", marker=None)
        axes[0].plot(xs, cor, **kw)
        axes[1].plot(xs, dps, **kw)
    axes[0].set(title=f"Tasks still correct ({solver})", xlabel="Round", ylabel="% of tasks passing all tests", ylim=(0, 102))
    axes[1].set(title="Efficiency (incorrect code counts as 0)", xlabel="Round", ylabel="Mean DPS (0-100)", ylim=(0, 102))
    for ax in axes:
        ax.set_xticks(round_ticks(K, 5))
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rounds.png"), dpi=150)
    print(f"\nSaved {out}/summary.md and {out}/rounds.png")


def all_solvers(out_root, suffix=""):
    md = ["# All solvers: test split\n", "| Solver | Arm | K " + HEAD,
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for solver in config.MODELS:
        for k, name in arms_for(solver, suffix).items():
            if k == "unchanged":
                continue
            res = load(name)
            md.append(f"| {config.MODELS[solver]['hf']} | {ARM_LABELS[k]} | {len(res[0]['rounds'])} | "
                      + fmt(summary_row(res)))
    if os.path.exists(run_path("unchanged_test")):
        md.append("| (no model) | " + ARM_LABELS["unchanged"] + " | any | " + fmt(summary_row(load("unchanged_test"))))
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "all_solvers.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nSaved {out_root}/all_solvers.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", default=None, help="one of: " + ", ".join(config.MODELS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--suffix", default="", help="run-name suffix, e.g. _k100 for seed_test_9b_k100")
    ap.add_argument("--out", default=os.path.join(config.ROOT, "results"))
    a = ap.parse_args()
    transfer_label()
    if a.all:
        all_solvers(a.out, a.suffix)
    else:
        one_solver(a.solver or config.SOLVER, a.out, a.suffix)


if __name__ == "__main__":
    main()
