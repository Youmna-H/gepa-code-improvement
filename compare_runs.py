"""Seed prompt vs GEPA prompt over the K rounds (10, 100, ...): what happens to correctness and DPS.

  python compare_runs.py --solver 9b
  python compare_runs.py --solver 4b --runs seed_test_4b gepa_test_4b hand_test_4b gepa_user_test_4b \\
      --labels Seed GEPA Handcrafted GEPA-user          # all four arms, any number of rounds
  python compare_runs.py --solver 9b --seed 1          # task grid for another sampling seed
  python compare_runs.py --runs seed_test_9b gepa_test_9b --labels Seed GEPA --out results/9b

Writes two figures to results/<solver>/:
  compare_rounds.png  top: % correct, mean DPS (broken code = 0) and % of runs edited, per round, one line per arm
                      bottom: for each arm, what every run looks like at each round:
                      broken / correct but slower than the ground truth / about as fast / faster
  compare_tasks.png   one row per test task (one sampling seed), one column per round, same 4 states,
                      seed prompt on the left and GEPA prompt on the right, so you can follow single tasks
  compare_code.png    how far the code has moved from the ground truth: per round, the share of runs whose code
                      is still the ground truth (identical, or the same program up to comments, docstrings and
                      formatting), lightly edited or rewritten; and the % of lines changed vs the ground truth
                      and vs the previous round
Also prints the numbers behind the bottom panels.
"""
import argparse
import ast
import difflib
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import config

ARM_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # fixed order: first run, second run, ...
REF_COLOR = "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# states, worst to best (status colours, always shown with a legend)
STATES = ["Broken (a test fails)", "Correct, slower than ground truth",
          "Correct, about as fast (within 5%)", "Correct, faster than ground truth"]
STATE_COLORS = ["#dc3c3d", "#fbb315", "#c9c9c9", "#0aac23"]


def load(name):
    with open(os.path.join(config.RUNS_DIR, f"{name}.jsonl")) as f:
        return [json.loads(line) for line in f]


def state(r):
    if not r["passed"]:
        return 0
    ratio = r.get("cost_ratio")
    if ratio is None or 0.95 <= ratio <= 1.05:
        return 2
    return 3 if ratio < 0.95 else 1


# ---------- code change vs the ground truth ----------
CODE_STATES = ["Ground truth (identical lines)", "Same program (only comments, docstrings, formatting)",
               "Light edit (up to 25% of lines differ)", "Rewrite (more than 25% of lines differ)"]
CODE_COLORS = ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"]  # one hue, light (kept) to dark (rewritten)


def _lines(code):
    return [line.rstrip() for line in code.strip().splitlines() if line.strip()]


def _program(code):
    """AST without docstrings, so two codes that differ only in comments/docstrings/formatting compare equal."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
                and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def lines_changed(a, b):
    """% of lines that differ between two programs (0 = same lines, 100 = nothing in common)."""
    la, lb = _lines(a), _lines(b)
    if not la and not lb:
        return 0.0
    return 100.0 * (1 - difflib.SequenceMatcher(None, la, lb, autojunk=False).ratio())


def code_trace(run, gt):
    """Per round: (code state 0-3, % lines changed vs ground truth, % lines changed vs previous round)."""
    gt_prog = _program(gt)
    prev, out = gt, []
    for r in run["rounds"]:
        code = r.get("code") or prev  # no code block: the previous code carries on
        vs_gt, vs_prev = lines_changed(gt, code), lines_changed(prev, code)
        if _lines(code) == _lines(gt):
            st = 0
        elif gt_prog is not None and _program(code) == gt_prog:
            st = 1
        else:
            st = 2 if vs_gt <= 25 else 3
        out.append((st, vs_gt, vs_prev))
        prev = code
    return out


def round_ticks(K, labels=10):
    """Rounds to label on the x axis and in the printed tables: all of them up to 20, else 1, 10, 20, ..., K."""
    if K <= 20:
        return list(range(1, K + 1))
    step = max(1, K // labels)
    return [1] + list(range(step, K + 1, step)) + ([K] if K % step else [])


def line_kw(K):
    """Markers only when the rounds are few enough to see them."""
    return dict(marker="o", markersize=4) if K <= 20 else dict(marker=None)


def bar_kw(K):
    """Stacked bars: white gaps between bars for few rounds; touching bars for many (gaps would hide them)."""
    return dict(width=0.8, edgecolor="white", linewidth=1.5) if K <= 20 else dict(width=1.0, linewidth=0)


def fit_rounds(runs, K):
    """Make every run exactly K rounds long. Used for the unchanged reference only: it keeps the ground truth,
    so every round is the same and a 10-round unchanged run can stand in for a 100-round one."""
    out = []
    for r in runs:
        rr = r["rounds"][:K]
        rr = rr + [rr[-1]] * (K - len(rr))
        out.append(dict(r, rounds=rr))
    return out


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_xlabel("Round", color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--solver", default="9b")
    ap.add_argument("--runs", nargs="+", default=None, help="run names (default: seed_test_<s> gepa_test_<s>)")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed shown in the task grid")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref", default="unchanged_test", help="unchanged reference run (any number of rounds)")
    a = ap.parse_args()
    runs = a.runs or [f"seed_test_{a.solver}", f"gepa_test_{a.solver}"]
    labels = a.labels or (["Seed prompt", "GEPA prompt"] if a.runs is None else runs)
    out = a.out or os.path.join(config.ROOT, "results", a.solver)
    os.makedirs(out, exist_ok=True)
    data = [load(r) for r in runs]
    K = len(data[0][0]["rounds"])
    for name, rs in zip(runs, data):
        assert all(len(r["rounds"]) == K for r in rs), \
            f"{name} has a different number of rounds than {runs[0]} ({K}); compare runs with the same --rounds"
    ref = fit_rounds(load(a.ref), K) if os.path.exists(os.path.join(config.RUNS_DIR, f"{a.ref}.jsonl")) else None
    xs = list(range(1, K + 1))
    ticks = round_ticks(K)          # rounds printed in the tables
    axticks = round_ticks(K, 5)     # rounds labelled on the x axes

    # ---------- figure 1: curves + state composition ----------
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, len(data) if len(data) > 3 else 3, height_ratios=[1, 1.1], hspace=0.45, wspace=0.28)
    curves = [
        ("Still correct", "% of runs", lambda rs, k: 100 * sum(r["rounds"][k]["passed"] for r in rs) / len(rs)),
        ("Efficiency (broken code counts as 0)", "mean DPS", lambda rs, k: sum(r["rounds"][k]["dps"] for r in rs) / len(rs)),
        ("Model edited the code", "% of runs", lambda rs, k: 100 * sum(r["rounds"][k]["changed"] for r in rs) / len(rs)),
    ]
    for j, (title, yl, fn) in enumerate(curves):
        ax = fig.add_subplot(gs[0, j])
        style(ax, title, yl)
        for i, (rs, lab) in enumerate(zip(data, labels)):
            ys = [fn(rs, k) for k in range(K)]
            ax.plot(xs, ys, color=ARM_COLORS[i], linewidth=2 if K <= 20 else 1.6, label=lab, **line_kw(K))
            ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        if ref and j < 2:
            ys = [fn(ref, k) for k in range(K)]
            ax.plot(xs, ys, color=REF_COLOR, linewidth=1.5, linestyle="--", label="Unchanged ground truth")
        ax.set_xticks(axticks)
        ax.set_xlim(0.7, K + 0.9 if K <= 20 else K * 1.06)
        if j != 1:
            ax.set_ylim(0, 105)
        if j == 0:
            ax.legend(frameon=False, fontsize=9, loc="lower left")

    shown = "" if K <= 20 else f", rounds {', '.join(map(str, ticks))} shown"
    print(f"\nState of every run at each round ({len(data[0])} runs per arm{shown}):")
    for i, (rs, lab) in enumerate(zip(data, labels)):
        ax = fig.add_subplot(gs[1, i])
        style(ax, f"{lab}: state of each run", "% of runs")
        counts = [[0] * K for _ in STATES]
        for r in rs:
            for k in range(K):
                counts[state(r["rounds"][k])][k] += 1
        pct = [[100 * c / len(rs) for c in row] for row in counts]
        bottom = [0.0] * K
        for s, (row, col) in enumerate(zip(pct, STATE_COLORS)):
            ax.bar(xs, row, bottom=bottom, color=col, label=STATES[s], **bar_kw(K))
            bottom = [b + v for b, v in zip(bottom, row)]
        ax.set_xticks(axticks)
        ax.set_xlim(0.5, K + 0.5)
        ax.set_ylim(0, 100)
        print(f"  {lab}")
        print("    round" + " " * 30 + " ".join(f"{k:>5}" for k in ticks))
        for s, row in enumerate(pct):
            print(f"    {STATES[s][:34]:<34} " + " ".join(f"{row[k - 1]:5.0f}" for k in ticks))
    leg = [Patch(color=c, label=s) for s, c in zip(STATES, STATE_COLORS)]
    fig.legend(handles=leg[::-1], loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"{' vs '.join(labels)}: test tasks, {K} rounds, solver {a.solver}", x=0.06, ha="left",
                 fontsize=13, color=INK)
    p1 = os.path.join(out, "compare_rounds.png")
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------- figure 3: how far the code moves from the ground truth ----------
    with open(config.TASKS_PATH) as f:
        gts = {t["task_id"]: t["gt_code"] for t in json.load(f)}
    traces = [[code_trace(r, gts[r["task_id"]]) for r in rs if r["task_id"] in gts] for rs in data]
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, max(3, len(data)), height_ratios=[1, 1.1], hspace=0.45, wspace=0.28)
    lines_panels = [
        ("Still the ground truth (same program)", "% of runs", lambda tr, k: 100 * sum(t[k][0] <= 1 for t in tr) / len(tr)),
        ("Lines changed vs the ground truth", "mean % of lines", lambda tr, k: sum(t[k][1] for t in tr) / len(tr)),
        ("Lines changed vs the previous round", "mean % of lines", lambda tr, k: sum(t[k][2] for t in tr) / len(tr)),
    ]
    for j, (title, yl, fn) in enumerate(lines_panels):
        ax = fig.add_subplot(gs[0, j])
        style(ax, title, yl)
        for i, (tr, lab) in enumerate(zip(traces, labels)):
            ys = [fn(tr, k) for k in range(K)]
            ax.plot(xs, ys, color=ARM_COLORS[i], linewidth=2 if K <= 20 else 1.6, label=lab, **line_kw(K))
            ax.annotate(f"{ys[-1]:.0f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        ax.set_xticks(axticks)
        ax.set_xlim(0.7, K + 0.9 if K <= 20 else K * 1.06)
        ax.set_ylim(0, 105 if j == 0 else None)
        ax.set_ylim(bottom=0)
        if j == 0:
            ax.legend(frameon=False, fontsize=9, loc="lower left")
    print(f"\nHow far the code is from the ground truth at each round ({len(traces[0])} runs per arm{shown}):")
    for i, (tr, lab) in enumerate(zip(traces, labels)):
        ax = fig.add_subplot(gs[1, i])
        style(ax, f"{lab}: code vs the ground truth", "% of runs")
        pct = [[100 * sum(t[k][0] == s for t in tr) / len(tr) for k in range(K)] for s in range(len(CODE_STATES))]
        bottom = [0.0] * K
        for s, (row, col) in enumerate(zip(pct, CODE_COLORS)):
            ax.bar(xs, row, bottom=bottom, color=col, **bar_kw(K))
            bottom = [b + v for b, v in zip(bottom, row)]
        ax.set_xticks(axticks)
        ax.set_xlim(0.5, K + 0.5)
        ax.set_ylim(0, 100)
        print(f"  {lab}")
        print("    round" + " " * 48 + " ".join(f"{k:>5}" for k in ticks))
        for s, row in enumerate(pct):
            print(f"    {CODE_STATES[s][:52]:<52} " + " ".join(f"{row[k - 1]:5.0f}" for k in ticks))
        print(f"    {'mean % lines changed vs GT':<52} " + " ".join(f"{sum(t[k - 1][1] for t in tr) / len(tr):5.0f}" for k in ticks))
    leg3 = [Patch(color=c, label=s) for s, c in zip(CODE_STATES, CODE_COLORS)]
    fig.legend(handles=leg3, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(f"How much the code changes: {' vs '.join(labels)}, solver {a.solver}", x=0.06, ha="left",
                 fontsize=13, color=INK)
    p3 = os.path.join(out, "compare_code.png")
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---------- figure 2: per-task grid for one sampling seed ----------
    per = [{r["task_id"]: r for r in rs if r["seed"] == a.seed} for rs in data]
    tasks = sorted(set.intersection(*[set(p) for p in per]))
    if not tasks:
        print(f"No runs with sampling seed {a.seed}; task grid skipped.")
        print(f"\nSaved {p1} and {p3}")
        return

    def first_break(t, p):
        rr = p[t]["rounds"]
        return next((k for k in range(K) if not rr[k]["passed"]), K)

    # order rows by the first arm: tasks that break earliest on top
    tasks.sort(key=lambda t: (first_break(t, per[0]), -sum(state(x) == 3 for x in per[0][t]["rounds"]), t))
    cmap = ListedColormap(STATE_COLORS)
    h = max(6, 0.17 * len(tasks) + 2)
    fig, axes = plt.subplots(1, len(per), figsize=(max(4.2, 0.06 * K) * len(per) + 2, h), sharey=True,
                             layout="constrained")
    axes = list(axes) if len(per) > 1 else [axes]
    for ax, p, lab in zip(axes, per, labels):
        grid = [[state(p[t]["rounds"][k]) for k in range(K)] for t in tasks]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto", interpolation="nearest")
        ax.set_xticks([k - 1 for k in axticks])
        ax.set_xticklabels(axticks)
        ax.set_xticks([x - 0.5 for x in range(1, K)] if K <= 20 else [], minor=True)
        ax.set_yticks([y - 0.5 for y in range(1, len(tasks))], minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", length=0)
        ax.set_title(lab, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Round", color=INK2)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(tasks)))
    axes[0].set_yticklabels(tasks, fontsize=6.5, color=INK2)
    fig.legend(handles=leg[::-1], loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"Each test task over {K} rounds (sampling seed {a.seed}); rows sorted by when the "
                 f"{labels[0].lower()} first breaks", fontsize=12, color=INK)
    p2 = os.path.join(out, "compare_tasks.png")
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {p1}, {p3} and {p2}")


if __name__ == "__main__":
    main()
