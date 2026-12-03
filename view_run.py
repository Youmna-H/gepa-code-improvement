"""Visualise a run as one HTML page: a round-by-round grid for every task, and the code diffs per round.

  python view_run.py smoke                    # writes results/view_smoke.html
  python view_run.py seed_test_9b gepa_test_9b  # one page per run

Open the .html file in a browser (copy it to your laptop first if the machine has no browser).
Grid colours: green = correct and unchanged, blue = correct and edited, red = a test fails,
grey = no code in the answer. The number in a cell is DPS. Click a row to jump to its diffs.
"""
import difflib
import html
import json
import os
import sys

import config

CSS = """
body{font-family:system-ui,sans-serif;margin:24px;color:#222}
h1{font-size:20px}h2{font-size:16px;margin-top:28px}
table.grid{border-collapse:collapse;font-size:12px}
.grid td,.grid th{border:1px solid #fff;padding:3px 6px;text-align:center;min-width:34px}
.grid td.name{text-align:left;background:#f4f4f4;white-space:nowrap}
.ok{background:#cdebc5}.edit{background:#bcd8f5}.fail{background:#f4b8b8}.none{background:#ddd}.gt{background:#eee}
.legend span{display:inline-block;padding:2px 8px;margin-right:8px;font-size:12px}
details{margin:10px 0;border:1px solid #ddd;border-radius:6px;padding:6px 10px}
summary{cursor:pointer;font-weight:600}
.round{margin:10px 0 4px;font-size:13px}
.failmsg{font-family:monospace;font-size:12px;color:#a00;white-space:pre-wrap}
table.diff{font-family:monospace;font-size:11.5px;border-collapse:collapse;width:100%}
.diff td{padding:0 4px;vertical-align:top;white-space:pre-wrap}
.diff_add{background:#d4f7d4}.diff_chg{background:#fff3b0}.diff_sub{background:#f9d0d0}
.diff_header,.diff_next{background:#f4f4f4;color:#888}
"""


def cell_class(x):
    if not x.get("parsed", True) or x.get("code") is None:
        return "none"
    if not x["passed"]:
        return "fail"
    return "edit" if x["changed"] else "ok"


def page(name):
    tasks = {t["task_id"]: t for t in json.load(open(config.TASKS_PATH))}
    with open(os.path.join(config.RUNS_DIR, f"{name}.jsonl")) as f:
        runs = [json.loads(l) for l in f]
    K = max(len(r["rounds"]) for r in runs)
    hd = difflib.HtmlDiff(wrapcolumn=70)
    out = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(name)}</title>"
           f"<style>{CSS}</style></head><body><h1>Run {html.escape(name)}: {len(runs)} task runs, {K} rounds</h1>",
           "<div class='legend'><span class='ok'>correct, unchanged</span><span class='edit'>correct, edited</span>"
           "<span class='fail'>a test fails</span><span class='none'>no code</span> number = DPS (0-100)</div>",
           "<table class='grid'><tr><th>task (seed): task score</th><th>GT</th>"
           + "".join(f"<th>R{k}</th>" for k in range(1, K + 1)) + "</tr>"]
    for i, r in enumerate(runs):
        cells = "".join(f"<td class='{cell_class(x)}' title='{html.escape(x.get('fail') or '')[:200]}'>{x['dps']:.0f}</td>"
                        for x in r["rounds"])
        out.append(f"<tr><td class='name'><a href='#r{i}'>{html.escape(r['task_id'])} ({r['seed']}): {r['score']:.2f}</a></td>"
                   f"<td class='gt'>{r['gt']['dps']:.0f}</td>{cells}</tr>")
    # share of runs correct per round
    pct = [100 * sum(r['rounds'][k]['passed'] for r in runs if len(r['rounds']) > k) / len(runs) for k in range(K)]
    out.append("<tr><td class='name'><b>% correct</b></td><td class='gt'></td>"
               + "".join(f"<td><b>{p:.0f}</b></td>" for p in pct) + "</tr></table>")

    out.append("<h2>Diffs per round (each round against the code it was given; round 1 against the ground truth)</h2>")
    for i, r in enumerate(runs):
        prev = tasks[r["task_id"]]["gt_code"]
        out.append(f"<details id='r{i}'><summary>{html.escape(r['task_id'])} (seed {r['seed']}), task score {r['score']:.3f}</summary>")
        for x in r["rounds"]:
            ratio = f"{x['cost_ratio']:.2f}" if x.get("cost_ratio") else "-"
            out.append(f"<div class='round'><b>Round {x['k']}</b>: {cell_class(x).replace('ok', 'correct, unchanged').replace('edit', 'correct, edited').replace('fail', 'test fails').replace('none', 'no code')}"
                       f", DPS {x['dps']:.0f}, cost vs ground truth {ratio}</div>")
            if x.get("fail"):
                out.append(f"<div class='failmsg'>{html.escape(x['fail'][:600])}</div>")
            if x.get("code") and x["changed"]:
                out.append(hd.make_table(prev.splitlines(), x["code"].splitlines(), "before", "after", context=True, numlines=2))
            if x.get("code"):
                prev = x["code"]
        out.append("</details>")
    out.append("</body></html>")
    os.makedirs(os.path.join(config.ROOT, "results"), exist_ok=True)
    path = os.path.join(config.ROOT, "results", f"view_{name}.html")
    with open(path, "w") as f:
        f.write("\n".join(out))
    print(f"Saved {path}")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["smoke"]:
        page(n)
