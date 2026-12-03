"""The K-round improvement loop for one task, and a parallel runner over many tasks."""
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor

import config
import llm
import scoring
import watchdog

_BLOCK = re.compile(r"`{3}(?:python|py|Python)?[ \t]*\n(.*?)`{3}", re.S)


def load_tasks(split_name=None):
    with open(config.TASKS_PATH) as f:
        tasks = {t["task_id"]: t for t in json.load(f)}
    _, _, _, refs = scoring.load_data()
    # drop tasks whose ground truth does not pass (should be none)
    ok = {tid: t for tid, t in tasks.items() if refs.get(tid, {}).get("gt_passed", True)}
    if split_name is None:
        return list(ok.values())
    with open(config.SPLIT_PATH) as f:
        ids = json.load(f)[split_name]
    return [ok[i] for i in ids if i in ok]


def extract_code(text, entry_point):
    blocks = _BLOCK.findall(text)
    for b in reversed(blocks):
        if f"def {entry_point}" in b:
            return b.strip() + "\n"
    if blocks:
        return blocks[0].strip() + "\n"
    if f"def {entry_point}" in text:
        return text.strip() + "\n"
    return None


def _seed(seed, task_id, k):
    return int(hashlib.sha256(f"{seed}|{task_id}|{k}".encode()).hexdigest(), 16) % (2**31)


def _norm(code):
    return "\n".join(line.rstrip() for line in code.strip().splitlines() if line.strip())


def round_score(r):
    return (0.5 + 0.5 * r["dps"] / 100.0) if r["passed"] else 0.0


def run_task(task, system_prompt, K=config.K_ROUNDS, seed=0, unchanged=False, user_instruction=config.USER_INSTRUCTION):
    """Run K rounds starting from the ground truth. Returns a trajectory dict with a score in [0, 1]."""
    tid, ep = task["task_id"], task["entry_point"]
    gt = scoring.score_code(tid, task["gt_code"])
    code, rounds = task["gt_code"], []
    for k in range(1, K + 1):
        if unchanged:
            new, raw = code, ""
        else:
            # server errors are not caught on purpose: a dead server must stop the run, not score 0
            raw = llm.improve(system_prompt, code, _seed(seed, tid, k), user_instruction)
            new = extract_code(raw, ep)
        if new is None:
            r = dict(k=k, parsed=False, changed=False, passed=False,
                     fail="No Python code block found in the answer.", cost=None,
                     dps=0.0, dps_norm=0.0, cost_ratio=None, code=None, raw=raw[:2000])
        else:
            s = scoring.score_code(tid, new)
            r = dict(k=k, parsed=True, changed=_norm(new) != _norm(code), code=new, **s)
            code = new  # continue from the new code even if it broke
        r["score"] = round_score(r)
        rounds.append(r)
        watchdog.round_done()
    return dict(
        task_id=tid,
        seed=seed,
        score=sum(r["score"] for r in rounds) / K,
        gt=dict(passed=gt["passed"], cost=gt["cost"], dps=gt["dps"]),
        rounds=rounds,
    )


def run_many(tasks, system_prompt, K=config.K_ROUNDS, seed=0, unchanged=False, workers=None,
             user_instruction=config.USER_INSTRUCTION):
    workers = workers or config.LLM_CONCURRENCY
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda t: run_task(t, system_prompt, K, seed, unchanged, user_instruction), tasks))


def summarize(results, K=config.K_ROUNDS):
    """Per-round % correct and mean DPS (incorrect = 0) across results."""
    n = len(results)
    rows = []
    for k in range(K):
        rs = [res["rounds"][k] for res in results]
        rows.append(dict(
            round=k + 1,
            pct_correct=100.0 * sum(r["passed"] for r in rs) / n,
            mean_dps=sum(r["dps"] for r in rs) / n,
            pct_changed=100.0 * sum(r["changed"] for r in rs) / n,
        ))
    return rows
