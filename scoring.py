"""Correctness (EvalPlus base+plus tests) and efficiency (EvalPerf DPS) for one piece of code."""
import gc
import hashlib
import json
import multiprocessing
import os
import threading
import traceback
from statistics import mean

from evalplus.config import (
    DEFAULT_GT_TIME_LIMIT_FACTOR,
    DEFAULT_MIN_TIME_LIMIT,
    PERF_EVAL_TIMEOUT_SECOND,
)
from evalplus.data.mbpp import mbpp_deserialize_inputs
from evalplus.eval import PASS, untrusted_check
from evalplus.eval.utils import reliability_guard, swallow_io, time_limit
from evalplus.perf.profile import (
    are_profiles_broken,
    num_instruction_profiler,
    physical_runtime_profiler,
    profile,
)

import config

# Many threads start test subprocesses at once. Forking from several threads at the same moment
# can crash (e.g. newer filelock raises "os.fork is unsafe ..."), so process start-up is serialized.
# Only the fork itself waits; the tests still run in parallel.
_fork_lock = threading.Lock()
_orig_start = multiprocessing.process.BaseProcess.start


def _locked_start(self):
    with _fork_lock:
        # Freeze the garbage collector's view of existing objects for the fork: the test child then never
        # walks (and so never copies) this process's big heap, which otherwise costs each test child up to
        # this process's whole RAM. The parent unfreezes right after, so nothing changes for it.
        gc.freeze()
        try:
            return _orig_start(self)
        finally:
            gc.unfreeze()


multiprocessing.process.BaseProcess.start = _locked_start

# evalplus passes results back from the test subprocess through multiprocessing.Value/Array, which
# carry a lock. The child takes that lock on every "progress.value += 1". If the child is killed for
# a timeout while it holds the lock, the parent's next read of .value waits forever: that one thread
# never returns, the task never finishes, and the whole run freezes with no error and no server calls.
# Only the child writes these values, so lock-free shared memory is safe and removes the deadlock.
import evalplus.eval as _ev_eval  # noqa: E402
import evalplus.perf.profile as _ev_prof  # noqa: E402


def _raw_value(typecode, value, lock=True):
    return multiprocessing.RawValue(typecode, value)


def _raw_array(typecode, init, lock=True):
    return multiprocessing.RawArray(typecode, init)


_ev_eval.Value, _ev_eval.Array, _ev_prof.Value = _raw_value, _raw_array, _raw_value

# evalplus caps each test subprocess at 4 GB (12 GB when profiling) of *address space*. A forked child
# starts with the parent's whole address space, and with the EvalPlus data plus dozens of threads the
# parent is often past 4 GB already. The child then has no room left: any new allocation raises
# MemoryError and correct code is scored as failing. So the cap is set to what the child already has
# plus the intended headroom.
import math  # noqa: E402

import psutil  # noqa: E402

TEST_MEM_GB = float(os.environ.get("TEST_MEM_GB", "4"))  # extra memory a test may use on top of what it inherits


def _mem_cap_bytes(extra_gb=TEST_MEM_GB):
    return int(psutil.Process().memory_info().vms + extra_gb * 1024**3)


_ev_eval.query_maximum_memory_bytes = _mem_cap_bytes  # called inside the test child, after the fork

_lock = threading.Lock()
_DATA = None
_score_sema = threading.Semaphore(config.SCORE_WORKERS)
_perf_sema = threading.Semaphore(config.PERF_WORKERS)
_CACHE_PATH = os.path.join(config.CACHE_DIR, f"scores_{config.EFFICIENCY_MODE}.jsonl")
_cache = None
_cache_lock = threading.Lock()


def load_data():
    """problems + expected outputs (EvalPlus), EvalPerf tasks, and profiled references."""
    global _DATA
    with _lock:
        if _DATA is None:
            from evalplus.data import get_evalperf_data
            from evalplus.evalperf import get_evalplus_data

            problems, expected = get_evalplus_data()
            ptasks = get_evalperf_data()
            refs = {}
            if os.path.exists(config.REFS_PATH):
                with open(config.REFS_PATH) as f:
                    refs = json.load(f)
                if refs.get("_mode") != config.EFFICIENCY_MODE:
                    print(f"WARNING: refs.json was built with mode {refs.get('_mode')}, but "
                          f"EFFICIENCY_MODE={config.EFFICIENCY_MODE}. Ignoring it; rebuild with: python profile_refs.py")
                    refs = {}
            _DATA = (problems, expected, ptasks, refs)
    return _DATA


def _profiler():
    return num_instruction_profiler if config.EFFICIENCY_MODE == "instructions" else physical_runtime_profiler


def pe_input(task_id, ptask):
    if task_id.startswith("Mbpp/"):
        return mbpp_deserialize_inputs(task_id, ptask["pe_input"])[0]
    return ptask["pe_input"][0]


def measure_cost(task_id, code, rounds=1):
    """Instruction count (or seconds) on the EvalPerf heavy input. None if it errors or times out."""
    _, _, ptasks, _ = load_data()
    pt = ptasks[task_id]
    with _perf_sema:
        profs = _profile(code, pt, task_id, rounds)
    if are_profiles_broken(profs):
        return None
    return float(mean(profs))


def _profile(code, pt, task_id, rounds):
    return profile(
        code,
        pt["entry_point"],
        [pe_input(task_id, pt)],
        timeout_second_per_test=PERF_EVAL_TIMEOUT_SECOND,
        profile_rounds=rounds,
        memory_bound_gb=math.ceil(_mem_cap_bytes(12) / 1024**3),
        profiler=_profiler(),
    )


def dps_from_cost(cost, ref_costs, ref_scores):
    """Same rule as evalplus.evalperf: refs are ordered slow (index 0) to fast (last).
    Returns (dps, dps_norm, matching_cluster_idx)."""
    n = len(ref_costs)
    if cost is None:
        return 0.0, 0.0, -1
    for j in range(n - 1, -1, -1):
        if cost <= ref_costs[j]:
            return float(ref_scores[j]), 100.0 * (j + 1) / n, j
    return 0.0, 0.0, -1


def _actual_output_worker(code, entry_point, inp, q):
    try:
        reliability_guard(maximum_memory_bytes=_mem_cap_bytes())
        g = {}
        with swallow_io():
            exec(code, g)
            with time_limit(5):
                out = g[entry_point](*inp)
        q.put("returned " + repr(out)[:300])
    except BaseException as e:  # noqa: BLE001
        q.put(f"raised {type(e).__name__}: {str(e)[:200]}")


def actual_output(code, entry_point, inp):
    q = multiprocessing.Queue()
    p = multiprocessing.Process(target=_actual_output_worker, args=(code, entry_point, inp, q))
    p.start()
    p.join(8)
    if p.is_alive():
        p.kill()
        return "timed out (over 5 s)"
    try:
        return q.get_nowait()
    except Exception:  # noqa: BLE001
        return "crashed without output"


def check_correct(task_id, code):
    """Run base + plus tests. Returns (passed: bool, failure_text: str or '')."""
    problems, expected, _, _ = load_data()
    p, e = problems[task_id], expected[task_id]
    inputs = p["base_input"] + list(p["plus_input"])
    outs = e["base"] + e["plus"]
    stat, details = untrusted_check(
        task_id.split("/")[0].lower(),
        code,
        inputs,
        p["entry_point"],
        outs,
        p["atol"],
        e["base_time"] + e["plus_time"],
        fast_check=True,
        min_time_limit=DEFAULT_MIN_TIME_LIMIT,
        gt_time_limit_factor=DEFAULT_GT_TIME_LIMIT_FACTOR,
    )
    if stat == PASS:
        return True, ""
    if len(details) == 0 and stat != "timeout":
        # failed before any test ran: syntax error, missing function, bad import...
        try:
            compile(code, "<candidate>", "exec")
            why = actual_output(code, p["entry_point"], inputs[0])
        except SyntaxError as se:
            why = f"SyntaxError: {se}"
        return False, f"Code fails before/at the first test. Detail: {why}"
    i = len(details) - 1 if (details and not details[-1]) else len(details)
    i = min(i, len(inputs) - 1)
    what = "timed out" if stat == "timeout" else actual_output(code, p["entry_point"], inputs[i])
    return False, (
        f"Failed test #{i + 1} of {len(inputs)}. Input: {repr(inputs[i])[:300]} | "
        f"expected: {repr(outs[i])[:300]} | got: {what}"
    )


def _load_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(_CACHE_PATH):
            with open(_CACHE_PATH) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        _cache[r["key"]] = r["val"]
                    except Exception:  # noqa: BLE001
                        pass
    return _cache


def score_code(task_id, code):
    """Full score of one solution: correctness, cost, DPS, ratio to ground truth.
    Correctness and cost are cached on disk; DPS is recomputed from refs.json each time."""
    key = hashlib.sha256(f"{task_id}\n{code}".encode()).hexdigest()
    with _cache_lock:
        base = _load_cache().get(key)
    if base is None:
        with _score_sema:
            try:
                passed, fail = check_correct(task_id, code)
                cost = measure_cost(task_id, code) if passed else None
            except Exception:  # noqa: BLE001
                passed, fail, cost = False, "Scoring error: " + traceback.format_exc()[-300:], None
        base = dict(passed=passed, fail=fail, cost=cost)
        with _cache_lock:
            _cache[key] = base
            with open(_CACHE_PATH, "a") as f:
                f.write(json.dumps({"key": key, "val": base}) + "\n")
    _, _, _, refs = load_data()
    r = refs.get(task_id)
    if base["passed"] and r:
        dps, dps_norm, cl = dps_from_cost(base["cost"], r["ref_costs"], r["ref_scores"])
        ratio = (base["cost"] / r["gt_cost"]) if (base["cost"] and r.get("gt_cost")) else None
    else:
        dps, dps_norm, cl, ratio = 0.0, 0.0, -1, None
    return dict(base, dps=dps, dps_norm=dps_norm, cluster=cl, cost_ratio=ratio)
