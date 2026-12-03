"""Heartbeat and stall detector for long runs.

Every HEARTBEAT_MIN minutes it prints one line (rounds scored, LLM calls, calls in flight).
If nothing at all happens for STALL_MIN minutes (no round scored, no LLM call finished or failed),
it writes every thread's stack to runs/stall_<time>.txt and exits with code 3, so a frozen run
stops loudly instead of hanging. Rerun the same command: GEPA resumes from its run dir and the
cached answers and scores make the replay fast.
"""
import faulthandler
import os
import sys
import threading
import time

HEARTBEAT_MIN = float(os.environ.get("HEARTBEAT_MIN", "10"))
STALL_MIN = float(os.environ.get("STALL_MIN", "60"))  # must exceed one reflection timeout (30 min)

_lock = threading.Lock()
_s = dict(rounds=0, llm_ok=0, llm_fail=0, in_flight=0, last=time.time(), started=False)


def _touch(**inc):
    with _lock:
        for k, v in inc.items():
            _s[k] += v
        _s["last"] = time.time()


def round_done():
    _touch(rounds=1)


def llm_started():
    with _lock:
        _s["in_flight"] += 1


def llm_finished(ok):
    _touch(in_flight=-1, **({"llm_ok": 1} if ok else {"llm_fail": 1}))


def _loop(runs_dir):
    t_beat = time.time()
    while True:
        time.sleep(15)
        now = time.time()
        with _lock:
            s = dict(_s)
        idle = (now - s["last"]) / 60
        if now - t_beat >= HEARTBEAT_MIN * 60:
            t_beat = now
            print(f"[heartbeat {time.strftime('%Y-%m-%d %H:%M:%S')}] rounds scored {s['rounds']}, "
                  f"LLM calls ok {s['llm_ok']} / failed {s['llm_fail']}, in flight {s['in_flight']}, "
                  f"last activity {idle:.0f} min ago", flush=True)
        if idle >= STALL_MIN:
            path = os.path.join(runs_dir, f"stall_{time.strftime('%Y%m%d_%H%M%S')}.txt")
            msg = (f"\n[watchdog {time.strftime('%Y-%m-%d %H:%M:%S')}] STALLED: no round scored and no LLM call "
                   f"finished for {idle:.0f} min ({s['in_flight']} LLM calls in flight). Thread stacks saved to {path}. "
                   f"Stopping with exit code 3. Check the tunnel (curl --noproxy '*' -m 10 http://localhost:8000/v1/models), "
                   f"then rerun the same command; it resumes.\n")
            print(msg, file=sys.stderr, flush=True)
            try:
                with open(path, "w") as f:
                    f.write(msg)
                    faulthandler.dump_traceback(file=f, all_threads=True)
            except OSError:
                pass
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            sys.stderr.flush()
            os._exit(3)


def start(runs_dir):
    with _lock:
        if _s["started"]:
            return
        _s["started"] = True
        _s["last"] = time.time()
    # under nohup, stdout goes to a file and Python holds output back in 8 KB chunks; print each line now
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(line_buffering=True)
        except (AttributeError, ValueError):
            pass
    os.makedirs(runs_dir, exist_ok=True)
    threading.Thread(target=_loop, args=(runs_dir,), daemon=True, name="watchdog").start()
    print(f"Watchdog on: heartbeat every {HEARTBEAT_MIN:g} min; stops the run if nothing happens for {STALL_MIN:g} min.",
          flush=True)
