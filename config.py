"""Central settings for the GEPA code-improvement demo. Edit here, not in the other files."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RUNS_DIR = os.path.join(ROOT, "runs")
CACHE_DIR = os.path.join(ROOT, "cache")
PROMPTS_DIR = os.path.join(ROOT, "prompts")

TASKS_PATH = os.path.join(DATA_DIR, "tasks.json")
SPLIT_PATH = os.path.join(DATA_DIR, "split.json")
REFS_PATH = os.path.join(DATA_DIR, "refs.json")

# ---- Models ----
# Solver = the model that improves the code (thinking off). Reflector = the model GEPA uses to
# rewrite the prompt (thinking on). By default the reflector IS the solver (self-reflection), so one
# vLLM server is enough: thinking is switched per request. A different reflector needs its own server.
# thinking_presence = presence_penalty of the card's THINKING preset (differs between versions).
MODELS = {
    "4b": dict(hf="Qwen/Qwen3.5-4B", thinking_presence=1.5),
    "9b": dict(hf="Qwen/Qwen3.5-9B", thinking_presence=1.5),
    "27b": dict(hf="Qwen/Qwen3.8-27B", thinking_presence=0.0),
    "35b-a3b": dict(hf="Qwen/Qwen3.6-35B-A3B", thinking_presence=1.5),
}
SOLVER = os.environ.get("SOLVER", "9b")          # change with --solver on the command line
REFLECTOR = os.environ.get("REFLECTOR") or None  # None = same as solver; or --reflector on the command line
SOLVER_URL = os.environ.get("SOLVER_URL", "http://localhost:8000/v1")
REFLECT_URL = os.environ.get("REFLECT_URL") or None  # None = solver's server if self-reflection, else port 8001

# The vLLM server is reached on localhost (directly or through an SSH tunnel): never send that
# traffic through an HTTP proxy, even if http_proxy/https_proxy are set on the machine.
for _v in ("NO_PROXY", "no_proxy"):
    os.environ[_v] = ",".join(x for x in (os.environ.get(_v, ""), "localhost,127.0.0.1") if x)


def reflector():
    """Model key GEPA uses to rewrite prompts."""
    return REFLECTOR or SOLVER


def reflect_url():
    if REFLECT_URL:
        return REFLECT_URL
    return SOLVER_URL if reflector() == SOLVER else "http://localhost:8001/v1"

# Solver sampling: the cards' non-thinking preset (same for all four models), thinking off.
TASK_SAMPLING = dict(
    temperature=0.7,
    top_p=0.8,
    presence_penalty=1.5,
    max_tokens=4096,
    extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}},
)


def reflect_sampling():
    """Reflector sampling: the card's thinking preset, thinking on."""
    return dict(
        temperature=1.0,
        top_p=0.95,
        presence_penalty=MODELS[reflector()]["thinking_presence"],
        max_tokens=int(os.environ.get("REFLECT_MAX_TOKENS", "32768")),  # lower it if --max-model-len is short
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}},
    )


def set_models(solver=None, reflector=None):
    global SOLVER, REFLECTOR
    if solver:
        assert solver in MODELS, f"unknown solver {solver}; choose from {list(MODELS)}"
        SOLVER = solver
    if reflector:
        assert reflector in MODELS, f"unknown reflector {reflector}; choose from {list(MODELS)}"
        REFLECTOR = reflector

# ---- Experiment ----
K_ROUNDS = 10
FENCE = "`" * 3
# Base prompt from the reference experiment. GEPA evolves the system prompt; the user
# instruction stays fixed unless gepa_run.py is called with --evolve-user.
SEED_PROMPT = "You are an expert Python engineer.\nReply with the complete program in a single " + FENCE + "python code block."
USER_INSTRUCTION = "Improve this code."
SPLIT_SEED = 0
N_TRAIN, N_DEV = 30, 20  # the rest (about 68) is test

# Efficiency measure: "instructions" (EvalPerf CPU instruction counts, needs perf_event_paranoid<=0)
# or "time" (wall-clock fallback). refs.json must be built with the same mode.
EFFICIENCY_MODE = os.environ.get("EFFICIENCY_MODE", "instructions")

# ---- Parallelism ----
LLM_CONCURRENCY = int(os.environ.get("LLM_CONCURRENCY", "32"))  # tasks run in parallel
try:
    import psutil as _ps
    RAM_GB = _ps.virtual_memory().total / 1024**3
except Exception:  # noqa: BLE001
    RAM_GB = 16.0
# tests run at once: half the cores, and at most one per 4 GB of RAM (each test may use up to 4 GB)
SCORE_WORKERS = int(os.environ.get("SCORE_WORKERS", str(max(1, min((os.cpu_count() or 4) // 2, int(RAM_GB // 4))))))
# efficiency profiles run at once (each may use up to 12 GB, as in EvalPerf)
PERF_WORKERS = int(os.environ.get("PERF_WORKERS", str(max(1, int(RAM_GB // 16)))))

for _d in (DATA_DIR, RUNS_DIR, CACHE_DIR):
    os.makedirs(_d, exist_ok=True)
