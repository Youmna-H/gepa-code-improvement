"""Calls to the vLLM servers: the solver (thinking off) and GEPA's reflection model (thinking on)."""
import hashlib
import json
import os
import threading
import time

from openai import OpenAI, Timeout

import config
import watchdog

_clients = {}
_clients_lock = threading.Lock()

# Each request gets a hard time limit, and we retry ourselves (the client's own retries are off) so
# every stuck or failed call is printed. Only after all attempts fail does the run stop, with an error.
SOLVER_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "600"))        # seconds for one solver answer
REFLECT_TIMEOUT = float(os.environ.get("REFLECT_TIMEOUT", "1800"))  # seconds for one reflection (long thinking)
LLM_RETRIES = int(os.environ.get("LLM_RETRIES", "4"))               # attempts per request
_BACKOFF = [15, 60, 120, 300]


def _client(url, read_timeout):
    key = (url, read_timeout)
    with _clients_lock:
        if key not in _clients:
            _clients[key] = OpenAI(
                base_url=url, api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), max_retries=0,
                timeout=Timeout(read_timeout, connect=20.0))
        return _clients[key]


def _create(url, read_timeout, what, **kw):
    """chat.completions.create with a hard timeout, printed retries and a clear final error."""
    for attempt in range(1, LLM_RETRIES + 1):
        t0 = time.time()
        watchdog.llm_started()
        try:
            resp = _client(url, read_timeout).chat.completions.create(**kw)
            watchdog.llm_finished(ok=True)
            return resp
        except Exception as e:  # noqa: BLE001
            watchdog.llm_finished(ok=False)
            err = f"{type(e).__name__}: {str(e)[:200]}"
            if attempt == LLM_RETRIES:
                raise RuntimeError(
                    f"{what} request to {url} failed {LLM_RETRIES} times in a row (last: {err}). "
                    f"The server or the SSH tunnel is probably down. Check: curl --noproxy '*' -m 10 {url}/models "
                    f"then rerun the same command; it resumes.") from e
            wait = _BACKOFF[min(attempt - 1, len(_BACKOFF) - 1)]
            print(f"[llm {time.strftime('%H:%M:%S')}] {what} request failed after {time.time() - t0:.0f}s "
                  f"({err}); attempt {attempt}/{LLM_RETRIES}, retrying in {wait}s. If this repeats, check the "
                  f"tunnel: curl --noproxy '*' -m 10 {url}/models", flush=True)
            time.sleep(wait)


_CACHE_PATH = os.path.join(config.CACHE_DIR, "llm.jsonl")
_cache = None
_lock = threading.Lock()

FENCE = "`" * 3


def user_message(instruction, code):
    """Base prompt's user turn: the instruction, then the previous program in a python block."""
    return f"{instruction}\n{FENCE}python\n{code.strip()}\n\n{FENCE}"


def _load():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(_CACHE_PATH):
            with open(_CACHE_PATH) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        _cache[r["key"]] = r["text"]
                    except Exception:  # noqa: BLE001
                        pass
    return _cache


def chat(messages, sampling, seed=None):
    """One solver chat completion, cached on disk by (model, messages, sampling, seed)."""
    model = config.MODELS[config.SOLVER]["hf"]
    key = hashlib.sha256(json.dumps([model, messages, sampling, seed], sort_keys=True).encode()).hexdigest()
    with _lock:
        hit = _load().get(key)
    if hit is not None:
        return hit
    kw = dict(sampling)
    if seed is not None:
        kw["seed"] = seed
    resp = _create(config.SOLVER_URL, SOLVER_TIMEOUT, "solver", model=model, messages=messages, **kw)
    text = resp.choices[0].message.content or ""
    with _lock:
        _cache[key] = text
        with open(_CACHE_PATH, "a") as f:
            f.write(json.dumps({"key": key, "text": text}) + "\n")
    return text


def improve(system_prompt, code, seed, user_instruction=config.USER_INSTRUCTION):
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message(user_instruction, code)},
    ]
    return chat(msgs, config.TASK_SAMPLING, seed=seed)


def reflection_lm(prompt):
    """GEPA's LanguageModel protocol: (str | list[dict]) -> str. Not cached, so every proposal is fresh."""
    msgs = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    resp = _create(config.reflect_url(), REFLECT_TIMEOUT, "reflection",
                   model=config.MODELS[config.reflector()]["hf"], messages=msgs, **config.reflect_sampling())
    return resp.choices[0].message.content or ""
