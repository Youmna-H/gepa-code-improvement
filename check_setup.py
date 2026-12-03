"""Step 1/2 checks: perf counters, Python packages, and (optionally) the vLLM server."""
import sys


def main():
    ok = True
    print(f"Python {sys.version.split()[0]}")
    try:
        with open("/proc/sys/kernel/perf_event_paranoid") as f:
            v = int(f.read().strip())
        print(f"perf_event_paranoid = {v}" + ("" if v <= 0 else "   <-- run: sudo sh -c 'echo 0 > /proc/sys/kernel/perf_event_paranoid'"))
        ok &= v <= 0
    except Exception as e:  # noqa: BLE001
        print("could not read perf_event_paranoid:", e)
    try:
        from cirron import Collector
        with Collector() as c:
            sum(range(10**6))
        print(f"Cirron instruction count: {c.counters.instruction_count:,}  (OK)")
    except Exception as e:  # noqa: BLE001
        ok = False
        print("Cirron FAILED:", e)
    for mod in ("evalplus", "gepa", "openai", "matplotlib", "scipy"):
        try:
            m = __import__(mod)
            print(f"{mod:10s} {getattr(m, '__version__', 'installed')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"{mod:10s} MISSING ({e})")
    if "--server" in sys.argv or "--reflector-server" in sys.argv:
        import config
        from openai import OpenAI

        def arg(flag):
            return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else None

        config.set_models(arg("--solver"), arg("--reflector"))
    if "--server" in sys.argv:
        model = config.MODELS[config.SOLVER]["hf"]
        cli = OpenAI(base_url=config.SOLVER_URL, api_key="EMPTY")
        print(f"Solver server {config.SOLVER_URL} serves:", [m.id for m in cli.models.list().data], f"(expected {model})")
        r = cli.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Write a Python function add(a, b). Code only."}],
            **config.TASK_SAMPLING,
        )
        text = r.choices[0].message.content or ""
        print("Solver sample answer:\n" + text[:400])
        if "<think>" in text or "def add" not in text:
            ok = False
            print("WARNING: thinking text in the answer, or no function; check the server flags.")
    if "--reflector-server" in sys.argv:
        model = config.MODELS[config.reflector()]["hf"]
        cli = OpenAI(base_url=config.reflect_url(), api_key="EMPTY")
        print(f"Reflector server {config.reflect_url()} serves:", [m.id for m in cli.models.list().data], f"(expected {model})")
        r = cli.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "In one sentence: why can refactoring code break edge cases?"}],
            **config.reflect_sampling(),
        )
        text = r.choices[0].message.content or ""
        print("Reflector sample answer (thinking stripped):\n" + text[:400])
        if not text.strip() or "<think>" in text:
            ok = False
            print("WARNING: empty answer or thinking text in the answer; check --reasoning-parser qwen3.")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED (see above)")


if __name__ == "__main__":
    main()
