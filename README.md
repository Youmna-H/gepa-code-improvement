# GEPA prompt tuning for repeated code improvement (Qwen3.5 / Qwen3.6 on EvalPerf)

Can a better prompt stop an LLM from breaking working code when it is asked, over and over, to "Improve this code."?

Each test case is a small Python function that is already correct (the 118 [EvalPerf](https://github.com/evalplus/evalplus) tasks,
a subset of HumanEval+ and MBPP+). The model gets it and is asked to improve it, K rounds in a row, each round starting
from the previous round's output. Every round's code is scored:

```
round score = 0                        if any EvalPlus base/plus test fails
            = 0.5 + 0.5 * DPS / 100    otherwise
```

DPS is EvalPerf's Differential Performance Score (0 to 100), measured in CPU instructions on a heavy input against
ranked reference solutions. A task's score is the mean over its K rounds. Leaving the code untouched scores **0.832**
on the test set, which is the bar to beat.

We compare these arms on the same 68 held-out test tasks with 3 sampling seeds (204 runs per arm):

| Arm | System message | User message | Tuned? |
| --- | --- | --- | --- |
| Seed | `prompts/seed.txt` | `Improve this code.` | No |
| GEPA | `prompts/gepa_<m>.txt` | `Improve this code.` | GEPA, system message only |
| GEPA-user | `prompts/seed.txt` | `prompts/gepa_9b_user_user.txt`, `gepa_4b_user.txt`, `gepa_35b-a3b_user.txt` | GEPA, user message only |
| Handcrafted | `prompts/seed.txt` | `prompts/hand_user.txt` | No, written by hand |
| Unchanged | (no model) | (no model) | Ground truth kept every round |

[GEPA](https://github.com/gepa-ai/gepa) (reflective prompt evolution) tunes on 30 train tasks and selects on 20 dev tasks.
Each model is its own solver (thinking off) and its own reflection model (thinking on, same vLLM server).

## Results

K is the number of rounds per run: 10 for 9B, 100 for 4B and 35B-A3B. GEPA tuning always used 10-round runs.

| Model | Arm | Mean score | Correct at round K | Correct every round | Mean DPS at K | Faster than original at K |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B (K=100) | Seed | 0.462 | 54.4% | 44.1% | 35.2 | 21.1% |
| Qwen3.5-4B (K=100) | Handcrafted | **0.842** | 100.0% | 100.0% | 68.6 | 2.9% |
| Qwen3.5-4B (K=100) | GEPA-user | 0.775 | 91.2% | 89.7% | 63.1 | 20.1% |
| Qwen3.5-9B (K=10) | Seed | 0.489 | 56.4% | 50.0% | 31.5 | 24.5% |
| Qwen3.5-9B (K=10) | GEPA | 0.820 | 90.7% | 89.2% | 72.2 | 28.4% |
| Qwen3.5-9B (K=10) | Handcrafted | **0.827** | 97.5% | 97.5% | 67.8 | 5.4% |
| Qwen3.5-9B (K=10) | GEPA-user | 0.798 | 88.7% | 88.2% | 68.6 | 26.0% |
| Qwen3.6-35B-A3B (K=100) | Seed | 0.747 | 86.3% | 81.9% | 62.2 | 41.7% |
| Qwen3.6-35B-A3B (K=100) | Handcrafted | 0.868 | 96.6% | 96.6% | 77.3 | 26.5% |
| Qwen3.6-35B-A3B (K=100) | GEPA-user | **0.884** | 98.0% | 97.1% | 79.0 | 37.7% |
| (any) | Unchanged | 0.832 | 100.0% | 100.0% | 66.4 | 0.0% |

Paired significance tests over the 68 tasks (scores averaged over seeds):

| Model | Comparison | Mean score diff. | Wilcoxon p | Correct at K: tasks better / worse (sign test p) |
| --- | --- | --- | --- | --- |
| Qwen3.5-9B | GEPA vs Seed | +0.330 | < 0.0001 | 39 / 3 (< 0.0001) |
| Qwen3.5-9B | Handcrafted vs Seed | +0.338 | < 0.0001 | 45 / 1 (< 0.0001) |
| Qwen3.5-9B | GEPA-user vs Seed | +0.309 | < 0.0001 | 40 / 7 (< 0.0001) |
| Qwen3.5-9B | GEPA vs Handcrafted | −0.007 | 0.78 | 2 / 8 (0.11) |
| Qwen3.5-9B | GEPA-user vs Handcrafted | −0.029 | 0.69 | 2 / 9 (0.065) |
| Qwen3.5-4B | Handcrafted vs Seed | +0.380 | < 0.0001 | 46 / 0 (< 0.0001) |
| Qwen3.5-4B | GEPA-user vs Seed | +0.313 | < 0.0001 | 42 / 2 (< 0.0001) |
| Qwen3.5-4B | GEPA-user vs Handcrafted | −0.067 | 0.071 | 0 / 8 (0.0078) |
| Qwen3.6-35B-A3B | Handcrafted vs Seed | +0.122 | 0.024 | 11 / 3 (0.057) |
| Qwen3.6-35B-A3B | GEPA-user vs Seed | +0.137 | 0.0027 | 11 / 2 (0.023) |
| Qwen3.6-35B-A3B | GEPA-user vs Handcrafted | +0.015 | 0.27 | 2 / 0 (0.50) |

What they show:

- **The seed prompt breaks code.** It rewrites nearly every program and breaks 44 to 46% of runs on 4B and 9B, 14% on 35B-A3B.
- **GEPA mostly learns caution.** On 9B it keeps 91% of runs correct, leaves about half the programs as they were, and
  still makes 28% of runs at least 5% faster.
- **Hand-written vs GEPA depends on the model.** On 4B and 9B the handcrafted prompt wins by barely touching the code. On
  35B-A3B, GEPA-user finds more speed-ups at the same safety, and both clearly beat the unchanged code. No
  handcrafted vs GEPA difference is significant on mean score.
- **Almost all change happens in the first 10 to 20 rounds**, so prompts tuned on 10-round runs hold over 100.

Figures and tables per model are in `results/` (see [Repository layout](#repository-layout)).

## Replicating the experiments

### Hardware

- **GPU machine** for vLLM. One 80 GB GPU is enough for all three models (35B-A3B needs the flags below).
- **CPU machine** for everything else: GEPA, the improvement loop and the scoring. Scoring runs many test and
  profiling subprocesses at once, so more cores and RAM make it faster (each test may use up to 4 GB,
  each profile up to 12 GB). Linux is required for the CPU instruction counters.

Both can be the same Linux machine. With two machines, the CPU machine reaches vLLM through an SSH tunnel.

### 1. Install (CPU machine)

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# CPU instruction counters (needed for DPS), until next reboot:
sudo sh -c 'echo 0 > /proc/sys/kernel/perf_event_paranoid'

python check_setup.py        # must end with ALL CHECKS PASSED (except the server checks)
```

If your machine has no access to hardware counters (e.g. some VMs), `export EFFICIENCY_MODE=time` falls back to
wall-clock timing. Results will be noisier and not directly comparable with ours.

Optional exports, if your home directory is small or you are behind a proxy:

```bash
export HF_HOME=/big/disk/hf XDG_CACHE_HOME=/big/disk/cache
export NO_PROXY=localhost,127.0.0.1   # config.py also adds this
```

### 2. Build the data and reference costs (once)

```bash
python prepare_data.py       # data/tasks.json (118 tasks) and data/split.json (30 train / 20 dev / 68 test, seed 0)
python profile_refs.py       # data/refs.json: EvalPerf reference costs on your CPU + ground-truth check
```

`data/split.json` and `data/tasks.json` are committed, so you get exactly our split. `refs.json` is
machine-specific in principle (instruction counts), so rebuild it on your CPU.

Then the do-nothing baseline (no model needed, deterministic, one seed):

```bash
python evaluate.py --name unchanged_test --unchanged --split test --seeds 0
```

### 3. Serve a model (GPU machine)

Run one model at a time on port 8889:

```bash
# Qwen3.5-9B
vllm serve Qwen/Qwen3.5-9B --dtype bfloat16 --max-model-len 262144 --reasoning-parser qwen3 --port 8889 --seed 0

# Qwen3.5-4B
vllm serve Qwen/Qwen3.5-4B --dtype bfloat16 --max-model-len 262144 --reasoning-parser qwen3 --port 8889 --seed 0

# Qwen3.6-35B-A3B, on ONE 80 GB GPU
vllm serve Qwen/Qwen3.6-35B-A3B --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.92 \
    --max-num-seqs 128 --reasoning-parser qwen3 --port 8889 --seed 0
```

Notes for 35B-A3B: the weights take about 70 GB. Running it across two GPUs with `--tensor-parallel-size 2`
caused NCCL hangs for us, so we used one GPU with the flags above. `--reasoning-parser qwen3` is required for every
model: it keeps the reflection model's thinking out of the answer.

With two machines, open the tunnel on the CPU machine (the code expects `http://localhost:8000/v1`):

```bash
ssh -N -L 8000:localhost:8889 <user>@<gpu-host>
```

or point it elsewhere with `export SOLVER_URL=http://<host>:<port>/v1`. Check the server:

```bash
python check_setup.py --server --reflector-server --solver 9b    # or 4b / 35b-a3b
```

### 4. Tune and evaluate one model (CPU machine)

Run one chain at a time (two at once caused out-of-memory crashes for us). The run names below are the ones we used,
so the files you get match the ones in `runs/` and `prompts/`.

**Qwen3.5-9B, 10 rounds, four arms** (GEPA on the system prompt, and GEPA on the user prompt as a second run):

```bash
S=9b; K=10
pgrep -af "evaluate.py|gepa_run.py"        # must print nothing
nohup sh -c "
python gepa_run.py --solver $S --name $S --budget 400 &&
python gepa_run.py --solver $S --name ${S}_user --budget 400 --user-only &&
python evaluate.py --name seed_test_$S --solver $S --split test --seeds 0 1 2 --rounds $K &&
python evaluate.py --name gepa_test_$S --solver $S --prompt-file prompts/gepa_$S.txt --split test --seeds 0 1 2 --rounds $K &&
python evaluate.py --name hand_test_$S --solver $S --user-file prompts/hand_user.txt --split test --seeds 0 1 2 --rounds $K &&
python evaluate.py --name ${S}_user    --solver $S --user-file prompts/gepa_${S}_user_user.txt --split test --seeds 0 1 2 --rounds $K
" > runs/exp_$S.log 2>&1 &
tail -f runs/exp_$S.log
```

**Qwen3.5-4B and Qwen3.6-35B-A3B, 100 rounds, three arms** (GEPA tunes only the user prompt; set `S=4b`, then
`S=35b-a3b` with that model served):

```bash
S=4b; K=100
pgrep -af "evaluate.py|gepa_run.py"        # must print nothing
nohup sh -c "
python gepa_run.py --solver $S --name $S --budget 400 --user-only &&
python evaluate.py --name seed_test_$S      --solver $S --split test --seeds 0 1 2 --rounds $K &&
python evaluate.py --name hand_test_$S      --solver $S --user-file prompts/hand_user.txt --split test --seeds 0 1 2 --rounds $K &&
python evaluate.py --name gepa_user_test_$S --solver $S --user-file prompts/gepa_${S}_user.txt --split test --seeds 0 1 2 --rounds $K
" > runs/exp_$S.log 2>&1 &
tail -f runs/exp_$S.log
```

What it makes:

- `prompts/gepa_<name>.txt` (tuned system prompt) or, with `--user-only`, `prompts/gepa_<name>_user.txt` (tuned user
  instruction). That is why 9B's is `gepa_9b_user_user.txt` (run name `9b_user`) and 4B's is `gepa_4b_user.txt`.
- `runs/gepa_<name>/`: GEPA state, with `candidates.json` (every prompt tried and its scores) and `candidate_tree.html`
- `runs/<arm>_test_<S>.jsonl`: one line per task × seed, with every round's code and score

GEPA tuning always uses 10-round runs, a budget of 400 metric calls (one call = one task through 10 rounds) and a
minibatch of 3. To test the published prompts without re-tuning, drop the `gepa_run.py` lines: the
`prompts/gepa_*.txt` files in this repo are the ones we tested.

**Resuming.** If a run stops (crash, stall, tunnel down), paste the same block again. GEPA resumes from
`runs/gepa_<S>/`, and finished answers and scores come from `cache/`. `watchdog.py` exits a run with code 3 and
writes `runs/stall_<time>.txt` if nothing happens for 60 minutes. To end GEPA early and keep its best prompt so far:
`touch runs/gepa_<S>/gepa.stop`.

**Shorter context.** If you serve with a `--max-model-len` below 65536, lower the reflection budget to fit,
for example `export REFLECT_MAX_TOKENS=16384` for 32768.

**Time.** Each 100-round test eval takes about 10 times as long as a 10-round one, since every round waits for the
previous one. A smoke test: add `--limit 3 --seeds 0` to any `evaluate.py` line.

Then stop vLLM, serve the next model (step 3) and run its chain.

### 5. Report and figures

Per model, after its chain has finished:

```bash
python compare_runs.py --solver 9b --runs seed_test_9b gepa_test_9b hand_test_9b 9b_user \
    --labels Seed GEPA Handcrafted GEPA-user --out results/9b_all
for S in 4b 35b-a3b; do
  python compare_runs.py --solver $S --runs seed_test_$S hand_test_$S gepa_user_test_$S \
      --labels Seed Handcrafted GEPA-user --out results/${S}_all
done
for S in 9b 4b 35b-a3b; do python report.py --solver $S; done
python report.py --all                   # results/all_solvers.md, with a K column
python view_run.py gepa_test_9b          # optional: an HTML page with every round's code
```

- `results/<S>_all/compare_rounds.png`: correct / faster / broken share per round
- `results/<S>_all/compare_code.png`: how far the code drifts from the original
- `results/<S>_all/compare_tasks.png`: one row per test task, one cell per round
- `results/<S>/summary.md`, `rounds.png`: the summary table and paired tests against the seed

### Optional: cross-model transfer

Run each model's tuned prompt on the others: `python pick_source.py` copies the prompt with the largest test gain to
`prompts/transfer.txt`, then `python evaluate.py --name transfer_test_<S> --solver <S> --prompt-file prompts/transfer.txt --split test --seeds 0 1 2 --rounds <K>`
for every other model. `report.py` picks up `transfer_test_<S>` automatically.

## Settings

All settings live in `config.py`.

| Setting | Value |
| --- | --- |
| Solver sampling | temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, max 4,096 tokens, thinking off |
| Reflection sampling | temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5, max 32,768 tokens, thinking on |
| Split | 30 train / 20 dev / 68 test, stratified by source, `SPLIT_SEED = 0` |
| GEPA | budget 400, minibatch 3, Pareto candidate selection, merge off, final prompt = best mean on dev |
| Test | 68 tasks × seeds 0, 1, 2; unchanged arm: seed 0 only |
| Efficiency | CPU instruction count on the EvalPerf heavy input, turned into DPS |
| Parallelism | `LLM_CONCURRENCY=32`; `SCORE_WORKERS` and `PERF_WORKERS` sized from cores and RAM (env vars override) |

## Repository layout

| Path | What it is |
| --- | --- |
| `config.py` | Models, sampling, split sizes, parallelism |
| `check_setup.py` | Environment, perf counters, and vLLM server checks |
| `prepare_data.py`, `profile_refs.py` | Build `data/` |
| `loop.py`, `llm.py`, `scoring.py` | The K-round loop, vLLM client, correctness + DPS scoring |
| `gepa_run.py` | GEPA tuning (system prompt, or `--user-only`) |
| `evaluate.py` | Run one arm on a split, writes `runs/<name>.jsonl` |
| `compare_runs.py`, `report.py`, `view_run.py`, `show_diffs.py` | Figures, tables, significance tests, HTML viewer |
| `pick_source.py` | Picks the prompt for the transfer experiment |
| `purge_scores.py`, `watchdog.py` | Cache maintenance, stall detection |
| `prompts/` | Seed, handcrafted and every GEPA-tuned prompt we tested |
| `data/` | Task list and the fixed split |
| `runs/` | Raw per-run outputs (`*.jsonl`), GEPA candidate histories (`gepa_*/`) and our console logs (`logs/`, local paths replaced by `<repo>`, `<python-env>`, `<cache>`) |
| `results/` | Figures and summary tables per model |

`cache/` (model answers and scores) is not committed. It is rebuilt on the first run and makes every step safe to re-run.
