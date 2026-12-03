"""Check and clean the score cache after the MemoryError bug (test subprocesses ran out of address space).

  python purge_scores.py            # report only: how many cached scores could be affected
  python purge_scores.py --purge    # back up the cache, then drop every failing or cost-less entry

Dropped entries are simply re-scored (with the fixed memory cap) the next time they are needed.
Passing entries with a cost are kept: a MemoryError can only turn a pass into a fail, never the reverse.
"""
import argparse
import json
import os
import shutil
import time

import config

path = os.path.join(config.CACHE_DIR, f"scores_{config.EFFICIENCY_MODE}.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--purge", action="store_true")
    a = ap.parse_args()
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa: BLE001
                pass
    fail = [r for r in rows if not r["val"]["passed"]]
    mem = [r for r in fail if "MemoryError" in (r["val"].get("fail") or "")]
    nocost = [r for r in rows if r["val"]["passed"] and r["val"].get("cost") is None]
    print(f"{path}: {len(rows)} cached scores, {len(fail)} failing "
          f"({len(mem)} mention MemoryError), {len(nocost)} passing but with no cost")
    if a.purge:
        bak = f"{path}.bak_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.copy(path, bak)
        keep = [r for r in rows if r["val"]["passed"] and r["val"].get("cost") is not None]
        with open(path, "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"Backup: {bak}. Kept {len(keep)}, dropped {len(rows) - len(keep)}; they are re-scored when needed.")


if __name__ == "__main__":
    main()
