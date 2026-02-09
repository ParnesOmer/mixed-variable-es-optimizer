"""Read results CSV and print summary stats + typical seed per instance."""
import sys
from pathlib import Path

_root = Path(__file__).resolve()
_root = _root.parents[2] if "debug" in _root.parts else _root.parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from scripts._script_utils import ensure_src_on_path
ensure_src_on_path()

import argparse

import numpy as np


def main():
    p = argparse.ArgumentParser(description="Summarize results CSV by (dim, cond).")
    p.add_argument("--csv", type=str, default="results/results.csv")
    args = p.parse_args()

    root = _root
    csv_path = root / args.csv

    import csv as csv_module
    rows = []
    with open(csv_path, newline="") as f:
        r = csv_module.DictReader(f)
        for row in r:
            rows.append({
                "dim": int(row["dim"]),
                "cond": int(row["cond"]),
                "seed": int(row["seed"]),
                "best_f_final": float(row["best_f_final"]),
                "best_eval": int(row["best_eval"]),
            })

    # Group by (dim, cond)
    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dim"], row["cond"])].append(row)

    dims = sorted({d for d, c in groups})
    conds = sorted({c for d, c in groups})

    for dim in dims:
        for cond in conds:
            key = (dim, cond)
            if key not in groups:
                continue
            group = groups[key]
            best_f = np.array([r["best_f_final"] for r in group])
            best_eval = np.array([r["best_eval"] for r in group])

            count = len(best_f)
            median_f = np.median(best_f)
            p25_f = np.percentile(best_f, 25)
            p75_f = np.percentile(best_f, 75)
            min_f = np.min(best_f)
            max_f = np.max(best_f)
            median_eval = np.median(best_eval)

            dev = np.abs(best_f - median_f)
            typical_idx = np.argmin(dev)
            typical_seed = group[typical_idx]["seed"]
            typical_best_f = group[typical_idx]["best_f_final"]
            typical_best_eval = group[typical_idx]["best_eval"]

            print(f"dim={dim} cond={cond}  n={count}")
            print(f"  best_f_final: median={median_f:.6e}  p25={p25_f:.6e}  p75={p75_f:.6e}  min={min_f:.6e}  max={max_f:.6e}")
            print(f"  best_eval: median={median_eval:.0f}")
            print(f"  typical_seed={typical_seed}  best_f_final={typical_best_f:.6e}  best_eval={typical_best_eval}")
            print()


if __name__ == "__main__":
    main()
