"""Multi-seed sanity check on a single instance."""
import sys
from pathlib import Path

_root = Path(__file__).resolve()
_root = _root.parents[2] if "debug" in _root.parts else _root.parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from scripts._script_utils import ensure_src_on_path
ensure_src_on_path()

import numpy as np

from src.es_mixed import run_one

DIM = 10
COND = 100
BUDGET = 2000
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109]


def main():
    best_finals = []

    for seed in SEEDS:
        res = run_one(
            dim=DIM,
            cond=COND,
            seed=seed,
            budget=BUDGET,
            sigma_r=1.0,
            p_z=0.9,
        )

        best_f = res["best_f_final"]
        hist = res["fhistory_best"]
        n_evals = res["n_evals"]
        sigma_r_final = res["sigma_r_final"]
        sigma_updates = len(res["sigma_r_history"])

        print(f"seed={seed}  best_f_final={best_f:.6e}  sigma_r_final={sigma_r_final:.6e}  sigma_updates={sigma_updates}")

        assert n_evals == BUDGET, f"n_evals {n_evals} != budget {BUDGET}"
        assert len(hist) == BUDGET, f"len(fhistory_best) {len(hist)} != budget {BUDGET}"
        assert all(h1 >= h2 for h1, h2 in zip(hist[:-1], hist[1:])), "fhistory_best not non-increasing"
        assert all(np.isfinite(v) for v in hist), "fhistory_best contains NaN or inf"

        best_finals.append(best_f)

    best_finals = np.array(best_finals)
    median_f = np.median(best_finals)
    min_f = np.min(best_finals)
    max_f = np.max(best_finals)

    print(f"\nmedian best_f_final = {median_f:.6e}")
    print(f"min best_f_final = {min_f:.6e}, max best_f_final = {max_f:.6e}")


if __name__ == "__main__":
    main()
