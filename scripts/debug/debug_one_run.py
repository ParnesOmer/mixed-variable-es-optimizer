"""Debug script for a single ES run."""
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

SIGMA_MIN = 1e-12
SIGMA_MAX = 1e2


def main():
    result = run_one(
        dim=10,
        cond=100,
        seed=123,
        budget=2000,
        sigma_r=1.0,
        p_z=0.9,
    )

    best_f = result["best_f_final"]
    hist = result["fhistory_best"]
    n_evals = result["n_evals"]
    sigma_r_final = result["sigma_r_final"]
    sigma_r_history = result["sigma_r_history"]

    print(f"best_f_final = {best_f:.6e}")
    print(f"fhistory first = {hist[0]:.6e}, last = {hist[-1]:.6e}")
    print(f"n_evals = {n_evals}")
    print(f"sigma_r_final = {sigma_r_final:.6e}")
    print(f"number of sigma updates = {len(sigma_r_history)}")

    n_show = 3
    if sigma_r_history:
        first = sigma_r_history[:n_show]
        last = sigma_r_history[-n_show:] if len(sigma_r_history) > n_show else sigma_r_history
        print(f"sigma_r_history first {n_show}: {first}")
        print(f"sigma_r_history last {n_show}: {last}")

    assert n_evals == 2000, f"n_evals {n_evals} != budget 2000"
    assert len(hist) == 2000, f"len(fhistory_best) {len(hist)} != budget 2000"
    assert all(h1 >= h2 for h1, h2 in zip(hist[:-1], hist[1:])), "fhistory_best not non-increasing"
    assert all(np.isfinite(v) for v in hist), "fhistory_best contains NaN or inf"
    assert np.isfinite(sigma_r_final), "sigma_r_final not finite"
    assert SIGMA_MIN <= sigma_r_final <= SIGMA_MAX, f"sigma_r_final {sigma_r_final} not in [{SIGMA_MIN}, {SIGMA_MAX}]"

    print("All sanity asserts passed.")


if __name__ == "__main__":
    main()
