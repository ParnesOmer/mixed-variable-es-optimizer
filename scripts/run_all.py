"""Run ES on all instances and write per-seed results to CSV."""
import argparse
import csv
import sys
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))
from _script_utils import ensure_src_on_path
ensure_src_on_path()

from src.es_mixed import run_one

DIMS = [10, 30, 80]
CONDS = [1, 100, 10000]


def main():
    p = argparse.ArgumentParser(description="Run (1+1)-ES on all instances, CSV only.")
    p.add_argument("--budget", type=int, default=20000, help="Eval budget (default 20000 for quick validation)")
    p.add_argument("--nruns", type=int, default=30)
    p.add_argument("--pz", type=float, default=0.9)
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=1.2)
    p.add_argument("--epoch-len", type=int, default=None)
    p.add_argument("--out", type=str, default="results/results.csv")
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sigma_r_init = args.sigma
    epoch_len = args.epoch_len

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "dim", "cond", "seed", "budget", "p_z", "sigma_r_init", "alpha", "epoch_len",
            "best_f_final", "best_eval",
            "sigma_r_final", "sigma_updates",
            "restarts_used",
        ])

        for dim in DIMS:
            for cond in CONDS:
                for seed in range(args.nruns):
                    res = run_one(
                        dim=dim,
                        cond=cond,
                        seed=seed,
                        budget=args.budget,
                        sigma_r=args.sigma,
                        p_z=args.pz,
                        alpha=args.alpha,
                        epoch_len=epoch_len,
                    )
                    best_f = res["best_f_final"]
                    best_eval = res["best_eval"]
                    sigma_r_final = res["sigma_r_final"]
                    sigma_updates = len(res["sigma_r_history"])
                    restarts_used = res.get("restarts_used", 0)

                    w.writerow([
                        dim, cond, seed, args.budget, args.pz, sigma_r_init, args.alpha, epoch_len,
                        best_f, best_eval,
                        sigma_r_final, sigma_updates,
                        restarts_used,
                    ])
                    f.flush()

                    print(f"dim={dim} cond={cond} seed={seed}/{args.nruns} best={best_f:.6e} best_eval={best_eval}")


if __name__ == "__main__":
    main()
