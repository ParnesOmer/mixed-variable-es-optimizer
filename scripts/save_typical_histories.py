"""Re-run typical seed per instance and save fhistory_best to JSON."""
import sys
from pathlib import Path

_root = Path(__file__).resolve()
_root = _root.parents[2] if "debug" in _root.parts else _root.parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from scripts._script_utils import ensure_src_on_path
ensure_src_on_path()

import argparse
import csv as csv_module
import json

import numpy as np

from src.es_mixed import run_one


def main():
    p = argparse.ArgumentParser(description="Re-run typical seed per (dim,cond), save fhistory to JSON.")
    p.add_argument("--csv", type=str, default="results/results.csv")
    p.add_argument("--budget", type=int, default=None, help="Override budget for re-run (e.g. 1000000)")
    p.add_argument("--out", type=str, default="results/typical_histories.json")
    args = p.parse_args()

    csv_path = _root / args.csv
    rows = []
    with open(csv_path, newline="") as f:
        r = csv_module.DictReader(f)
        for row in r:
            rows.append({
                "dim": int(row["dim"]),
                "cond": int(row["cond"]),
                "seed": int(row["seed"]),
                "budget": int(row["budget"]),
                "p_z": float(row["p_z"]),
                "sigma_r_init": float(row["sigma_r_init"]),
                "alpha": float(row["alpha"]),
                "epoch_len": row["epoch_len"].strip() or None,
                "best_f_final": float(row["best_f_final"]),
                "best_eval": int(row["best_eval"]),
            })
    if not rows:
        raise SystemExit("CSV has no data rows.")

    from collections import defaultdict
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dim"], row["cond"])].append(row)

    instances = []
    for (dim, cond), group in sorted(groups.items()):
        best_f = np.array([r["best_f_final"] for r in group])
        median_f = np.median(best_f)
        dev = np.abs(best_f - median_f)
        typical_idx = np.argmin(dev)
        row = group[typical_idx]
        typical_seed = row["seed"]
        budget = args.budget if args.budget is not None else row["budget"]
        epoch_len = row["epoch_len"]
        if epoch_len is not None:
            epoch_len = int(epoch_len)

        res = run_one(
            dim=dim,
            cond=cond,
            seed=typical_seed,
            budget=budget,
            sigma_r=row["sigma_r_init"],
            p_z=row["p_z"],
            alpha=row["alpha"],
            epoch_len=epoch_len,
        )
        instances.append({
            "dim": dim,
            "cond": cond,
            "seed": typical_seed,
            "best_f_final": res["best_f_final"],
            "best_eval": res["best_eval"],
            "fhistory_best": res["fhistory_best"],
            "sigma_r_final": res["sigma_r_final"],
            "sigma_r_history": res["sigma_r_history"],
        })

    first = rows[0]
    meta = {
        "budget": args.budget if args.budget is not None else first["budget"],
        "nruns": len(groups[(first["dim"], first["cond"])]),
        "p_z": first["p_z"],
        "sigma": first["sigma_r_init"],
        "alpha": first["alpha"],
        "epoch_len": first["epoch_len"],
    }

    out = {"meta": meta, "instances": instances}
    out_path = _root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=0)

    print(f"Saved {len(instances)} typical histories to {out_path}")


if __name__ == "__main__":
    main()
