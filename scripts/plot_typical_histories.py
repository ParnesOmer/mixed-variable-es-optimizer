"""Plot typical-run convergence curves from typical_histories.json."""
import sys
from pathlib import Path

_root = Path(__file__).resolve()
_root = _root.parents[2] if "debug" in _root.parts else _root.parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from scripts._script_utils import ensure_src_on_path
ensure_src_on_path()

import argparse
import json

import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description="Plot typical-run convergence from typical_histories.json.")
    p.add_argument("--json", type=str, default="results/typical_histories.json", help="Path to typical_histories.json")
    p.add_argument("--outdir", type=str, default="results/plots", help="Output directory for PNGs")
    args = p.parse_args()

    json_path = _root / args.json
    if not json_path.exists():
        print(f"JSON file not found: {json_path}")
        print("Run: python scripts/save_typical_histories.py  (then run this script again)")
        raise SystemExit(1)

    outdir = _root / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    with open(json_path) as f:
        data = json.load(f)

    meta = data.get("meta", {})
    instances = data.get("instances", [])
    if not instances:
        print("No instances in JSON.")
        raise SystemExit(1)

    p_z = meta.get("p_z")
    sigma = meta.get("sigma")
    alpha = meta.get("alpha")
    epoch_len = meta.get("epoch_len")

    for inst in instances:
        dim = inst["dim"]
        cond = inst["cond"]
        seed = inst["seed"]
        fhistory_best = inst["fhistory_best"]
        budget = len(fhistory_best)

        evals = list(range(1, budget + 1))
        y = [float(v) for v in fhistory_best]

        fig, ax = plt.subplots()
        ax.plot(evals, y)

        any_nonpositive = any(v <= 0 for v in y)
        if any_nonpositive:
            ax.set_yscale("linear")
        else:
            ax.set_yscale("log")

        title_parts = [f"dim={dim} cond={cond} seed={seed} budget={budget}"]
        if p_z is not None:
            title_parts.append(f"p_z={p_z}")
        if sigma is not None:
            title_parts.append(f"sigma={sigma}")
        if alpha is not None:
            title_parts.append(f"alpha={alpha}")
        if epoch_len is not None:
            title_parts.append(f"epoch_len={epoch_len}")
        ax.set_title("  ".join(title_parts))
        ax.set_xlabel("Evaluations")
        ax.set_ylabel("Best f(x) so far")
        ax.grid(True, alpha=0.3)

        out_path = outdir / f"typical_dim{dim}_cond{cond}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")

    print(f"Done. {len(instances)} plots in {outdir}")


if __name__ == "__main__":
    main()
