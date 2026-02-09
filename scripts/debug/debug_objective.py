"""Debug script to test the objective function."""
import sys
from pathlib import Path

_root = Path(__file__).resolve()
_root = _root.parents[2] if "debug" in _root.parts else _root.parents[1]
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from scripts._script_utils import ensure_src_on_path
ensure_src_on_path()

import numpy as np

from src.objective import make_objective


def main():
    """Test objective function construction and evaluation."""
    dim = 10
    cond = 100

    # Build objective
    f, lb, ub = make_objective(dim, cond)

    # Evaluate at zero vector
    x0 = np.zeros(dim)
    f_x0_1 = f(x0)
    print(f"f(x0) = {f_x0_1:.6e}")

    # Evaluate at random point
    np.random.seed(42)
    x1 = np.random.uniform(lb, ub, size=dim)
    f_x1 = f(x1)
    print(f"f(x1) = {f_x1:.6e}")

    # Re-evaluate at zero to confirm determinism
    f_x0_2 = f(x0)
    print(f"f(x0) (re-evaluated) = {f_x0_2:.6e}")

    # Check determinism
    if abs(f_x0_1 - f_x0_2) < 1e-10:
        print("Determinism confirmed: f(x0) values match")
    else:
        print("Warning: f(x0) values differ!")


if __name__ == "__main__":
    main()
