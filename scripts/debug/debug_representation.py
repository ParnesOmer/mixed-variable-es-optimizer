"""Debug script to test representation utilities."""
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
from src.representation import split_x, merge_x, clip_yz, init_solution


def main():
    """Test representation utilities."""
    dim = 10
    cond = 100

    # Build objective
    f, lb, ub = make_objective(dim, cond)

    # Initialize random number generator
    rng = np.random.default_rng(123)

    # Initialize solution
    y, z = init_solution(dim, lb, ub, rng)

    # Print shapes and dtypes
    print(f"y shape: {y.shape}, dtype: {y.dtype}")
    print(f"z shape: {z.shape}, dtype: {z.dtype}")

    # Assert y is float-like and z is int dtype
    assert np.issubdtype(y.dtype, np.floating), f"y should be float-like, got {y.dtype}"
    assert np.issubdtype(z.dtype, np.integer), f"z should be int dtype, got {z.dtype}"

    # Assert bounds on y and z
    assert np.all(y >= lb) and np.all(y <= ub), "y out of bounds"
    assert np.all(z >= np.ceil(lb)) and np.all(z <= np.floor(ub)), "z out of bounds"
    print("Bounds assertions passed")

    # Merge and evaluate
    x = merge_x(y, z)
    f_x = f(x)
    print(f"f(x) = {f_x:.6e}")

    # Perturb only y
    y2 = y + 0.01 * rng.normal(size=y.shape)
    y2_clipped, z2 = clip_yz(y2, z, lb, ub)

    # Merge and evaluate perturbed solution
    x2 = merge_x(y2_clipped, z2)
    f_x2 = f(x2)
    print(f"f(x2) = {f_x2:.6e}")

    # Split back and verify
    ys, zs = split_x(x2, dim)
    print(f"ys shape: {ys.shape}, dtype: {ys.dtype}")
    print(f"zs shape: {zs.shape}, dtype: {zs.dtype}")

    # Verify shapes and dtypes
    assert ys.shape == y2_clipped.shape, "ys shape mismatch"
    assert zs.shape == z2.shape, "zs shape mismatch"
    assert np.issubdtype(ys.dtype, np.floating), f"ys should be float-like, got {ys.dtype}"
    assert np.issubdtype(zs.dtype, np.integer), f"zs should be int dtype, got {zs.dtype}"

    # Verify equality of zs to z2
    assert np.array_equal(zs, z2), "zs does not equal z2"
    print("All assertions passed")


if __name__ == "__main__":
    main()
