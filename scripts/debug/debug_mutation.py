"""Debug script to test mutation utilities."""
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
from src.representation import init_solution, clip_yz
from src.mutation import mutate_y, mutate_z


def main():
    """Test mutation behavior."""
    dim = 10
    cond = 100

    # Build objective
    f, lb, ub = make_objective(dim, cond)

    # Initialize random number generator
    rng = np.random.default_rng(123)

    # Initialize solution
    y, z = init_solution(dim, lb, ub, rng)

    # DEBUG ONLY: Override z to be safely away from bounds
    z = rng.integers(-90, 91, size=dim//2, dtype=np.int64)

    # Mutation parameters
    sigma_r = 1.0
    p_z = 0.3
    N = 200

    count_changed = 0
    delta_examples = []

    for i in range(N):
        # Keep a copy of base z
        z_base = z.copy()

        # Mutate
        y2 = mutate_y(y, sigma_r, rng)
        z2, z_changed = mutate_z(z_base, rng, p_z=p_z)

        # Clip
        y2c, z2c = clip_yz(y2, z2, lb, ub)

        if z_changed:
            # Compute delta
            delta = z2c - z_base

            # Assert number of nonzero entries is between 1 and 3
            num_changes = np.count_nonzero(delta)
            assert 1 <= num_changes <= 3, f"Expected 1-3 changes, got {num_changes}"

            # Assert all nonzero deltas are exactly +1 or -1
            nonzero_deltas = delta[delta != 0]
            assert np.all(np.abs(nonzero_deltas) == 1), f"Expected ±1 changes, got {nonzero_deltas}"

            count_changed += 1

            # Store first 3 examples
            if len(delta_examples) < 3:
                delta_examples.append(delta.copy())

    # Print results
    observed_rate = count_changed / N
    print(f"Observed z-change rate = {observed_rate:.3f} (expected ~{p_z})")
    print(f"\nFirst {len(delta_examples)} example deltas when z_changed was True:")
    for i, delta in enumerate(delta_examples, 1):
        print(f"  Example {i}: {delta}")

    # Assert observed rate is reasonably close to p_z
    assert 0.15 <= observed_rate <= 0.45, f"Observed rate {observed_rate:.3f} not in expected range [0.15, 0.45]"

    print("\nAll assertions passed!")


if __name__ == "__main__":
    main()
