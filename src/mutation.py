"""Mutation utilities for mixed-variable optimization."""
import numpy as np


def mutate_y(y, sigma_r, rng):
    """
    Mutate float variables by adding Gaussian noise.
    
    Args:
        y: Float array of shape (dim//2,)
        sigma_r: Standard deviation for Gaussian mutation
        rng: numpy random number generator
        
    Returns:
        Mutated y array (y + sigma_r * noise)
    """
    return y + sigma_r * rng.normal(size=y.shape)


def mutate_z(z, rng, p_z=0.9, k_min=1, k_max=3, step=1):
    """
    Mutate integer variables with probability p_z.
    
    Args:
        z: Integer array of shape (dim//2,)
        rng: numpy random number generator
        p_z: Probability of mutation
        k_min: Minimum number of indices to mutate
        k_max: Maximum number of indices to mutate
        step: Step size for mutation (±step)
        
    Returns:
        Tuple (z2, z_changed) where:
            - z2: Mutated z array (or copy if unchanged)
            - z_changed: Boolean indicating if mutation occurred
    """
    if rng.random() < p_z:
        # Sample k uniformly from [k_min, k_max]
        k = rng.integers(k_min, k_max + 1)
        
        # Choose k distinct indices without replacement
        indices = rng.choice(len(z), size=k, replace=False)
        
        # Create copy and mutate
        z2 = z.copy()
        for idx in indices:
            # Add +step or -step with equal probability
            delta = step if rng.random() < 0.5 else -step
            z2[idx] += delta
        
        return z2, True
    else:
        return z.copy(), False
