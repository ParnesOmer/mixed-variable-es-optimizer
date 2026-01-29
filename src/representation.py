"""Representation utilities for mixed-variable optimization."""
import numpy as np


def split_x(x, dim):
    """
    Split a solution vector into float and integer parts.
    
    Args:
        x: Solution vector of length dim
        dim: Problem dimension (must be even)
        
    Returns:
        Tuple (y, z) where:
            - y: First half as float array
            - z: Second half as integer array
            
    Raises:
        ValueError: If dim is not even or x length doesn't match dim
    """
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")
    
    x_arr = np.asarray(x)
    if len(x_arr) != dim:
        raise ValueError(f"x length {len(x_arr)} does not match dim {dim}")
    
    N = dim // 2
    y = np.array(x_arr[:N], dtype=float)
    z = np.array(x_arr[N:], dtype=int)
    
    return y, z


def merge_x(y, z):
    """
    Merge float and integer parts into a single solution vector.
    
    Args:
        y: Float array (first half)
        z: Integer array (second half)
        
    Returns:
        1D numpy array of length len(y) + len(z) with float dtype
    """
    return np.concatenate([y, z]).astype(float)


def clip_yz(y, z, lb, ub):
    """
    Clip float and integer parts to bounds.
    
    Args:
        y: Float array
        z: Integer array
        lb: Lower bound
        ub: Upper bound
        
    Returns:
        Tuple (y_clipped, z_fixed) where:
            - y_clipped: y clipped to [lb, ub] as float
            - z_fixed: z clipped to [lb, ub], cast to int, then clipped again
    """
    y_clipped = np.clip(y, lb, ub).astype(float)
    
    # Clip z to bounds, cast to int, then clip again to guarantee bounds
    z_clipped = np.clip(z, lb, ub)
    z_int = z_clipped.astype(int)
    z_fixed = np.clip(z_int, lb, ub).astype(int)
    
    return y_clipped, z_fixed


def init_solution(dim, lb, ub, rng):
    """
    Initialize a random solution with float and integer parts.
    
    Args:
        dim: Problem dimension (must be even)
        lb: Lower bound
        ub: Upper bound
        rng: numpy random number generator
        
    Returns:
        Tuple (y, z) where:
            - y: Uniform floats in [lb, ub]
            - z: Uniform integers in [ceil(lb), floor(ub)] inclusive
    """
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")
    
    N = dim // 2
    
    # y: uniform floats in [lb, ub]
    y = rng.uniform(lb, ub, size=N).astype(float)
    
    # z: uniform integers in [ceil(lb), floor(ub)] inclusive
    z_lb = int(np.ceil(lb))
    z_ub = int(np.floor(ub))
    z = rng.integers(z_lb, z_ub + 1, size=N, endpoint=True)
    
    return y, z
