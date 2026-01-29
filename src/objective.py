"""Objective function factory for mixed-variable ellipsoid problems."""
import numpy as np
import sys
import os

# Add parent directory to path to import existing modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ellipsoidFunctions as Efunc
import MixedVariableObjectiveFunctions as f_mixed


def make_objective(dim: int, cond: float):
    """
    Create an objective function for mixed-variable ellipsoid optimization.
    
    Args:
        dim: Problem dimension
        cond: Conditioning parameter
        
    Returns:
        Tuple (f, lb, ub) where:
            - f: Callable function f(x: np.ndarray) -> float
            - lb: Lower bound (float, -100.0)
            - ub: Upper bound (float, 100.0)
    """
    lb = -100.0
    ub = 100.0
    
    # Setup the objective using MixedVarsEllipsoid
    N = dim // 2
    f_mixed.setC(N)
    H = Efunc.genRotatedHellipse(dim, cond)
    obj = f_mixed.MixedVarsEllipsoid(d=dim, bid=0, ind=N, H=H, c=cond, max_eval=1e6)
    
    def f(x):
        """
        Evaluate the objective function.
        
        Args:
            x: Array-like input of length dim
            
        Returns:
            Objective function value (float)
            
        Raises:
            ValueError: If input shape is incorrect
        """
        x_arr = np.asarray(x)
        
        # Convert to 1D array
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1)
        elif x_arr.ndim > 1:
            x_arr = x_arr.flatten()
        
        # Check dimension
        if len(x_arr) != dim:
            raise ValueError(f"Input dimension mismatch: expected {dim}, got {len(x_arr)}")
        
        # Convert to 2D array for MixedVarsEllipsoid (shape: 1, dim)
        X = x_arr.reshape(1, -1)
        
        # Evaluate and return scalar
        result = obj(X)
        return float(result[0])
    
    return f, lb, ub
