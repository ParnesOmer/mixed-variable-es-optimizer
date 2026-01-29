"""Minimal (1+1)-ES for mixed-variable optimization with 1/5 sigma adaptation."""
import numpy as np

from src.objective import make_objective
from src.representation import init_solution, merge_x, clip_yz
from src.mutation import mutate_y, mutate_z


def run_one(
    dim: int,
    cond: float,
    seed: int,
    budget: int,
    sigma_r: float = 1.0,
    p_z: float = 0.9,
    k_min: int = 1,
    k_max: int = 3,
    step_z: int = 1,
    epoch_len: int | None = None,
    alpha: float = 1.2,
    sigma_min: float = 1e-12,
    sigma_max: float = 1e2,
) -> dict:
    """
    Run a single (1+1)-ES for mixed variables. One evaluation per iteration.
    Sigma_r adapted by 1/5 success rule, counting successes only when z unchanged.
    
    Returns:
        Dict with best_f_final, best_eval, fhistory_best, n_evals, best_x, sigma_r_final, sigma_r_history.
    """
    f, lb, ub = make_objective(dim, cond)
    rng = np.random.default_rng(seed)
    
    if epoch_len is None:
        epoch_len = 10 * (dim // 2)
    
    # Initialize parent
    y, z = init_solution(dim, lb, ub, rng)
    x = merge_x(y, z)
    parent_f = f(x)
    
    best_f = parent_f
    best_eval = 1  # 1-based eval index when best_f was first achieved (initial)
    best_x = x.copy()
    fhistory_best = []
    
    cont_trials = 0
    cont_success = 0
    sigma_r_history: list[tuple[int, float]] = []
    
    for eval_idx in range(budget):
        # Mutate
        y_child = mutate_y(y, sigma_r, rng)
        z_child, z_changed = mutate_z(z, rng, p_z=p_z, k_min=k_min, k_max=k_max, step=step_z)
        
        # Clip and evaluate
        y_child, z_child = clip_yz(y_child, z_child, lb, ub)
        x_child = merge_x(y_child, z_child)
        f_child = f(x_child)
        
        accepted = f_child < parent_f
        
        if accepted:
            y, z = y_child, z_child
            parent_f = f_child
        
        # Update best
        if parent_f < best_f:
            best_f = parent_f
            best_eval = eval_idx + 1
            best_x = merge_x(y, z)
        
        fhistory_best.append(best_f)
        
        # Sigma adaptation: only when z was NOT changed
        if not z_changed:
            cont_trials += 1
            if accepted:
                cont_success += 1
            
            if cont_trials == epoch_len:
                success_rate = cont_success / cont_trials
                if success_rate > 0.2:
                    sigma_r *= alpha
                elif success_rate < 0.2:
                    sigma_r /= alpha
                sigma_r = min(max(sigma_r, sigma_min), sigma_max)
                sigma_r_history.append((eval_idx + 1, sigma_r))
                cont_trials = 0
                cont_success = 0
    
    return {
        "best_f_final": float(best_f),
        "best_eval": int(best_eval),
        "fhistory_best": fhistory_best,
        "n_evals": budget,
        "best_x": best_x,
        "sigma_r_final": float(sigma_r),
        "sigma_r_history": sigma_r_history,
    }
