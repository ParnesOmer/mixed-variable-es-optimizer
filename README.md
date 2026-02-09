# Mixed-Variable (1+1)-ES on Rotated Ellipsoid
Student: Omer Parnes 207688995
Course: Introduction to Computational Intelligence
Assignment: Mixed-Variable Optimization using (1+1)-ES

How to run:
1. Open a terminal in the project directory.
2. Run:
   python scripts/run_all.py
   or even To specify variables for your selections you can Run:
   python scripts/run_all.py --budget 1000000 --nruns 30 --pz 0.9 
3. Results will be saved to:
   - results/results.csv (final metrics)
   - results/plots (typical run plots)

General notes:
The algorithm implements a (1+1)-Evolution Strategy for mixed-variable optimization.
Continuous variables are mutated using Gaussian noise with adaptive sigma.
Discrete variables are mutated using ±1 steps with probability p_z.
Full experimental details and analysis are described in the attached report.

##1) Overview

This repository implements a **(1+1)-ES for mixed variables** applied to **mixed-variable optimization on rotated ellipsoid instances**. The objective combines continuous and integer variables; the algorithm uses a single-parent, single-offspring evolution strategy with Gaussian mutation on the continuous part and discrete ±1 mutation on the integer part, plus sigma adaptation.

##2) Problem setup

- **Variables**: Each solution has two halves of length `dim/2`:
  - **y**: continuous (float)
  - **z**: integer  
  `dim` must be even.
- **Search bounds**: `[-100, 100]` for all variables (y and z).
- **Instances**: 9 combinations of dimension and conditioning:
  - **D** ∈ {10, 30, 80}
  - **cond** ∈ {1, 100, 10000}

##3) Algorithm description (match code)

- **Representation**: Solution vector **x** = [y; z]. Split: first half → y (float), second half → z (int). Merge: concatenate y and z.
- **Initialization**:
  - **y**: uniform float in [lb, ub].
  - **z**: uniform integer in [ceil(lb), floor(ub)].
- **Mutation**:
  - **y**: add Gaussian noise with step size σ_r (same for all continuous components).
  - **z**: with probability **p_z**, mutate **k** indices (k ∈ [1, 3]) by ±1; otherwise z unchanged.
- **Feasibility**: After mutation, **clip_yz** clips y and z to [lb, ub]; z is cast to int.
- **Selection**: Accept offspring only if **strictly better** (f_child < f_parent).
- **Best-so-far**: **fhistory_best** records the best objective value after each evaluation; it is monotone non-increasing.
- **Sigma adaptation (1/5 rule)**:
  - Applied only on **continuous-only trials** (when z was not changed).
  - Every **epoch_len** such trials: if success rate > 1/5 then σ_r × α; if < 1/5 then σ_r / α. Clamped to [σ_min, σ_max].
  - **epoch_len** default: 10×(dim/2). **α** (alpha) is the adaptation factor (default 1.2).
- **Baseline parameter**: **p_z = 0.9** (chosen from diagnostic experiments; high p_z is important for mixed-variable search).

##4) Repository structure

- **src/** — core implementation:
  - **objective.py**: Builds mixed-variable ellipsoid objective (f, lb, ub) per (dim, cond).
  - **representation.py**: split_x, merge_x, clip_yz, init_solution.
  - **mutation.py**: mutate_y (Gaussian), mutate_z (discrete ±1 with p_z, k ∈ [1,3]).
  - **es_mixed.py**: (1+1)-ES loop, sigma adaptation, returns best_f_final, fhistory_best, etc.
- **scripts/** — runners (invoke from repo root):
  - **run_all.py**: Run ES on all 9 instances, multiple seeds; writes CSV.
  - **summarize_results.py**: Summarize CSV by (dim, cond); reports median, typical seed.
  - **save_typical_histories.py**: Re-run typical seed per instance; save fhistory_best to JSON.
  - **plot_typical_histories.py**: Read JSON and plot convergence curves (one PNG per instance).
  - **_script_utils.py**: ensure_src_on_path() for imports.
- **scripts/debug/**: Optional debug scripts (e.g. debug_objective, debug_representation, debug_mutation, debug_one_run, debug_five_seeds); not needed for grading.
- **results/**: Generated output (gitignored): CSV, JSON, plots.

##5) How to run

All commands from the **repository root**.

**Quick validation (small budget):**
```bash
python scripts/run_all.py --budget 20000 --nruns 30 --pz 0.9
python scripts/summarize_results.py
```

**Full experiment (for report):**
```bash
python scripts/run_all.py --budget 1000000 --nruns 30 --pz 0.9
python scripts/summarize_results.py
```

**Typical-run histories and plots:**
```bash
python scripts/save_typical_histories.py --budget 1000000
python scripts/plot_typical_histories.py
```

##6) Output files

- **results/results.csv**: Per-seed final metrics (dim, cond, seed, budget, best_f_final, best_eval, sigma_r_final, sigma_updates, restarts_used, etc.).
- **results/typical_histories.json**: fhistory_best for the typical seed per (dim, cond), produced by save_typical_histories.py.
- **results/plots/*.png**: One convergence plot per instance (`typical_dim{dim}_cond{cond}.png`), produced by plot_typical_histories.py.

##7) Notes / Design decisions

- **High p_z (e.g. 0.9)**: Integer variables need frequent mutation to explore; low p_z leaves z almost fixed and underuses the mixed-variable structure.
- **Typical histories only**: We store one run (the typical seed) per instance in JSON and plot those curves; this is space-efficient and sufficient for report figures.
