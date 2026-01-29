# Optimization Project

Project structure:
- `src/`: Source code modules
- `scripts/`: Utility and debugging scripts
- `results/`: Output files and results

## Quick validation run

```bash
python scripts/run_all.py --budget 20000 --nruns 30 --pz 0.9
python scripts/summarize_results.py
```

## Full run

```bash
python scripts/run_all.py --budget 1000000 --nruns 30 --pz 0.9
python scripts/summarize_results.py
python scripts/save_typical_histories.py --budget 1000000
```
