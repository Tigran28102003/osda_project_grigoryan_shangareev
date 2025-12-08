# OSDA Project (Grigoryan & Shangareev)

Project repo for the OSDA course. Key contents:
- `baseline_improvements.py` — main experiment runner (Titanic), includes lattice algorithms, scaling, concept selection, feature engineering, dense head variants.
- `main.ipynb` — notebook version of the experiments.
- `LICENSE`, `README.md` — project docs.

Dataset: Titanic (OpenML), fixed train/val/test split with `random_state=42`.

How to run CLI experiments:
```bash
python baseline_improvements.py --only baseline_cbo_median
python baseline_improvements.py --only feature_engineered
```
