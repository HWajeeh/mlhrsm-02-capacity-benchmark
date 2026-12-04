# mlhrsm-02-capacity-benchmark — Ensemble capacity and contender benchmarking (paper §VI-B, Tables III–IV, Fig. 1)

```bash
pip install -r requirements.txt
cp ../mlhrsm-01-data-parity/data/all.csv.gz data/       # (already included)
for L in surface rootzone; do
  for b in 0 1 2 3 4; do python src/rf_batch.py $L $b; done   # 5×100 trees = RF-500 (nested subsets give the ablation)
  python src/other_models.py $L hgb; python src/other_models.py $L mlp
  # optional if installed: lgbm | xgb | cat
done
python src/benchmark.py     # -> results/{benchmark.json,table_bodies.tex,capacity_ablation.pdf}, predictions/*.npz
```
`cache/` (≈47 MB of per-tree outputs) is git-ignored; `predictions/*.npz` (small) **is committed** and is the hand-off to repo 3.

## Results (frozen station-level Validation split, test NSE)
| Model | Surface | Rootzone |
|---|---|---|
| RF-40 | 0.637 | 0.556 |
| RF-500 | 0.649 | 0.573 |
| HistGBM (LightGBM-style) | 0.629 | 0.546 |
| Tabular-MLP | 0.456 | 0.369 |
| LightGBM / XGBoost / CatBoost | not run | not run |

RF gains saturate by ~100–250 trees (rootzone +0.017 over RF-40; RF-40 subset-to-subset sd = 0.011).

## Deviations — read before citing
- **No internet where this ran:** lightgbm/xgboost/catboost/torch were unavailable. "HistGBM" is scikit-learn `HistGradientBoostingRegressor`; do **not** call it LightGBM. `other_models.py` contains ready (untested) `lgbm`, `xgb`, `cat` branches to run elsewhere; `benchmark.py` picks them up automatically.
- MLP is scikit-learn `MLPRegressor` (256-128-64, 60-epoch cap, hit on surface); its intervals are point ± residual quantiles from held-out *training* stations, not a pinball-loss head.
- QRF = one random training response per leaf per tree (R `quantregForest` style), own implementation.
- No hyperparameter tuning for boosting/MLP. Training times are single-core.
