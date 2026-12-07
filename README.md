# mlhrsm-02-capacity-benchmark

Ensemble capacity ablation (`RF-10` to `RF-500`) and six-family contender benchmarking (`RF-40`, `RF-500`, `LightGBM`, `XGBoost`, `CatBoost`, `Tabular-MLP`) on the station-disjoint CONUS soil moisture split (Paper §VI-B, Tables III–IV, Fig. 1).

## Setup

1. Create and activate the virtual environment, then install dependencies:
   ```text
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   # source .venv/bin/activate   # Linux/macOS
   pip install -r requirements.txt

2. Train Random Forest Batches (5 × 100 trees per layer)
Builds the nested RF-500 forest used for RF-40, RF-500, and the ntree ablation curve:
```
python src/rf_batch.py surface 0
python src/rf_batch.py surface 1
python src/rf_batch.py surface 2
python src/rf_batch.py surface 3
python src/rf_batch.py surface 4

python src/rf_batch.py rootzone 0
python src/rf_batch.py rootzone 1
python src/rf_batch.py rootzone 2
python src/rf_batch.py rootzone 3
python src/rf_batch.py rootzone 4
```

3. Train Gradient Boosting & Neural Contenders
```
python src/other_models.py surface lgbm
python src/other_models.py surface xgb
python src/other_models.py surface cat
python src/other_models.py surface mlp

python src/other_models.py rootzone lgbm
python src/other_models.py rootzone xgb
python src/other_models.py rootzone cat
python src/other_models.py rootzone mlp
```

python src/benchmark.py