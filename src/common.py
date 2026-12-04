"""Shared data access + metrics. Data file comes from repo 1 (mlhrsm-01-data-parity)."""
import os, time
import numpy as np, pandas as pd

DATA = os.environ.get("MLHRSM_DATA", os.path.join(os.path.dirname(__file__), "..", "data", "all.csv.gz"))
# The 24 numeric + landcover covariates that the mlhrsm package itself feeds to its RF models.
FEATS_NUM = ["Longitude","Latitude","elevation","slope","aspect","hillshade","clay_5","sand_5","bd_5",
             "clay_100","sand_100","bd_100","ssm","susm","vv","vh","angle","LST",
             "LS_B5","LS_B6","LS_B7","LS_B10","LS_NDVI","LS_NDWI"]
LANDCOVERS = sorted(["Developed","Barren","Forest","Shrub","Grassland","Pasture","Crop","Wetland"])
TARGETS = {"surface": "VWC_5", "rootzone": "VWC_100"}
SEED = 42

def load_layer(layer):
    """Complete-case rows for one layer. Split = the `Validation` column (0 train, 1 test), which is by STATION."""
    df = pd.read_csv(DATA)
    y = TARGETS[layer]
    X = df[FEATS_NUM].copy()
    for lc in LANDCOVERS:
        X["lc_" + lc] = (df.landcover == lc).astype(float)
    ok = df[y].notna() & X[FEATS_NUM].notna().all(axis=1)
    d = df.loc[ok].reset_index(drop=True); X = X.loc[ok].reset_index(drop=True)
    tr = (d.Validation == 0).values
    return X, d[y].values, d.ID.values, tr, d

def nse(o, p): return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)
def kge(o, p):
    r = np.corrcoef(o, p)[0, 1]; a = p.std() / o.std(); b = p.mean() / o.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2)
def bias(o, p): return float(np.mean(p - o))
def rmse(o, p): return float(np.sqrt(np.mean((o - p) ** 2)))
def ubrmse(o, p): return float(np.sqrt(np.mean(((p - p.mean()) - (o - o.mean())) ** 2)))
def r2(o, p): return float(np.corrcoef(o, p)[0, 1] ** 2)
def point_metrics(o, p):
    return dict(NSE=float(nse(o, p)), KGE=float(kge(o, p)), BIAS=bias(o, p), RMSE=rmse(o, p), ubRMSE=ubrmse(o, p), R2=r2(o, p))

# QRF-lite: one random training response per leaf per tree (as in R quantregForest)
def fit_leaf_values(rf, Xtr, ytr, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for est in rf.estimators_:
        leaf = est.apply(Xtr.values.astype(np.float32)); n = est.tree_.node_count
        order = rng.permutation(len(leaf)); lv = np.full(n, np.nan)
        lv[leaf[order]] = ytr[order]
        vals.append(lv)
    return vals
