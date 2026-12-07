"""Train one 100-tree RF batch (min leaf 10, mtry p/3) + QRF-lite leaf samples. Usage: python src/rf_batch.py {surface|rootzone} {0..4}
Five batches = RF-500; RF-k for k<=500 = first k trees (nested), so one forest gives the whole ntree ablation."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
from sklearn.ensemble import RandomForestRegressor
layer = sys.argv[1]; b = int(sys.argv[2]); NB = 100
os.makedirs(os.path.join(HERE, "..", "cache"), exist_ok=True)
f = os.path.join(HERE, "..", "cache", f"rf_{layer}_{b}.npz")
if os.path.exists(f): sys.exit()
X, y, ids, tr, d = load_layer(layer)
t = time.time()
rf = RandomForestRegressor(n_estimators=NB, min_samples_leaf=10, max_features=1/3, n_jobs=6, random_state=SEED + b).fit(X[tr], y[tr])
ft = time.time() - t
vals = fit_leaf_values(rf, X[tr], y[tr], seed=b)
Xt = X[~tr].values.astype(np.float32)
mean = np.empty((Xt.shape[0], NB), np.float32); samp = np.empty((Xt.shape[0], NB), np.float32)
for k, est in enumerate(rf.estimators_):
    mean[:, k] = est.predict(Xt); samp[:, k] = vals[k][est.apply(Xt)]
np.savez_compressed(f, mean=mean, samp=samp, fit_time=ft)
print(layer, b, "fit", round(ft, 1), "total", round(time.time() - t, 1))
