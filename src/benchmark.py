"""Tables III/IV (point accuracy), Figure 1 (ntree ablation), and export of test-set predictions for repo 3."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.join(HERE, ".."); CACHE = os.path.join(ROOT, "cache")
ABL = [10, 40, 100, 250, 500]
MODELS = {"rf40": "RF-40 (Baseline)", "rf500": "RF-500 (Uncapped)", "lgbm": "LightGBM", "xgb": "XGBoost", "cat": "CatBoost", "mlp": "Tabular-MLP"}
R = {}; os.makedirs(os.path.join(ROOT, "predictions"), exist_ok=True); os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
for L in ["surface", "rootzone"]:
    X, y, ids, tr, d = load_layer(L); yt = y[~tr]; it = ids[~tr]
    B = [np.load(os.path.join(CACHE, f"rf_{L}_{b}.npz")) for b in range(5)]
    mean = np.hstack([b["mean"] for b in B]); samp = np.hstack([b["samp"] for b in B]); ft = float(sum(b["fit_time"] for b in B))
    def rf(k):
        q = np.nanquantile(samp[:, :k], [0.05, 0.5, 0.95], axis=1)
        return mean[:, :k].mean(1), q[0], q[2]
    preds = {}
    for key, k in [("rf40", 40), ("rf500", 500)]:
        p, lo, hi = rf(k); preds[key] = dict(pt=p, lo=lo, hi=hi, time=ft * k / 500)
    for key in ["mlp", "lgbm", "xgb", "cat"]:
        f = os.path.join(CACHE, f"{key}_{L}.npz")
        if os.path.exists(f):
            z = np.load(f); preds[key] = dict(pt=z["pt"], lo=z["lo"], hi=z["hi"], time=float(z["fit_time"]))
    R[L] = {"n_train": int(tr.sum()), "n_test": int((~tr).sum()), "models": {}}
    for key, v in preds.items():
        R[L]["models"][MODELS[key]] = dict(**point_metrics(yt, v["pt"]), time=v["time"])
    R[L]["ablation_nse"] = {str(k): float(nse(yt, rf(k)[0])) for k in ABL}
    sub = [nse(yt, mean[:, i * 40:(i + 1) * 40].mean(1)) for i in range(12)]
    R[L]["rf40_subset_nse"] = dict(mean=float(np.mean(sub)), sd=float(np.std(sub)), min=float(min(sub)), max=float(max(sub)))
    # predictions handed to repo 3 (small, committed)
    out = {"y": yt, "id": it}
    for key, v in preds.items():
        for part in ("pt", "lo", "hi"): out[f"{key}__{part}"] = v[part].astype(np.float32)
        out[f"{key}__time"] = np.array(v["time"])
    np.savez_compressed(os.path.join(ROOT, "predictions", f"{L}.npz"), **out)
json.dump(R, open(os.path.join(ROOT, "results", "benchmark.json"), "w"), indent=1)
# LaTeX table bodies
f3 = lambda v, d=3: f"{v:.{d}f}"
with open(os.path.join(ROOT, "results", "table_bodies.tex"), "w") as fh:
    for L, lab in [("surface", "III"), ("rootzone", "IV")]:
        fh.write(f"% Table {lab} body\n")
        for key, name in MODELS.items():
            m = R[L]["models"].get(name)
            fh.write(f"{name} & " + (" & ".join([f3(m["NSE"]), f3(m["KGE"]), f3(m["ubRMSE"], 4), f3(m["time"], 1)]) if m else "-- & -- & -- & --") + " \\\\\n")
# Figure 1
fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.05))
for a, L, t in zip(ax, ["surface", "rootzone"], ["Surface (0–5 cm)", "Rootzone (0–100 cm)"]):
    a.plot(ABL, [R[L]["ablation_nse"][str(k)] for k in ABL], "o-", markersize=4, c="#1f77b4", label="RF (mean)")
    for nm, c, ls in [(MODELS["lgbm"], "#d62728", "--"), (MODELS["xgb"], "#ff7f0e", "-."), (MODELS["cat"], "#9467bd", "--"), (MODELS["mlp"], "#2ca02c", ":")]:
        if nm in R[L]["models"]: a.axhline(R[L]["models"][nm]["NSE"], c=c, ls=ls, label=nm.split(" ")[0])
    a.set_xscale("log"); a.set_xticks(ABL); a.set_xticklabels(ABL); a.set_xlabel("ntree", fontsize=8); a.set_title(t, fontsize=8.5); a.tick_params(labelsize=7); a.grid(alpha=.3)
ax[0].set_ylabel("Test NSE", fontsize=8)
handles, labels = ax[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.15), ncol=3, fontsize=7, frameon=False)
plt.tight_layout(pad=0.4)
plt.savefig(os.path.join(ROOT, "results", "capacity_ablation.pdf"), bbox_inches="tight")
plt.savefig(os.path.join(ROOT, "results", "capacity_ablation.png"), dpi=150, bbox_inches="tight")