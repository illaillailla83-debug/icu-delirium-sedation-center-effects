"""SHAP analysis with bootstrap rank stability.

For each design x outcome: best tree-based model by pooled-OOF AUROC (RF / HGB / CatBoost) is refit on the
full analysis cohort; SHAP values computed with TreeExplainer; bootstrap (B=100) refits give the distribution of
each feature's mean|SHAP| rank and the probability of ranking in the top 5.
Outputs: results/shap_importance_{design}_{outcome}.csv, results/shap_values_*.npz, figures/shap_*.png
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, shap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from catboost import CatBoostClassifier
sys.path.insert(0, ".")
from features import load, design_A, design_B, LABELS
from run_models import make_models

SEED = 2026; B = 50
RES = "./results"; FIG = "./figures"
OUTCOME_LAB = {"delirium": "ICU delirium (any)", "prolonged": "Prolonged delirium (≥3 days)",
               "pharm": "Delirium treated with antipsychotics"}
DESIGN_LAB = {"A": "full-stay exposures", "B": "day 0–1 exposures"}

perf = pd.read_csv(f"{RES}/performance.csv")
a = load(); c = a[a.assessable].reset_index(drop=True)
designs = {"A": design_A(c), "B": design_B(c)}
outcomes = {k: c[k].astype(int).values for k in ["delirium", "prolonged", "pharm"]}


def shap_matrix(model_name, X, y, seed):
    m = make_models(seed)[model_name]; m.fit(X, y)
    expl = shap.TreeExplainer(m)
    sv = expl.shap_values(X)
    if isinstance(sv, list):            # RF: list [class0, class1]
        sv = sv[1]
    elif sv.ndim == 3:                  # newer shap: (n, p, 2)
        sv = sv[:, :, 1]
    return np.asarray(sv), m


summary_rows = []
for dname, X in designs.items():
    for oname, y in outcomes.items():
        sub = perf[(perf.design == dname) & (perf.outcome == oname) & (perf.variant == "main") & perf.model.isin(["RF", "HGB", "CatBoost"])]
        best = sub.sort_values("auroc", ascending=False).iloc[0].model
        print(f"design {dname} outcome {oname}: best tree model {best}", flush=True)
        sv, m = shap_matrix(best, X, y, SEED)
        imp = pd.DataFrame({"feature": X.columns, "label": [LABELS.get(f, f) for f in X.columns],
                            "mean_abs_shap": np.abs(sv).mean(axis=0),
                            "mean_shap_signed_high": [np.corrcoef(X[f], sv[:, i])[0, 1] if X[f].std() > 0 else np.nan for i, f in enumerate(X.columns)]})
        imp["rank_full"] = imp.mean_abs_shap.rank(ascending=False).astype(int)
        # bootstrap stability
        rng = np.random.default_rng(SEED); ranks = np.zeros((B, X.shape[1]))
        for b in range(B):
            idx = rng.integers(0, len(y), len(y))
            if len(np.unique(y[idx])) < 2: idx = rng.integers(0, len(y), len(y))
            svb, _ = shap_matrix(best, X.iloc[idx].reset_index(drop=True), y[idx], SEED + b + 1)
            ranks[b] = pd.Series(np.abs(svb).mean(axis=0)).rank(ascending=False).values
        imp["rank_boot_median"] = np.median(ranks, axis=0)
        imp["rank_boot_lo"] = np.percentile(ranks, 2.5, axis=0)
        imp["rank_boot_hi"] = np.percentile(ranks, 97.5, axis=0)
        imp["p_top5"] = (ranks <= 5).mean(axis=0)
        imp["p_top10"] = (ranks <= 10).mean(axis=0)
        imp["model"] = best; imp["design"] = dname; imp["outcome"] = oname
        imp = imp.sort_values("mean_abs_shap", ascending=False)
        imp.to_csv(f"{RES}/shap_importance_{dname}_{oname}.csv", index=False)
        np.savez(f"{RES}/shap_values_{dname}_{oname}.npz", sv=sv, X=X.values, cols=np.array(X.columns))
        summary_rows.append(imp.head(10).assign(design=dname, outcome=oname))
        # beeswarm
        Xl = X.copy(); Xl.columns = [LABELS.get(f, f) for f in X.columns]
        plt.figure(figsize=(7.5, 6.5))
        shap.summary_plot(sv, Xl, max_display=15, show=False, plot_size=None)
        plt.title(f"{OUTCOME_LAB[oname]} — {best}, {DESIGN_LAB[dname]}", fontsize=10)
        plt.tight_layout(); plt.savefig(f"{FIG}/shap_beeswarm_{dname}_{oname}.png", dpi=600); plt.close()
        print(imp.head(10)[["label", "mean_abs_shap", "rank_full", "rank_boot_median", "rank_boot_lo", "rank_boot_hi", "p_top5"]].round(3).to_string(index=False), flush=True)

pd.concat(summary_rows).to_csv(f"{RES}/shap_top10_all.csv", index=False)
print("done")
