"""Re-draw SHAP beeswarm panels from saved SHAP values (labels/units updated) without recomputing bootstraps."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, shap, sys
sys.path.insert(0, ".")
from features import LABELS
RES = "./results"; FIG = "./figures"
OUTCOME_LAB = {"delirium": "ICU delirium (any)", "prolonged": "Prolonged delirium (≥3 days)", "pharm": "Treated delirium"}
DESIGN_LAB = {"A": "Design A: full-stay exposures", "B": "Design B: day 0–1 exposures"}
MLAB = {"RF": "random forest", "HGB": "HistGradientBoosting", "CatBoost": "CatBoost"}
for d in ["A", "B"]:
    for o in ["delirium", "prolonged", "pharm"]:
        z = np.load(f"{RES}/shap_values_{d}_{o}.npz", allow_pickle=True)
        imp = pd.read_csv(f"{RES}/shap_importance_{d}_{o}.csv"); model = imp.model.iloc[0]
        X = pd.DataFrame(z["X"], columns=[LABELS.get(c, c) for c in z["cols"]])
        # update labels in the importance csv too
        imp["label"] = [LABELS.get(f, f) for f in imp.feature]; imp.to_csv(f"{RES}/shap_importance_{d}_{o}.csv", index=False)
        plt.figure(figsize=(7.5, 6.5))
        shap.summary_plot(z["sv"], X, max_display=15, show=False, plot_size=None)
        unit = "probability" if model == "RF" else "log-odds"
        plt.title(f"{OUTCOME_LAB[o]} — {MLAB[model]} ({unit} scale)", fontsize=10)
        plt.xlabel(f"SHAP value (impact on model output, {unit})")
        plt.tight_layout(); plt.savefig(f"{FIG}/shap_beeswarm_{d}_{o}.png", dpi=600); plt.close()
        print(d, o, model)
top = pd.concat([pd.read_csv(f"{RES}/shap_importance_{d}_{o}.csv").head(10).assign(design=d, outcome=o) for d in "AB" for o in ["delirium", "prolonged", "pharm"]])
top.to_csv(f"{RES}/shap_top10_all.csv", index=False)
