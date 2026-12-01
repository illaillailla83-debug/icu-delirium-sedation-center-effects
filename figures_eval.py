"""Performance figures from pooled OOF predictions + LOHO results.

Fig 2: ROC curves (design A vs B), 3 outcomes, all models (OOF)
Fig 3: Calibration (best model per design/outcome) + decision curves
Fig 4: LOHO forest plot vs pooled CV
Fig S: CAM-ICU assessability by center
"""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, ".")

RES = "./results"; FIG = "./figures"
perf = pd.read_csv(f"{RES}/performance.csv"); oof = pd.read_csv(f"{RES}/oof_predictions.csv"); lh = pd.read_csv(f"{RES}/loho.csv")
OUT_LAB = {"delirium": "ICU delirium (any)", "prolonged": "Prolonged delirium (≥3 days)", "pharm": "Delirium treated with antipsychotics"}
DES_LAB = {"A": "Design A: full-stay exposures", "B": "Design B: day 0–1 exposures"}
MODELS = ["LR", "DT", "RF", "HGB", "CatBoost", "ANN"]
MLAB = {"LR": "Logistic regression", "DT": "Decision tree", "RF": "Random forest", "HGB": "HistGradientBoosting", "CatBoost": "CatBoost", "ANN": "ANN"}
COL = {"LR": "#444444", "DT": "#999999", "RF": "#1f77b4", "HGB": "#d62728", "CatBoost": "#2ca02c", "ANN": "#9467bd"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# ---------------- Fig 2: ROC ----------------
fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
for i, d in enumerate(["A", "B"]):
    for j, o in enumerate(["delirium", "prolonged", "pharm"]):
        ax = axes[i, j]; y = oof[f"y_{o}"].values
        for m in MODELS:
            p = oof[f"{d}_{o}_{m}"].values; fpr, tpr, _ = roc_curve(y, p)
            r = perf[(perf.design == d) & (perf.outcome == o) & (perf.variant == "main") & (perf.model == m)].iloc[0]
            ax.plot(fpr, tpr, color=COL[m], lw=1.4, label=f"{MLAB[m]} {r.auroc:.2f} ({r.auroc_lo:.2f}–{r.auroc_hi:.2f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{'ABCDEF'[i*3+j]}. {OUT_LAB[o]}\n{DES_LAB[d]}", fontsize=9, loc="left")
        ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity"); ax.legend(fontsize=6.3, loc="lower right", frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/Fig2_ROC.png", dpi=600); plt.close()

# ---------------- best model per design/outcome ----------------
best = {}
for d in ["A", "B"]:
    for o in ["delirium", "prolonged", "pharm"]:
        sub = perf[(perf.design == d) & (perf.outcome == o) & (perf.variant == "main") & perf.model.isin(["RF", "HGB", "CatBoost"])]
        best[(d, o)] = sub.sort_values("auroc", ascending=False).iloc[0].model
pd.Series(best).to_csv(f"{RES}/best_models.csv")

# ---------------- Fig 3: calibration + DCA ----------------
def calib_stats(y, p):
    eps = 1e-6; lp = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y)
    slope = lr.coef_[0][0]; inter = LogisticRegression(C=1e6, max_iter=1000, fit_intercept=True).fit(np.zeros((len(y), 1)), y, sample_weight=None)
    # calibration-in-the-large: intercept with slope fixed at 1
    from scipy.optimize import minimize_scalar
    f = lambda b: -np.sum(y * np.log(1 / (1 + np.exp(-(lp + b)))) + (1 - y) * np.log(1 - 1 / (1 + np.exp(-(lp + b)))))
    citl = minimize_scalar(f).x
    return slope, citl

def net_benefit(y, p, thr):
    pred = p >= thr; tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); n = len(y)
    return tp / n - fp / n * thr / (1 - thr)

cal_rows = []
fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
thr = np.linspace(0.05, 0.80, 76)
for j, o in enumerate(["delirium", "prolonged", "pharm"]):
    y = oof[f"y_{o}"].values; prev = y.mean()
    ax = axes[0, j]; ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    for d, col in [("A", "#1f77b4"), ("B", "#d62728")]:
        m = best[(d, o)]; p = oof[f"{d}_{o}_{m}"].values
        bins = pd.qcut(p, 5, duplicates="drop"); g = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        se = np.sqrt(g.y * (1 - g.y) / g.n)
        ax.errorbar(g.p, g.y, yerr=1.96 * se, fmt="o-", color=col, ms=4, lw=1.2, capsize=2, label=f"Design {d} ({MLAB[m]})")
        slope, citl = calib_stats(y, p)
        from sklearn.metrics import brier_score_loss
        cal_rows.append(dict(design=d, outcome=o, model=m, slope=slope, citl=citl, brier=brier_score_loss(y, p), brier_null=prev * (1 - prev)))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Predicted probability"); ax.set_ylabel("Observed proportion")
    ax.set_title(f"{'ABC'[j]}. {OUT_LAB[o]}\nCalibration", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax = axes[1, j]
    ax.plot(thr, [prev - (1 - prev) * t / (1 - t) for t in thr], color="grey", lw=1, label="Treat all")
    ax.axhline(0, color="k", lw=0.8, label="Treat none")
    for d, col in [("A", "#1f77b4"), ("B", "#d62728")]:
        m = best[(d, o)]; p = oof[f"{d}_{o}_{m}"].values
        ax.plot(thr, [net_benefit(y, p, t) for t in thr], color=col, lw=1.4, label=f"Design {d} ({MLAB[m]})")
    ax.set_ylim(-0.05, max(prev, 0.3) + 0.05); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
    ax.set_title(f"{'DEF'[j]}. {OUT_LAB[o]}\nDecision curve", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(f"{FIG}/Fig3_calibration_DCA.png", dpi=600); plt.close()
pd.DataFrame(cal_rows).to_csv(f"{RES}/calibration.csv", index=False)
print(pd.DataFrame(cal_rows).round(3).to_string(index=False))

# ---------------- Fig 4: LOHO forest ----------------
CN = {1: "Center A", 2: "Center B", 3: "Center C"}
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
for i, d in enumerate(["A", "B"]):
    ax = axes[i]; ypos = 0; ticks = []; labels = []
    for o in ["delirium", "prolonged", "pharm"]:
        m = best[(d, o)]
        pr = perf[(perf.design == d) & (perf.outcome == o) & (perf.variant == "main") & (perf.model == m)].iloc[0]
        ax.errorbar(pr.auroc, ypos, xerr=[[pr.auroc - pr.auroc_lo], [pr.auroc_hi - pr.auroc]], fmt="s", color="k", ms=6, capsize=3)
        ax.text(0.11, ypos, MLAB[m], va="center", ha="left", fontsize=7, color="k")
        ticks.append(ypos); labels.append(f"{OUT_LAB[o]}\nPooled 10 × 5-fold CV"); ypos -= 1
        for k in (1, 2, 3):
            r = lh[(lh.design == d) & (lh.outcome == o) & (lh.variant == "main") & (lh.model == m) & (lh.test_center == k)].iloc[0]
            if np.isnan(r.auroc):
                why = f"test events = {r.events_test}" if r.events_test < 5 else f"training events = {r.events_train}"
                ax.text(0.6, ypos, f"not estimable ({why})", va="center", ha="center", fontsize=7.5, color="grey")
            else:
                ax.errorbar(r.auroc, ypos, xerr=[[r.auroc - r.auroc_lo], [r.auroc_hi - r.auroc]], fmt="o", color="#d62728", ms=5, capsize=3)
            ticks.append(ypos); labels.append(f"   Test on {CN[k]} (n={r.n_test}, events={r.events_test})"); ypos -= 1
        ypos -= 0.6
    ax.axvline(0.5, color="grey", ls=":", lw=0.9); ax.set_xlim(0.1, 1.0); ax.set_ylim(ypos + 0.3, 0.7); ax.set_xlabel("AUROC (95% CI)")
    ax.set_title(f"{'AB'[i]}. {DES_LAB[d]}", fontsize=9, loc="left")
    if i == 0: ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7.5)
plt.tight_layout(); plt.savefig(f"{FIG}/Fig4_LOHO.png", dpi=600); plt.close()

# ---------------- Fig 1: center CAM-ICU ----------------
from features import load
a = load(); c = a[a.assessable]
fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
cent = [1, 2, 3]
dat = pd.DataFrame({"Delirium (any)": [100 * c[c.center == k].delirium.mean() for k in cent],
                    "Prolonged delirium": [100 * c[c.center == k].prolonged.mean() for k in cent],
                    "Treated delirium": [100 * c[c.center == k].pharm.mean() for k in cent]}, index=[CN[k] for k in cent])
dat.plot.bar(ax=axes[0], color=["#1f77b4", "#d62728", "#2ca02c"], width=0.75, rot=0); axes[0].set_ylabel("% of patients"); axes[0].set_title("A. Outcome prevalence by center", loc="left", fontsize=9); axes[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
days = pd.DataFrame({"CAM-ICU positive": [c[c.center == k].cam_days_positive.sum() for k in cent],
                     "CAM-ICU negative": [c[c.center == k].cam_days_assessable.sum() - c[c.center == k].cam_days_positive.sum() for k in cent],
                     "Unassessable (deep sedation)": [c[c.center == k].cam_days_unable.sum() for k in cent]}, index=[CN[k] for k in cent])
(100 * days.div(days.sum(axis=1), axis=0)).plot.bar(ax=axes[1], stacked=True, color=["#d62728", "#aec7e8", "#bbbbbb"], width=0.75, rot=0)
axes[1].set_ylabel("% of recorded patient-days"); axes[1].set_title("B. Daily CAM-ICU status by center", loc="left", fontsize=9); axes[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
sed = pd.DataFrame({"Propofol only": [100 * (c[c.center == k].sed_type == 1).mean() for k in cent],
                    "Dexmedetomidine only": [100 * (c[c.center == k].sed_type == 2).mean() for k in cent],
                    "Both": [100 * (c[c.center == k].sed_type == 3).mean() for k in cent],
                    "None": [100 * (c[c.center == k].sed_type == 0).mean() for k in cent]}, index=[CN[k] for k in cent])
sed.plot.bar(ax=axes[2], stacked=True, color=["#ff7f0e", "#17becf", "#8c564b", "#dddddd"], width=0.75, rot=0)
axes[2].set_ylabel("% of patients"); axes[2].set_title("C. Sedative regimen by center", loc="left", fontsize=9); axes[2].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
plt.tight_layout(); plt.savefig(f"{FIG}/Fig1_center_heterogeneity.png", dpi=600); plt.close()
print("figures done; best models:", best)
