"""Supplementary_Material.docx: Tables S1-S6 and Figures S1-S2 (docx-js via JSON spec with image entries)."""
import json, subprocess, pandas as pd, numpy as np
RES = "./results"
spec = json.load(open(f"{RES}/tables.json"))["tables"]
# main spec order: 0 T1, 1 T2, 2 T3, 3 T4, 4 T5, 5 T6 sens, 6 T7a SHAP A, 7 T7b SHAP B, 8 T8 sedation
items = []
tri = pd.read_csv("./outputs/tripod_ai.csv")
items.append({"title": "Supplementary Table S1. TRIPOD+AI checklist", "columns": list(tri.columns), "rows": tri.fillna("").values.tolist(),
              "widths": [0.18, 0.06, 0.46, 0.30], "notes": ["Collins GS, et al. TRIPOD+AI statement. BMJ 2024; 385: e078378."]})
ex = pd.read_csv(f"{RES}/table_excluded_vs_analysed.csv")
items.append({"title": "Supplementary Table S2. Characteristics of patients excluded because no CAM-ICU assessment was possible (deep sedation on every recorded day) compared with the analysis cohort",
              "columns": list(ex.columns), "rows": ex.fillna("").values.tolist(), "widths": [0.40, 0.24, 0.24, 0.12],
              "notes": ["Data are mean ± standard deviation, median (Q1, Q3), n (%), or counts (sex). P values from Welch's t-test, the Mann–Whitney U test, the chi-square test, or Fisher's exact test. Abbreviations as in Table 1."]})
t6 = dict(spec[5]); t6["title"] = t6["title"].replace("Table 6.", "Supplementary Table S6.")
t8 = dict(spec[8]); t8["title"] = t8["title"].replace("Table 8.", "Supplementary Table S3.")
t7a = dict(spec[6]); t7a["title"] = t7a["title"].replace("Table 7a.", "Supplementary Table S8.")
t7b = dict(spec[7]); t7b["title"] = t7b["title"].replace("Table 7b.", "Supplementary Table S7.")
# ---- S5 calibration metrics ----
cal = pd.read_csv(f"{RES}/calibration.csv")
OUT_LAB = {"delirium": "ICU delirium (any)", "prolonged": "Prolonged delirium (≥3 days)", "pharm": "Delirium treated with antipsychotics"}
MLAB = {"RF": "Random forest", "HGB": "HistGradientBoosting", "CatBoost": "CatBoost"}
DES = {"A": "Design A: full-stay exposures", "B": "Design B: day 0–1 exposures"}
cal_rows = [[f"{OUT_LAB[r.outcome]} — {DES[r.design]} ({MLAB[r.model]})", f"{r.slope:.2f}", f"{r.citl:.2f}", f"{r.brier:.3f}", f"{r.brier_null:.3f}"] for r in cal.itertuples()]
t_cal = {"title": "Supplementary Table S4. Calibration of the selected tree-ensemble models on pooled out-of-fold predictions",
         "columns": ["Outcome — design (model)", "Calibration slope", "Calibration intercept", "Brier score", "Brier score of a null model"],
         "rows": cal_rows, "widths": [0.44, 0.14, 0.14, 0.14, 0.14],
         "notes": ["Calibration slope and intercept (calibration-in-the-large) were estimated by logistic regression of the observed outcome on the logit of the pooled out-of-fold predicted probability (10 × repeated stratified 5-fold cross-validation, n = 195). A slope < 1 indicates over-fitting (predictions too extreme). The null-model Brier score is that of predicting the outcome prevalence for every patient. ICU: intensive care unit."]}
# ---- S6 LOHO all algorithms ----
lh = pd.read_csv(f"{RES}/loho.csv"); lh = lh[lh.variant == "main"]
MLAB6 = {"LR": "Logistic regression", "DT": "Decision tree", "RF": "Random forest", "HGB": "HistGradientBoosting", "CatBoost": "CatBoost", "ANN": "Artificial neural network"}
l_rows = []
for o in ["delirium", "pharm"]:
    for d in ["A", "B"]:
        for m in ["LR", "DT", "RF", "HGB", "CatBoost", "ANN"]:
            r = [f"{OUT_LAB[o]} — Design {d} — {MLAB6[m]}"]
            for k in (1, 2, 3):
                z = lh[(lh.design == d) & (lh.outcome == o) & (lh.model == m) & (lh.test_center == k)]
                r.append("Not estimable" if len(z) == 0 or np.isnan(z.iloc[0].auroc) else f"{z.iloc[0].auroc:.3f} ({z.iloc[0].auroc_lo:.3f}–{z.iloc[0].auroc_hi:.3f})")
            l_rows.append(r)
t_loho = {"title": "Supplementary Table S5. Leave-one-hospital-out validation of all six algorithms for ICU delirium and treated delirium",
          "columns": ["Outcome — design — model", "Train on B + C, test on Center A", "Train on A + C, test on Center B", "Train on A + B, test on Center C"],
          "rows": l_rows, "widths": [0.40, 0.20, 0.20, 0.20],
          "notes": ["Values are AUROC (bootstrap 95% CI) in the held-out center. Prolonged delirium is omitted because it could not be evaluated in any split (49 of 52 events at Center B). AUROC: area under the receiver operating characteristic curve, CI: confidence interval, ICU: intensive care unit."]}
items += [t8, t_cal, t_loho, t6, t7b, t7a]
items.append({"image": "./figures/FigS1_flow.png", "title": "Supplementary Figure S1. Patient flow",
              "notes": ["Of 217 enrolled patients, 22 had no assessable CAM-ICU day (deep sedation, RASS −4 or −5, on every recorded day) and were excluded; 15 of them died in the ICU. Outcomes were derived from the daily CAM-ICU record of the 195 remaining patients. CAM-ICU: Confusion Assessment Method for the ICU, ICU: intensive care unit, RASS: Richmond Agitation–Sedation Scale."], "width_in": 6.0})
items.append({"image": "./figures/FigS2_SHAP_designA.png", "title": "Supplementary Figure S2. SHAP summary plots for the full-stay exposure models (Design A)",
              "notes": ["Beeswarm plots of SHAP values for the 15 most influential features of the selected model refitted on the full cohort for (A) ICU delirium (random forest), (B) prolonged delirium (CatBoost), and (C) delirium treated with antipsychotics (random forest). SHAP values are on the probability scale for random forest and the log-odds scale for CatBoost. Because full-stay exposures include days after delirium onset, the prominence of vasopressor, propofol, and dexmedetomidine duration partly reflects reverse causation. Bootstrap rank stability is given in Supplementary Table S8. APACHE II: Acute Physiology and Chronic Health Evaluation II, CRRT: continuous renal replacement therapy, ICU: intensive care unit, mNUTRIC: modified Nutrition Risk in Critically Ill, RASS: Richmond Agitation–Sedation Scale, SHAP: Shapley additive explanations, SOFA: Sequential Organ Failure Assessment."], "width_in": 9.0})
import re as _re2
for t in items:
    if "rows" in t: t["rows"] = [[(_re2.sub(r"(?<![\w.])-(?=\d)", "−", v) if isinstance(v, str) else v) for v in r] for r in t["rows"]]
json.dump({"tables": items}, open(f"{RES}/supplement.json", "w"), ensure_ascii=False, indent=1)
subprocess.run(["node", "./make_tables_docx.js", f"{RES}/supplement.json", "./outputs/Supplementary_Material.docx"], check=True)

# ---- JKMS-style numbering ("Supplementary Table 1", "Supplementary Fig. 1") ----
import re as _re
jk = json.loads(_re.sub(r"Supplementary Table S(\d)", r"Supplementary Table \1", json.dumps({"tables": items}, ensure_ascii=False)).replace("Supplementary Figure S", "Supplementary Fig. "))
json.dump(jk, open(f"{RES}/supplement_jkms.json", "w"), ensure_ascii=False, indent=1)
subprocess.run(["node", "./make_tables_docx.js", f"{RES}/supplement_jkms.json", "./outputs/JKMS_Supplementary_Materials.docx"], check=True)
