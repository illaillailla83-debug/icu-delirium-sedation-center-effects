"""Assemble journal tables (tables.json) from results/*.csv, then render with make_tables_docx.js."""
import json, subprocess, numpy as np, pandas as pd
RES = "./results"
OUT_LAB = {"delirium": "ICU delirium (any)", "prolonged": "Prolonged delirium (≥3 days)", "pharm": "Delirium treated with antipsychotics", "pharm_any": "Any antipsychotic (original definition)"}
MLAB = {"LR": "Logistic regression", "DT": "Decision tree", "RF": "Random forest", "HGB": "HistGradientBoosting", "CatBoost": "CatBoost", "ANN": "Artificial neural network"}
CN = {1: "Center A", 2: "Center B", 3: "Center C"}
f3 = lambda x: f"{x:.3f}"
tables = []

# ---- Table 1 ----
t1 = pd.read_csv(f"{RES}/table1.csv")
tables.append({"title": "Table 1. Baseline characteristics, treatment exposures, and outcomes of the analysis cohort, overall and by center",
               "columns": list(t1.columns), "rows": t1.fillna("").values.tolist(), "widths": [0.30, 0.15, 0.15, 0.15, 0.15, 0.10],
               "notes": ["Data are mean ± standard deviation (variables that were approximately normal by the Shapiro–Wilk test), median (Q1, Q3), n (%), or counts (sex). P values across centers from one-way analysis of variance, the Kruskal–Wallis test, the chi-square test, or Fisher's exact test (Monte Carlo estimate for r × c tables) as appropriate. "
                         "Body mass index was recalculated from recorded height and weight. Injury Severity Score is summarized among trauma admissions only. "
                         
                         "Abbreviations: APACHE II, Acute Physiology and Chronic Health Evaluation II; CAM-ICU, Confusion Assessment Method for the ICU; CRRT, continuous renal replacement therapy; ICU, intensive care unit; mNUTRIC, modified Nutrition Risk in Critically Ill; RASS, Richmond Agitation–Sedation Scale; SOFA, Sequential Organ Failure Assessment."]})

# ---- Table 2 CAM-ICU by center ----
tc = pd.read_csv(f"{RES}/table_center_camicu.csv", index_col=0)
tables.append({"title": "Table 2. Delirium assessment, delirium outcomes, and sedation practice by center",
               "columns": [""] + list(tc.columns), "rows": [[i] + list(map(str, r)) for i, r in zip(tc.index, tc.values)], "widths": [0.40, 0.20, 0.20, 0.20],
               "notes": ["Unassessable days are CAM-ICU records coded as not assessable because of deep sedation (RASS −4 or −5 at the time of assessment). The recorded daily RASS is a single value per day and does not necessarily correspond to the time of CAM-ICU assessment, so days with a recorded RASS ≤ −3 exceed CAM-ICU-unassessable days. Patients with no assessable day during the 14-day assessment window (n = 22) were excluded from the analysis cohort. "
                         "Abbreviations: CAM-ICU, Confusion Assessment Method for the ICU; RASS, Richmond Agitation–Sedation Scale."]})

# ---- Table 3 opioid randomised ----
to = pd.read_csv(f"{RES}/table_opioid_randomised.csv", dtype=str).fillna("")
LAB = {"delirium": "ICU delirium (any)", "prolonged": "Prolonged delirium (≥3 days)", "pharm": "Delirium treated with antipsychotics"}
to["Outcome"] = to["Outcome"].map(lambda x: LAB.get(x, x))
tables.append({"title": "Table 3. Delirium outcomes by randomly allocated opioid (sufentanil vs. fentanyl)",
               "columns": [c.replace("(sufentanil vs fentanyl)", "(sufentanil vs. fentanyl)") for c in to.columns], "rows": to.values.tolist(), "widths": [0.22, 0.14, 0.14, 0.11, 0.09, 0.20, 0.10],
               "notes": ["Crude P values from chi-square tests (binary outcomes) or the Mann–Whitney U test (CAM-ICU-positive days). Mantel–Haenszel (MH) odds ratios are stratified by center. Abbreviations: CAM-ICU, Confusion Assessment Method for the ICU; ICU, intensive care unit; OR, odds ratio; Q1, first quartile; Q3, third quartile."]})

# ---- Table 4 performance ----
perf = pd.read_csv(f"{RES}/performance.csv"); main = perf[perf.variant == "main"]
rows = []
for d, dl in [("A", "Design A: full-stay exposures (28 features)"), ("B", "Design B: day 0–1 exposures (24 features)")]:
    rows.append([dl, "", "", ""])
    for m in ["LR", "DT", "RF", "HGB", "CatBoost", "ANN"]:
        r = [f"   {MLAB[m]}"]
        for o in ["delirium", "prolonged", "pharm"]:
            x = main[(main.design == d) & (main.outcome == o) & (main.model == m)].iloc[0]
            r.append(f"{x.auroc:.3f} ({x.auroc_lo:.3f}–{x.auroc_hi:.3f})\nAUPRC {x.auprc:.3f}")
        rows.append(r)
prev = {o: main[(main.outcome == o)].iloc[0].prevalence for o in ["delirium", "prolonged", "pharm"]}
tables.append({"title": "Table 4. Cross-validated discrimination of machine learning models for the three delirium outcomes (n = 195)",
               "columns": ["Model"] + [f"{OUT_LAB[o]}\n(prevalence {100*prev[o]:.1f}%)" for o in ["delirium", "prolonged", "pharm"]],
               "rows": rows, "widths": [0.34, 0.22, 0.22, 0.22], "boldRows": [0, 7],
               "notes": ["Values are AUROC (bootstrap 95% CI) and AUPRC computed on pooled out-of-fold predictions from 10 × repeated stratified 5-fold cross-validation with prespecified hyperparameters (no test-set-based model selection). "
                         "AUPRC should be compared with the outcome prevalence (the expected value of an uninformative model). Abbreviations: AUPRC, area under the precision–recall curve; AUROC, area under the receiver operating characteristic curve."]})

# ---- Table 5 LOHO ----
lh = pd.read_csv(f"{RES}/loho.csv")
bm = pd.read_csv(f"{RES}/best_models.csv", header=None, skiprows=1)
best = {(r[0], r[1]): r[2] for r in bm.itertuples(index=False)} if bm.shape[1] == 3 else {eval(r[0]): r[1] for r in bm.itertuples(index=False)}
rows = []
for d in ["A", "B"]:
    for o in ["delirium", "prolonged", "pharm"]:
        m = best[(d, o)]
        x = main[(main.design == d) & (main.outcome == o) & (main.model == m)].iloc[0]
        r = [f"{OUT_LAB[o]} — Design {d} ({MLAB[m]})", f"{x.auroc:.3f} ({x.auroc_lo:.3f}–{x.auroc_hi:.3f})"]
        for k in (1, 2, 3):
            z = lh[(lh.design == d) & (lh.outcome == o) & (lh.variant == "main") & (lh.model == m) & (lh.test_center == k)].iloc[0]
            why = f"test events = {int(z.events_test)}" if z.events_test < 5 else f"training events = {int(z.events_train)}"
            r.append(f"Not estimable\n({why})" if np.isnan(z.auroc) else f"{z.auroc:.3f} ({z.auroc_lo:.3f}–{z.auroc_hi:.3f})\n(n = {z.n_test}, events = {z.events_test})")
        rows.append(r)
tables.append({"title": "Table 5. Leave-one-hospital-out validation compared with pooled cross-validation (selected tree-ensemble model per outcome and design)",
               "columns": ["Outcome / design (model)", "Pooled 10 × 5-fold CV AUROC (95% CI)", "Train on B + C,\ntest on Center A", "Train on A + C,\ntest on Center B", "Train on A + B,\ntest on Center C"],
               "rows": rows, "widths": [0.30, 0.18, 0.1733, 0.1733, 0.1734],
               "notes": ["The selected model is the tree-ensemble model (random forest, HistGradientBoosting, or CatBoost) with the highest pooled cross-validated AUROC for each outcome and design. Models were trained on two centers and evaluated on the held-out third center. Prolonged delirium could not be evaluated because 49 of 52 events occurred at Center B, leaving ≤ 3 events for training or testing in every split. Abbreviations: AUROC, area under the receiver operating characteristic curve; CI, confidence interval; CV, cross-validation."]})

# ---- Table 6 sensitivity ----
rows = []
for d in ["A", "B"]:
    for o in ["delirium", "prolonged", "pharm"]:
        for m in ["LR", "RF", "HGB"]:
            r = [f"{OUT_LAB[o]} — Design {d} — {MLAB[m]}"]
            for v in ["main", "no_sedative", "with_center"]:
                x = perf[(perf.design == d) & (perf.outcome == o) & (perf.variant == v) & (perf.model == m)].iloc[0]
                r.append(f"{x.auroc:.3f} ({x.auroc_lo:.3f}–{x.auroc_hi:.3f})")
            rows.append(r)
    for m in ["LR", "RF", "HGB"]:
        x = perf[(perf.design == d) & (perf.outcome == "pharm_any") & (perf.model == m)].iloc[0]
        rows.append([f"{OUT_LAB['pharm_any']} — Design {d} — {MLAB[m]}", f"{x.auroc:.3f} ({x.auroc_lo:.3f}–{x.auroc_hi:.3f})", "", ""])
tables.append({"title": "Table 6. Sensitivity analyses: discrimination without sedative variables, with center indicators, and with the broader antipsychotic outcome (any antipsychotic use)",
               "columns": ["Outcome / design / model", "Main analysis", "Sedative variables removed", "Center indicators added"],
               "rows": rows, "widths": [0.40, 0.20, 0.20, 0.20],
               "notes": ["Values are AUROC (bootstrap 95% CI) from pooled out-of-fold predictions (5 × repeated 5-fold cross-validation for sensitivity analyses; 10 × for the main analysis). "
                         "Sensitivity analyses used logistic regression, random forest, and HistGradientBoosting. 'Any antipsychotic' is the broader outcome (antipsychotic administration regardless of CAM-ICU status; 29 of 103 such patients never had a positive CAM-ICU)."]})

# ---- Table 7 SHAP top 10 ----
sh = pd.read_csv(f"{RES}/shap_top10_all.csv")
for d in ["A", "B"]:
    cols = ["Rank"]; blocks = {}
    for o in ["delirium", "prolonged", "pharm"]:
        s = sh[(sh.design == d) & (sh.outcome == o)].sort_values("mean_abs_shap", ascending=False).head(10)
        fr = lambda v: (f"{v:.1f}" if abs(v - round(v)) > 0.01 else f"{int(round(v))}")
        ri = lambda v: f"{int(np.floor(v + 0.5))}"
        blocks[o] = [f"{r.label}\n|SHAP| {r.mean_abs_shap:.3f}; rank {fr(r.rank_boot_median)} ({ri(r.rank_boot_lo)}–{ri(r.rank_boot_hi)}); top-5 {100*r.p_top5:.0f}%" for r in s.itertuples()]
        cols.append(f"{OUT_LAB[o]}, {MLAB[s.iloc[0].model].lower() if s.iloc[0].model == 'RF' else MLAB[s.iloc[0].model]}")
    rows = [[str(i + 1)] + [blocks[o][i] for o in ["delirium", "prolonged", "pharm"]] for i in range(10)]
    tables.append({"title": f"Table 7{'a' if d=='A' else 'b'}. Ten most influential predictors by SHAP (Design {'A: full-stay exposures' if d=='A' else 'B: day 0–1 exposures'}) with bootstrap rank stability",
                   "columns": cols, "rows": rows, "widths": [0.06, 0.3133, 0.3133, 0.3134],
                   "notes": ["Mean |SHAP| from the selected tree-ensemble model refitted on the full cohort; SHAP values of random forest models are on the probability scale and those of CatBoost and HistGradientBoosting models on the log-odds scale, so magnitudes are not comparable between columns. Rank median (2.5th–97.5th percentile, rounded to whole ranks; a median ending in .5 indicates that the bootstrap median fell between two ranks) and the proportion of bootstrap resamples (B = 50) in which the feature ranked in the top 5 quantify the stability of the importance ranking. Abbreviations: APACHE II, Acute Physiology and Chronic Health Evaluation II; BPS, Behavioral Pain Scale; ICU, intensive care unit; mNUTRIC, modified Nutrition Risk in Critically Ill; RASS, Richmond Agitation–Sedation Scale; SHAP, Shapley additive explanations; SOFA, Sequential Organ Failure Assessment."]})

# ---- Table 8 sedation logistic ----
sl = pd.read_csv(f"{RES}/table_sedation_logistic.csv")
rows = []
for (e, o), g in sl.groupby(["Exposure", "Outcome"], sort=False):
    r = [f"{e} — {OUT_LAB[o]}"]
    for adj in ["crude", "SOFA, age", "SOFA, age, center"]:
        x = g[g.Adjustment == adj].iloc[0]
        r.append("—" if np.isnan(x.OR) or x.CI_hi > 100 else f"{x.OR:.2f} ({x.CI_lo:.2f}–{x.CI_hi:.2f}); " + ("P < 0.001" if x.P < 0.001 else f"P = {x.P:.3f}"))
    rows.append(r)
tables.append({"title": "Table 8. Associations of sedative regimen and early sedation depth with delirium before and after adjustment for center (logistic regression)",
               "columns": ["Exposure — outcome", "Crude OR (95% CI)", "Adjusted for SOFA and age", "Adjusted for SOFA, age, and center"],
               "rows": rows, "widths": [0.40, 0.20, 0.20, 0.20],
               "notes": ["Sedative regimen was derived from the daily infusion records (a drug counted as given if a dose > 0 was recorded on ≥1 day); the regimen variable covers the whole stay and therefore includes days after delirium onset. Only 1 and 2 prolonged-delirium events occurred at Centers A and C, so center-adjusted estimates for prolonged delirium rest almost entirely on Center B. Lower RASS indicates deeper sedation; an OR < 1 per 1-point increase in RASS therefore indicates that deeper sedation is associated with higher delirium risk. Abbreviations: CI, confidence interval; OR, odds ratio; RASS, Richmond Agitation–Sedation Scale; SOFA, Sequential Organ Failure Assessment."]})

import re as _re
def kja_abbr(note):
    m = _re.search(r"Abbreviations: (.+?)\.$", note)
    if not m: return note
    items = [i.strip() for i in m.group(1).split(";")]
    conv = ", ".join(_re.sub(r"^([^,]+), ", r"\1: ", i) for i in items)
    return note[:m.start()] + conv + "."
def minus(v):
    return _re.sub(r"(?<![\w.])-(?=\d)", "−", v) if isinstance(v, str) else v
for t in tables:
    t["notes"] = [kja_abbr(n) for n in t.get("notes", [])]
    t["rows"] = [[minus(v) for v in r] for r in t["rows"]]
json.dump({"tables": tables}, open(f"{RES}/tables.json", "w"), ensure_ascii=False, indent=1)
subprocess.run(["node", "./make_tables_docx.js", f"{RES}/tables.json", "./outputs/Tables.docx"], check=True)
