"""Additional analyses requested by the KJA reviewers (MS KJA261383). Run after build_dataset.py and
descriptives.py. Everything is written to results/review/.

  A  sedative regimen: CRF categorical field vs daily-record classification, by center      (R3-1)
  B  drug duration summaries with explicit denominators                                      (R3-1)
  C  minimal detectable effect for the randomised opioid comparison                         (R1-5, R1-6)
  D  events per candidate predictor and Riley minimum-sample-size criteria                  (R1-7)
  E  center-specific estimates for early sedation depth + interaction test                  (R3-4)
  F  multiplicity: Holm and Benjamini-Hochberg over all estimates of the exposure table     (R1-2, R3-4)
  G  cumulative sedation exposure vs the day 0-1 measure                                    (R2-2, R2-3)
  H  CAM-ICU ascertainment by center (RASS on assessment days, antipsychotic without CAM+)  (R3-3)
  I  patient-level reconciliation with the primary trial report                             (R3-2)
  K  prespecified hyperparameters                                                           (minor 1)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from features import load, design_A, design_B  # noqa: E402

OUT = "results/review"
os.makedirs(OUT, exist_ok=True)
CN = {1: "Center A", 2: "Center B", 3: "Center C"}
SED = {0: "none", 1: "propofol only", 2: "dexmedetomidine only", 3: "both"}
DAYS = range(15)

a = load()
c = a[a.assessable].copy()
long = pd.read_csv("data/daily_long.csv")


def med(s):
    s = s.dropna()
    return f"{s.median():.1f} ({s.quantile(.25):.1f}, {s.quantile(.75):.1f})" if len(s) else "–"


def save(df, name, index=False):
    df.to_csv(f"{OUT}/{name}.csv", index=index, encoding="utf-8-sig")
    print(f"\n===== {name} =====")
    print(df.to_string(index=index))


# ---------------- A. regimen classification -------------------------------------------------------
rows = []
for pop, d in [("Enrolled (n=217)", a), ("Analysis cohort (n=195)", c)]:
    for k in (1, 2, 3):
        dk = d[d.center == k]
        for src, col in [("CRF categorical field", "sed_type_crf"), ("Daily records", "sed_type")]:
            r = {"Population": pop, "Center": CN[k], "N": len(dk), "Source": src}
            for code, lab in SED.items():
                n = int((dk[col] == code).sum())
                r[lab] = f"{n} ({100 * n / len(dk):.1f})"
            rows.append(r)
        rows[-1]["Reclassified"] = int((dk.sed_type != dk.sed_type_crf).sum())
save(pd.DataFrame(rows).fillna(""), "A_sedative_classification")

# ---------------- B. duration denominators ---------------------------------------------------------
rows = []
for k in (1, 2, 3):
    dk = c[c.center == k]
    for drug, crf, daily in [("Propofol", "propofol_days", "prop_days_daily"), ("Dexmedetomidine", "dex_days", "dex_days_daily")]:
        rec = dk[dk[daily] > 0]
        rows.append({"Center": CN[k], "Drug": drug, "N": len(dk), "Recipients, n (%)": f"{len(rec)} ({100 * len(rec) / len(dk):.1f})",
                     "Days given, all patients (non-recipients = 0)": med(dk[daily]),
                     "Days given, recipients only": med(rec[daily]),
                     "CRF duration field, all patients": med(dk[crf].fillna(0)),
                     "Daily dose on days given, recipients": med(rec[[f"{'prop' if drug == 'Propofol' else 'dex'}_d{d}" for d in DAYS]].where(lambda x: x > 0).stack())})
save(pd.DataFrame(rows), "B_drug_duration_denominators")

# ---------------- C. minimal detectable effect ------------------------------------------------------
n_suf, n_fen = int((c.opioid_type == 1).sum()), int((c.opioid_type == 2).sum())
rows = []
for oname in ["delirium", "prolonged", "pharm"]:
    p0 = c.loc[c.opioid_type == 2, oname].mean()
    for power in (0.8, 0.9):
        h = NormalIndPower().solve_power(nobs1=n_fen, ratio=n_suf / n_fen, alpha=0.05, power=power, alternative="two-sided")
        p_lo = np.sin(np.arcsin(np.sqrt(p0)) - h / 2) ** 2          # detectable reduction
        rows.append({"Outcome": oname, "Fentanyl risk (%)": round(100 * p0, 1), "Power": power,
                     "Detectable sufentanil risk (%)": round(100 * p_lo, 1),
                     "Detectable absolute reduction (pp)": round(100 * (p0 - p_lo), 1),
                     "Detectable OR": round((p_lo / (1 - p_lo)) / (p0 / (1 - p0)), 2)})
save(pd.DataFrame(rows), "C_minimal_detectable_effect")

# ---------------- D. EPV and Riley criteria ----------------------------------------------------------
rows = []
for dname, X in [("A (full stay)", design_A(c)), ("B (day 0-1)", design_B(c))]:
    p = X.shape[1]
    for oname in ["delirium", "prolonged", "pharm"]:
        y = c[oname]; n = len(y); e = int(y.sum()); phi = e / n
        lnl0 = e * np.log(phi) + (n - e) * np.log(1 - phi)
        r2max = 1 - np.exp(2 * lnl0 / n)
        r2 = 0.15 * r2max                                   # conservative anticipated Cox-Snell R2 (Riley 2020)
        n_shrink = p / ((0.9 - 1) * np.log(1 - r2 / 0.9))   # criterion: global shrinkage >= 0.9
        n_int = (1.96 / 0.05) ** 2 * phi * (1 - phi)        # criterion: overall risk within +-0.05
        rows.append({"Design": dname, "Outcome": oname, "N": n, "Events": e, "Non-events": n - e, "Candidate predictors": p,
                     "Events per predictor": round(min(e, n - e) / p, 2), "Max Cox-Snell R2": round(r2max, 3),
                     "Riley N for shrinkage >= 0.9": int(np.ceil(n_shrink)), "Riley N for overall risk +-0.05": int(np.ceil(n_int)),
                     "Available / required": round(n / max(n_shrink, n_int), 2)})
save(pd.DataFrame(rows), "D_events_per_variable")

# ---------------- E. center-specific estimates ------------------------------------------------------
c["deeper"] = -c.rass_mean_d0_1          # per 1-point deeper sedation
c["deep48"] = (c.rass_mean_d0_1 <= -3).astype(int)
rows = []
for expo, lab in [("deeper", "Mean RASS day 0-1, per 1 point deeper"), ("deep48", "Deep sedation day 0-1 (mean RASS <= -3)")]:
    for oname in ["delirium", "prolonged"]:
        for k in (1, 2, 3, 0):
            d = c if k == 0 else c[c.center == k]
            r = {"Exposure": lab, "Outcome": oname, "Center": "Pooled (center-adjusted)" if k == 0 else CN[k],
                 "N": len(d), "Events": int(d[oname].sum())}
            if min(d[oname].sum(), len(d) - d[oname].sum()) < 10:
                r["OR (95% CI)"] = "not estimable (<10 events)"
            else:
                m = smf.logit(f"{oname} ~ {expo} + sofa + age" + (" + C(center)" if k == 0 else ""), d).fit(disp=0, maxiter=200)
                ci = m.conf_int().loc[expo]
                r["OR (95% CI)"] = f"{np.exp(m.params[expo]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})"
                r["P"] = round(m.pvalues[expo], 3)
            rows.append(r)
        m0 = smf.logit(f"{oname} ~ {expo} + sofa + age + C(center)", c).fit(disp=0, maxiter=200)
        try:
            m1 = smf.logit(f"{oname} ~ {expo} * C(center) + sofa + age", c).fit(disp=0, maxiter=500)
            rows.append({"Exposure": lab, "Outcome": oname, "Center": "Exposure x center interaction (LR test)",
                         "P": round(stats.chi2.sf(2 * (m1.llf - m0.llf), 2), 3)})
        except Exception:
            rows.append({"Exposure": lab, "Outcome": oname, "Center": "Exposure x center interaction", "OR (95% CI)": "not estimable"})
save(pd.DataFrame(rows).fillna(""), "E_center_specific_sedation_depth")

# ---------------- F. multiplicity -------------------------------------------------------------------
t = pd.read_csv("results/table_sedation_logistic.csv")
ok = t.P.notna()
t.loc[ok, "P_holm"] = multipletests(t.loc[ok, "P"], method="holm")[1].round(3)
t.loc[ok, "P_BH_FDR"] = multipletests(t.loc[ok, "P"], method="fdr_bh")[1].round(3)
save(t, "F_multiplicity_all_estimates")
adj = t[t.Adjustment == "SOFA, age, center"].copy()
adj["P_holm_within_adjusted"] = multipletests(adj.P, method="holm")[1].round(3)
adj["P_BH_within_adjusted"] = multipletests(adj.P, method="fdr_bh")[1].round(3)
save(adj.drop(columns=["P_holm", "P_BH_FDR"]), "F_multiplicity_center_adjusted_only")

# ---------------- G. cumulative sedation exposure ---------------------------------------------------
R = [f"rass_d{d}" for d in DAYS]
c["deep_prop_all10"] = 10 * (c[R] <= -3).sum(axis=1) / c[R].notna().sum(axis=1)       # per 10 percentage points
c["coma_prop_all10"] = 10 * (c[R] <= -4).sum(axis=1) / c[R].notna().sum(axis=1)
c["deeper_all"] = -c.rass_mean_all
c["deep_days_d0_1"] = (c[["rass_d0", "rass_d1"]] <= -3).sum(axis=1)
rows = []
for expo, lab in [("deeper", "Mean RASS day 0-1, per 1 point deeper (primary; precedes first CAM-ICU)"),
                  ("deep_days_d0_1", "Days with RASS <= -3 on day 0-1, per day"),
                  ("deeper_all", "Mean RASS over all recorded days, per 1 point deeper"),
                  ("deep_prop_all10", "Proportion of recorded days with RASS <= -3, per 10 percentage points"),
                  ("coma_prop_all10", "Proportion of recorded days with RASS -4/-5, per 10 percentage points")]:
    for oname in ["delirium", "prolonged"]:
        for adjf, lab2 in [("", "crude"), (" + sofa + age", "SOFA, age"), (" + sofa + age + C(center)", "SOFA, age, center")]:
            m = smf.logit(f"{oname} ~ {expo}{adjf}", c).fit(disp=0, maxiter=200)
            ci = m.conf_int().loc[expo]
            rows.append({"Exposure": lab, "Outcome": oname, "Adjustment": lab2,
                         "OR (95% CI)": f"{np.exp(m.params[expo]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f})", "P": round(m.pvalues[expo], 3)})
save(pd.DataFrame(rows), "G_cumulative_sedation_exposure")

# ---------------- H. ascertainment by center --------------------------------------------------------
L = long[long.pid.isin(c.pid)]
rows = []
for k in (1, 2, 3):
    lk = L[L.center == k]; dk = c[c.center == k]
    pos, neg, un = lk[lk.cam == 1], lk[lk.cam == 0], lk[lk.cam == 2]
    anti = dk[dk.antipsychotic > 0]
    rows.append({"Center": CN[k], "Patients": len(dk),
                 "CAM-ICU records per patient-day": "1 (single daily code in CRF)",
                 "CAM-positive days": len(pos), "RASS on CAM-positive days, median (Q1, Q3)": med(pos.rass),
                 "CAM-positive days with RASS <= -3, n (%)": f"{int((pos.rass <= -3).sum())} ({100 * (pos.rass <= -3).mean():.1f})" if len(pos) else "–",
                 "CAM-negative days": len(neg), "RASS on CAM-negative days, median (Q1, Q3)": med(neg.rass),
                 "CAM-negative days with RASS <= -3, n (%)": f"{int((neg.rass <= -3).sum())} ({100 * (neg.rass <= -3).mean():.1f})",
                 "Unassessable days": len(un), "Unassessable days with RASS -4/-5, n (%)": f"{int((un.rass <= -4).sum())} ({100 * (un.rass <= -4).mean():.1f})",
                 "Days with RASS -4/-5 coded assessable, n": int(((lk.rass <= -4) & lk.cam.isin([0, 1])).sum()),
                 "Patients given antipsychotics": len(anti),
                 "Antipsychotic without any CAM-positive day, n (%)": f"{int((anti.delirium == 0).sum())} ({100 * (anti.delirium == 0).mean():.1f})"})
save(pd.DataFrame(rows).set_index("Center").T, "H_camicu_ascertainment_by_center", index=True)

# ---------------- I. reconciliation with the primary report -----------------------------------------
a["in_primary_report"] = a.delirium_crf.notna().astype(int)     # CRF investigator-adjudicated field non-missing (n=199)
a["in_present_analysis"] = a.assessable.astype(int)
rec = a[["pid", "center", "opioid_type", "in_primary_report", "in_present_analysis", "cam_days_recorded", "cam_days_assessable",
         "cam_days_unable", "cam_days_positive", "delirium_crf", "delirium_duration_crf", "prolonged_crf", "delirium", "prolonged"]].copy()
rec.insert(2, "arm", rec.pop("opioid_type").map({1: "sufentanil", 2: "fentanyl"}))
rec["center"] = rec.center.map(CN)
both = (rec.in_primary_report == 1) & (rec.in_present_analysis == 1)
rec["discrepancy"] = ""
rec.loc[(rec.in_primary_report == 1) & (rec.in_present_analysis == 0), "discrepancy"] = "in primary report only: no assessable CAM-ICU day; CRF outcome = no delirium"
rec.loc[both & (rec.delirium_crf != rec.delirium), "discrepancy"] += "delirium status differs; "
rec.loc[both & (rec.prolonged_crf != rec.prolonged), "discrepancy"] += "prolonged status differs; "
rec.loc[both & (rec.delirium_duration_crf != rec.cam_days_positive), "discrepancy"] += "CRF duration != CAM-positive days; "
rec = rec.rename(columns={"delirium_crf": "CRF_delirium", "delirium_duration_crf": "CRF_delirium_days", "prolonged_crf": "CRF_prolonged",
                          "delirium": "derived_delirium", "prolonged": "derived_prolonged"})
rec.to_csv(f"{OUT}/I_reconciliation_patient_level.csv", index=False, encoding="utf-8-sig")
print("\n===== I_reconciliation_patient_level (rows with a discrepancy) =====")
print(rec[rec.discrepancy != ""].to_string(index=False))


def by_arm(d, col, label):
    out = []
    for lab, o in [("delirium", col[0]), ("prolonged", col[1])]:
        suf, fen = d[d.opioid_type == 1][o], d[d.opioid_type == 2][o]
        tab = [[suf.sum(), len(suf) - suf.sum()], [fen.sum(), len(fen) - fen.sum()]]
        out.append({"Definition / population": label, "Outcome": lab,
                    "Sufentanil n/N (%)": f"{int(suf.sum())}/{len(suf)} ({100 * suf.mean():.1f})",
                    "Fentanyl n/N (%)": f"{int(fen.sum())}/{len(fen)} ({100 * fen.mean():.1f})",
                    "Chi-square P": round(stats.chi2_contingency(tab, correction=False).pvalue, 3),
                    "Fisher P": round(stats.fisher_exact(tab).pvalue, 3)})
    return out


j = a[a.delirium_crf.notna()].copy(); j["prolonged_crf"] = j.prolonged_crf.fillna(0)
rows = by_arm(j, ("delirium_crf", "prolonged_crf"), "CRF investigator fields, patients with a CRF delirium entry (n=199)")
rows += by_arm(j[j.assessable], ("delirium_crf", "prolonged_crf"), "CRF investigator fields, restricted to the present cohort (n=195)")
rows += by_arm(c, ("delirium", "prolonged"), "Derived from daily CAM-ICU records, present cohort (n=195)")
save(pd.DataFrame(rows), "I_reconciliation_by_arm")

# ---------------- K. hyperparameters ----------------------------------------------------------------
hp = pd.DataFrame([
    ("Logistic regression", "L2 penalty, C = 0.5, max_iter = 5000; features standardised within training folds"),
    ("Decision tree", "max_depth = 4, min_samples_leaf = 10"),
    ("Random forest", "n_estimators = 500, min_samples_leaf = 3, max_features = sqrt"),
    ("Histogram gradient boosting", "max_depth = 3, learning_rate = 0.05, max_iter = 200, l2_regularization = 1.0, min_samples_leaf = 10"),
    ("CatBoost", "iterations = 300, depth = 4, learning_rate = 0.05, l2_leaf_reg = 5"),
    ("Artificial neural network", "hidden layers (32, 16), alpha = 0.1, max_iter = 3000; features standardised within training folds"),
], columns=["Algorithm", "Prespecified hyperparameters (no tuning on outcome data)"])
save(hp, "K_hyperparameters")

# ---------------- L. sensitivity: delirium requiring >=2 CAM-ICU-positive days ---------------------
# The data set holds one CAM-ICU code per patient-day although up to three assessments were made per day.
# Requiring two positive days makes the outcome robust to a single misclassified or rule-dependent day.
c["delirium2"] = (c.cam_days_positive >= 2).astype(int)
_suf = c.opioid_type.value_counts().idxmax()            # sufentanil is the larger arm (110 vs 85)
c["sufentanil"] = (c.opioid_type == _suf).astype(int)
c["dex_any"] = c.sed_type.isin([2, 3]).astype(int)
rows = []
for oname, olab in [("delirium", ">=1 positive day (primary definition)"), ("delirium2", ">=2 positive days (sensitivity)")]:
    r = {"Outcome definition": olab, "Row": "Events / N", "Overall": f"{int(c[oname].sum())}/{len(c)}"}
    for k in (1, 2, 3):
        dk = c[c.center == k]
        r[CN[k]] = f"{int(dk[oname].sum())}/{len(dk)}"
    rows.append(r)
    for expo, lab in [("sufentanil", "Sufentanil vs. fentanyl"), ("deeper", "Mean RASS day 0-1, per 1 point deeper"),
                      ("dex_any", "Dexmedetomidine-containing regimen")]:
        m = smf.logit(f"{oname} ~ {expo} + sofa + age + C(center)", c).fit(disp=0, maxiter=200)
        ci = m.conf_int().loc[expo]
        rows.append({"Outcome definition": olab, "Row": lab + ", center-adjusted OR (95% CI)",
                     "Overall": f"{np.exp(m.params[expo]):.2f} ({np.exp(ci[0]):.2f}–{np.exp(ci[1]):.2f}); P = {m.pvalues[expo]:.3f}"})
save(pd.DataFrame(rows).fillna(""), "L_sensitivity_two_positive_days")
