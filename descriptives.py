"""Descriptive tables: cohort flow, Table 1 (overall + by center), CAM-ICU assessability by center,
randomised opioid comparison, sedation-depth associations (center-adjusted)."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
sys.path.insert(0, ".")
from features import load

OUT = "./results"
a = load()
c = a[a.assessable].copy()
ex = a[~a.assessable].copy()
CN = {1: "Center A", 2: "Center B", 3: "Center C"}

# ---------------- cohort flow ----------------
flow = {
    "enrolled": len(a),
    "never_assessable_excluded": len(ex),
    "never_assessable_died_icu": int(ex.mort_icu.sum()),
    "analysed": len(c),
    "delirium": int(c.delirium.sum()), "prolonged": int(c.prolonged.sum()), "pharm": int(c.pharm.sum()),
    "antipsychotic_without_delirium": int(((c.delirium == 0) & (c.antipsychotic > 0)).sum()),
}
pd.Series(flow).to_csv(f"{OUT}/cohort_flow.csv")
print(flow)

# ---------------- Table 1 ----------------
def fmt_cont(s):
    return f"{s.mean():.1f} ± {s.std():.1f}"
def fmt_med(s):
    return f"{s.median():.1f} ({s.quantile(.25):.1f}, {s.quantile(.75):.1f})"

def rxc_fisher_mc(tab, n_sim=100_000, seed=2024):
    """Fisher-type exact test for an r x c table by Monte Carlo (Patefield sampling with fixed margins)."""
    from scipy.stats import random_table
    tab = np.asarray(tab)
    rt = random_table(tab.sum(1), tab.sum(0))
    obs = rt.logpmf(tab)
    sims = rt.rvs(size=n_sim, method="patefield", random_state=seed)
    lp = rt.logpmf(sims)
    return (np.sum(lp <= obs + 1e-9) + 1) / (n_sim + 1)

def cat_p(tab):
    tab = np.asarray(tab)
    if tab.shape[0] < 2 or tab.shape[1] < 2 or tab.sum() == 0: return np.nan
    expected = stats.contingency.expected_freq(tab)
    if (expected >= 5).all(): return stats.chi2_contingency(tab, correction=False).pvalue
    if tab.shape == (2, 2): return stats.fisher_exact(tab).pvalue
    return rxc_fisher_mc(tab)

NORMAL = {}
def is_normal(col):
    if col not in NORMAL:
        s = c[col].dropna()
        NORMAL[col] = len(s) >= 8 and stats.shapiro(s).pvalue > 0.05
    return NORMAL[col]
def fmt_bin(s):
    return f"{int(s.sum())} ({100*s.mean():.1f})"

cont = [("Age, years", "age", "mean"), ("Body mass index, kg/m²", "bmi", "mean"),
        ("Charlson Comorbidity Index", "cci", "median"), ("APACHE II", "apache2", "mean"),
        ("SOFA score", "sofa", "mean"), ("mNUTRIC score", "mnutric", "mean"),
        ("Injury Severity Score (trauma only)", "iss", "mean"),
        ("Mechanical ventilation, days", "mv_days", "median"), ("ICU length of stay, days", "icu_los", "median"),
        ("Vasopressor duration, days", "vaso_days", "median"),
        ("Opioid infusion duration, days", "opioid_days", "median"),
        ("Propofol duration, days", "propofol_days", "median"), ("Dexmedetomidine duration, days", "dex_days", "median"),
        ("Mean RASS, day 0–1", "rass_mean_d0_1", "mean"),
        ("CAM-ICU assessable days", "cam_days_assessable", "median"),
        ("CAM-ICU unassessable (deep sedation) days", "cam_days_unable", "median")]
binv = [("Sex, M/F", lambda d: (d.sex == 1)), ("Medical admission", lambda d: d.pt_type == 1),
        ("Postsurgical admission", lambda d: d.pt_type == 2), ("Trauma admission", lambda d: d.pt_type == 3),
        ("Cancer", lambda d: d.cancer == 1), ("CRRT", lambda d: d.crrt == 1), ("Open abdomen", lambda d: d.open_abdomen == 1),
        ("Vasopressor use", lambda d: d.vaso == 1),
        ("Sufentanil (vs. fentanyl)", lambda d: d.opioid_type == 1),
        ("Sedative: propofol only", lambda d: d.sed_type == 1), ("Sedative: dexmedetomidine only", lambda d: d.sed_type == 2),
        ("Sedative: both", lambda d: d.sed_type == 3), ("Sedative: none", lambda d: d.sed_type == 0),
        ("ICU delirium (any)", lambda d: d.delirium == 1), ("Prolonged delirium (≥3 days)", lambda d: d.prolonged == 1),
        ("Delirium treated with antipsychotics", lambda d: d.pharm == 1),
        ("Any antipsychotic", lambda d: d.antipsychotic > 0),
        ("ICU mortality", lambda d: d.mort_icu == 1), ("In-hospital mortality", lambda d: d.mort_hosp == 1)]

def table1(groups):
    rows = []
    for lab, col, kind in cont:
        row = {"Variable": lab}
        kind = "mean" if is_normal(col) else "median"
        for g, d in groups.items():
            s = d[col].dropna()
            row[g] = fmt_cont(s) if kind == "mean" else fmt_med(s)
        arrs = [d[col].dropna() for d in groups.values()]
        if len(groups) == 3:
            p = stats.kruskal(*arrs).pvalue if kind == "median" else stats.f_oneway(*arrs).pvalue
        elif len(groups) == 2:
            p = stats.mannwhitneyu(*arrs).pvalue if kind == "median" else stats.ttest_ind(*arrs, equal_var=False).pvalue
        else:
            p = np.nan
        if not np.isnan(p): row["P"] = f"{p:.3f}" if p >= 0.001 else "<0.001"
        rows.append(row)
    for lab, fn in binv:
        row = {"Variable": lab}
        for g, d in groups.items():
            v = fn(d).astype(int)
            row[g] = f"{int(v.sum())}/{int((1 - v).sum())}" if lab == "Sex, M/F" else fmt_bin(v)
        tab = pd.crosstab(pd.concat([pd.Series([g]*len(d)) for g, d in groups.items()], ignore_index=True),
                          pd.concat([fn(d).astype(int).reset_index(drop=True) for d in groups.values()], ignore_index=True))
        p = cat_p(tab) if len(groups) > 1 else np.nan
        if not np.isnan(p): row["P"] = f"{p:.3f}" if p >= 0.001 else "<0.001"
        rows.append(row)
    return pd.DataFrame(rows)

t1_overall = table1({"Overall (n=195)": c})
t1_center = table1({f"{CN[k]} (n={int((c.center==k).sum())})": c[c.center == k] for k in (1, 2, 3)})
t1 = t1_overall.merge(t1_center, on="Variable")
t1.to_csv(f"{OUT}/table1.csv", index=False)
print(t1.to_string(index=False)); print('NORMAL:', NORMAL)

# excluded vs analysed
t_ex = table1({"Analyzed (n=195)": c, "Never assessable (n=22)": ex})
t_ex.to_csv(f"{OUT}/table_excluded_vs_analysed.csv", index=False)

# ---------------- CAM-ICU assessability by center (patient-day level) ----------------
rows = []
for k in (1, 2, 3):
    d = c[c.center == k]
    rec = d.cam_days_recorded.sum(); un = d.cam_days_unable.sum(); ass = d.cam_days_assessable.sum(); pos = d.cam_days_positive.sum()
    rass = d[[f"rass_d{i}" for i in range(15)]]
    rows.append({"Center": CN[k], "Patients": len(d), "Recorded CAM-ICU days": int(rec),
                 "Unassessable days (%)": f"{int(un)} ({100*un/rec:.1f})", "Assessable days": int(ass),
                 "CAM-ICU-positive days / assessable (%)": f"{int(pos)} ({100*pos/ass:.1f})",
                 "Patients with delirium (%)": fmt_bin(d.delirium), "Prolonged delirium (%)": fmt_bin(d.prolonged),
                 "CAM-ICU-positive days among delirious patients, median (Q1, Q3)": fmt_med(d.loc[d.delirium==1,"cam_days_positive"]),
                 "First CAM-ICU-positive ICU day among delirious patients, median (Q1, Q3)": fmt_med(d.loc[d.delirium==1,"first_pos_day"]),
                 "Days with recorded daily RASS ≤ −3 (%)": f"{100*(rass<=-3).sum().sum()/rass.notna().sum().sum():.1f}",
                 "Days with recorded daily RASS −4 or −5 (%)": f"{100*(rass<=-4).sum().sum()/rass.notna().sum().sum():.1f}",
                 "Mean RASS day 0–1, mean ± standard deviation": fmt_cont(d.rass_mean_d0_1),
                 "Mechanical ventilation days, median (Q1, Q3)": fmt_med(d.mv_days), "Propofol only (%)": f"{100*(d.sed_type==1).mean():.1f}",
                 "Dexmedetomidine-containing (%)": f"{100*d.sed_type.isin([2,3]).mean():.1f}"})
cam_tab = pd.DataFrame(rows).set_index("Center").T
cam_tab.to_csv(f"{OUT}/table_center_camicu.csv")
print(cam_tab.to_string())

# ---------------- randomised opioid comparison ----------------
rows = []
for oname in ["delirium", "prolonged", "pharm"]:
    tab = pd.crosstab(c.opioid_type, c[oname])
    suf = c[c.opioid_type == 1][oname]; fen = c[c.opioid_type == 2][oname]
    chi = stats.chi2_contingency(tab)
    # Mantel-Haenszel across centers
    strata = [pd.crosstab(c.loc[c.center == k, "opioid_type"], c.loc[c.center == k, oname]).reindex(index=[1, 2], columns=[1, 0], fill_value=0).values for k in (1, 2, 3)]
    st = sm.stats.StratifiedTable([s for s in strata])
    rows.append({"Outcome": oname, "Sufentanil n/N (%)": f"{int(suf.sum())}/{len(suf)} ({100*suf.mean():.1f})",
                 "Fentanyl n/N (%)": f"{int(fen.sum())}/{len(fen)} ({100*fen.mean():.1f})",
                 "Risk difference (%)": f"{100*(suf.mean()-fen.mean()):.1f}", "Crude P": f"{chi.pvalue:.3f}",
                 "MH OR (sufentanil vs fentanyl)": f"{st.oddsratio_pooled:.2f} ({st.oddsratio_pooled_confint()[0]:.2f}–{st.oddsratio_pooled_confint()[1]:.2f})",
                 "MH P": f"{st.test_null_odds().pvalue:.3f}"})
# delirium days
suf = c[c.opioid_type == 1]; fen = c[c.opioid_type == 2]
rows.append({"Outcome": "CAM-ICU-positive days, median (Q1, Q3)", "Sufentanil n/N (%)": fmt_med(suf.cam_days_positive),
             "Fentanyl n/N (%)": fmt_med(fen.cam_days_positive), "Risk difference (%)": "",
             "Crude P": f"{stats.mannwhitneyu(suf.cam_days_positive, fen.cam_days_positive).pvalue:.3f}",
             "MH OR (sufentanil vs fentanyl)": "", "MH P": ""})
op = pd.DataFrame(rows); op.to_csv(f"{OUT}/table_opioid_randomised.csv", index=False)
print(op.to_string(index=False))
print("opioid by center:"); print(pd.crosstab(c.center, c.opioid_type))

# ---------------- sedation depth / sedative, center-adjusted logistic ----------------
c["dex_any"] = c.sed_type.isin([2, 3]).astype(int)
c["deep48"] = (c.rass_mean_d0_1 <= -3).astype(int)
rows = []
for f, lab in [("dex_any", "Dexmedetomidine-containing regimen (vs propofol only)"),
               ("rass_mean_d0_1", "Mean RASS day 0–1 (per 1 point)"), ("deep48", "Deep sedation day 0–1 (mean RASS ≤ −3)"),
               ("prop_dose_d0_1", "Propofol dose day 0–1 (per 1 mg/kg/day)"), ("dex_dose_d0_1", "Dexmedetomidine dose day 0–1 (per 1 µg/kg/day)"),
               ("opioid_sufentanil", "Sufentanil vs fentanyl")]:
    c["opioid_sufentanil"] = (c.opioid_type == 1).astype(int)
    for oname in ["delirium", "prolonged"]:
        for adj, lab2 in [("", "crude"), (" + sofa + age", "SOFA, age"), (" + sofa + age + C(center)", "SOFA, age, center")]:
            try:
                m = smf.logit(f"{oname} ~ {f}{adj}", c).fit(disp=0, maxiter=200)
                ci = m.conf_int().loc[f]
                rows.append({"Exposure": lab, "Outcome": oname, "Adjustment": lab2, "OR": round(np.exp(m.params[f]), 2),
                             "CI_lo": round(np.exp(ci[0]), 2), "CI_hi": round(np.exp(ci[1]), 2), "P": round(m.pvalues[f], 3)})
            except Exception as e:
                rows.append({"Exposure": lab, "Outcome": oname, "Adjustment": lab2, "OR": np.nan, "CI_lo": np.nan, "CI_hi": np.nan, "P": np.nan})
sed = pd.DataFrame(rows); sed.to_csv(f"{OUT}/table_sedation_logistic.csv", index=False)
print(sed.to_string(index=False))
