"""Feature construction for the two exposure designs.

Design A ("full-stay"): the 28 original features, exposures summarised over the entire ICU stay.
Design B ("48-h anchored"): baseline + exposures measured on ICU Day 0-1 only (before the first CAM-ICU assessment).
"""
import numpy as np
import pandas as pd

DATA = "./data/analysis.csv"


def load():
    a = pd.read_csv(DATA).copy()
    import warnings; warnings.filterwarnings("ignore")
    # ---- BMI recomputed from height/weight with unit normalisation ----
    h = a["height_cm"].astype(float)
    h_m = np.where(h < 3, h, np.where(h < 30, h / 10, h / 100))
    a["bmi"] = a["weight_kg"] / h_m ** 2
    # ---- analysis cohort: at least one assessable CAM-ICU day ----
    a["assessable"] = a["cam_days_assessable"] > 0
    # ---- outcomes (daily-record derived) ----
    a["pharm"] = ((a["delirium"] == 1) & (a["antipsychotic"] > 0)).astype(float)
    a.loc[a["delirium"].isna(), "pharm"] = np.nan
    a["pharm_any"] = (a["antipsychotic"] > 0).astype(float)          # original definition (sensitivity)
    # sedative exposure on day 0-1
    a["prop_given_d0_1"] = (a[["prop_d0", "prop_d1"]].fillna(0).sum(axis=1) > 0).astype(int)
    a["dex_given_d0_1"] = (a[["dex_d0", "dex_d1"]].fillna(0).sum(axis=1) > 0).astype(int)
    return a


BASE = ["age", "sex_female", "bmi", "pt_medical", "pt_postsurgical", "pt_trauma", "cci", "cancer",
        "apache2", "iss", "sofa", "open_abdomen", "mnutric"]


def _baseline(a):
    X = pd.DataFrame(index=a.index)
    X["age"] = a["age"]
    X["sex_female"] = (a["sex"] == 2).astype(int)
    X["bmi"] = a["bmi"]
    X["pt_medical"] = (a["pt_type"] == 1).astype(int)
    X["pt_postsurgical"] = (a["pt_type"] == 2).astype(int)
    X["pt_trauma"] = (a["pt_type"] == 3).astype(int)
    X["cci"] = a["cci"]
    X["cancer"] = a["cancer"]
    X["apache2"] = a["apache2"]
    X["iss"] = a["iss"].fillna(0)
    X["sofa"] = a["sofa"]
    X["open_abdomen"] = a["open_abdomen"]
    X["mnutric"] = a["mnutric"]
    return X


def design_A(a):
    """28 features, full-stay exposures (replicates the original feature set)."""
    X = _baseline(a)
    X["crrt"] = a["crrt"]
    X["vaso"] = a["vaso"]
    X["vaso_days"] = a["vaso_days"]
    X["sed_none"] = (a["sed_type"] == 0).astype(int)
    X["sed_propofol"] = (a["sed_type"] == 1).astype(int)
    X["sed_dex"] = (a["sed_type"] == 2).astype(int)
    X["sed_both"] = (a["sed_type"] == 3).astype(int)
    X["propofol_dose"] = a["propofol_mean_dose"].fillna(0)
    X["propofol_days"] = a["propofol_days"].fillna(0)
    X["dex_dose"] = a["dex_mean_dose"].fillna(0)
    X["dex_days"] = a["dex_days"].fillna(0)
    X["opioid_sufentanil"] = (a["opioid_type"] == 1).astype(int)
    X["fentanyl_dose"] = np.where(a["opioid_type"] == 2, a["opioid_mean_dose"], 0)
    X["sufentanil_dose"] = np.where(a["opioid_type"] == 1, a["opioid_mean_dose"], 0)
    X["opioid_days"] = a["opioid_days"]
    assert X.shape[1] == 28, X.shape[1]
    return X


def design_B(a):
    """Baseline + Day 0-1 exposures only (measured before the first CAM-ICU assessment on Day 2)."""
    X = _baseline(a)
    X["opioid_sufentanil"] = (a["opioid_type"] == 1).astype(int)
    X["fentanyl_dose_48h"] = np.where(a["opioid_type"] == 2, a["opioid_dose_d0_1"], 0)
    X["sufentanil_dose_48h"] = np.where(a["opioid_type"] == 1, a["opioid_dose_d0_1"], 0)
    X["rescue_bolus_48h"] = a["bolus_d0_1"].fillna(0)
    X["propofol_given_48h"] = a["prop_given_d0_1"]
    X["propofol_dose_48h"] = a["prop_dose_d0_1"].fillna(0)
    X["dex_given_48h"] = a["dex_given_d0_1"]
    X["dex_dose_48h"] = a["dex_dose_d0_1"].fillna(0)
    X["rass_mean_48h"] = a["rass_mean_d0_1"]
    X["rass_min_48h"] = a["rass_min_d0_1"]
    X["bps_mean_48h"] = a["bps_mean_d0_1"]
    return X


LABELS = {
    "age": "Age", "sex_female": "Female sex", "bmi": "Body mass index",
    "pt_medical": "Medical admission", "pt_postsurgical": "Postsurgical admission", "pt_trauma": "Trauma admission",
    "cci": "Charlson Comorbidity Index", "cancer": "Cancer", "apache2": "APACHE II", "iss": "Injury Severity Score",
    "sofa": "SOFA score", "open_abdomen": "Open abdomen", "mnutric": "mNUTRIC score", "crrt": "CRRT",
    "vaso": "Vasopressor use", "vaso_days": "Vasopressor duration (days)",
    "sed_none": "No sedative", "sed_propofol": "Propofol only", "sed_dex": "Dexmedetomidine only",
    "sed_both": "Propofol + dexmedetomidine",
    "propofol_dose": "Propofol dose (mg/kg/day)", "propofol_days": "Propofol duration (days)",
    "dex_dose": "Dexmedetomidine dose (µg/kg/day)", "dex_days": "Dexmedetomidine duration (days)",
    "opioid_sufentanil": "Sufentanil (vs fentanyl)", "fentanyl_dose": "Fentanyl dose (µg/kg/day)",
    "sufentanil_dose": "Sufentanil dose (µg/kg/day)", "opioid_days": "Opioid duration (days)",
    "fentanyl_dose_48h": "Fentanyl dose, day 0–1 (µg/kg/day)", "sufentanil_dose_48h": "Sufentanil dose, day 0–1 (µg/kg/day)",
    "rescue_bolus_48h": "Rescue opioid bolus, day 0–1", "propofol_given_48h": "Propofol given, day 0–1",
    "propofol_dose_48h": "Propofol dose, day 0–1 (mg/kg/day)", "dex_given_48h": "Dexmedetomidine given, day 0–1",
    "dex_dose_48h": "Dexmedetomidine dose, day 0–1 (µg/kg/day)", "rass_mean_48h": "Mean RASS, day 0–1",
    "rass_min_48h": "Minimum RASS, day 0–1", "bps_mean_48h": "Mean BPS, day 0–1",
    "c1": "Center A", "c2": "Center B", "c3": "Center C",
}

SEDATIVE_A = ["sed_none", "sed_propofol", "sed_dex", "sed_both", "propofol_dose", "propofol_days", "dex_dose", "dex_days"]
SEDATIVE_B = ["propofol_given_48h", "propofol_dose_48h", "dex_given_48h", "dex_dose_48h"]

if __name__ == "__main__":
    a = load()
    print("n total", len(a), "assessable", a.assessable.sum())
    c = a[a.assessable]
    print(c[["delirium", "prolonged", "pharm", "pharm_any"]].sum().to_dict())
    print(c.groupby("center")[["delirium", "prolonged", "pharm"]].agg(["sum", "mean"]).round(3))
    XA, XB = design_A(c), design_B(c)
    print("A", XA.shape, "B", XB.shape, "missing A", XA.isna().sum().sum(), "missing B", XB.isna().sum()[XB.isna().sum() > 0].to_dict())
    print("first positive day min:", c.first_pos_day.min())
