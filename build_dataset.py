"""Build the analysis dataset from the full CRF (raw_old1.xlsx).

PII columns (patient number, name, dates) are read but NOT written to the output.
Outputs: data/analysis.csv (one row per patient) + data/daily_long.csv (patient-day).
"""
import re, sys
import numpy as np
import pandas as pd

SRC = "data_raw/CRF_full.xlsx"
OUT_DIR = "./data"

raw = pd.read_excel(SRC, sheet_name="CRF", header=None)
hdr = raw.iloc[0]
df = raw.iloc[1:].reset_index(drop=True)

def num(col):
    return pd.to_numeric(df[col], errors="coerce")

HOSP_CODE = {"경북대": 1, "계명대": 2, "고대안암": 3}   # matches the 27-col summary's Center codes

out = pd.DataFrame()
out["pid"] = np.arange(1, len(df) + 1)
out["hospital"] = df[0].str.strip()
out["center"] = out["hospital"].map(HOSP_CODE)
out["icu_type"] = df[1].astype(str).str.strip()
out["opioid_type"] = num(2)                       # 1 sufentanil, 2 fentanyl
out["age"] = num(5)
out["sex"] = num(6)                               # 1 male, 2 female
out["height_cm"] = num(7)
out["weight_kg"] = num(8)
out["bmi_crf"] = num(9)
out["pt_type"] = num(10)                          # 1 medical, 2 postsurgical, 3 trauma
out["dx_text"] = df[11].astype(str)
out["dx_code"] = df[12].astype(str)
out["comorb_code"] = df[13].astype(str)
out["cci"] = num(14)
out["cancer"] = num(15)
out["apache2"] = num(16)
out["iss"] = num(17)
out["sofa"] = num(18)
out["crrt"] = num(19)
out["open_abdomen"] = num(20)
out["mnutric"] = num(21)
out["hosp_los"] = num(26)
out["icu_los"] = num(29)
out["crrt_days"] = num(34)
out["mort28"] = num(35)
out["mort90"] = num(36)
out["mort_icu"] = num(37)
out["mort_hosp"] = num(38)
out["mv"] = num(39)
out["mv_days"] = num(42)
out["reintubation48"] = num(43)
out["vaso"] = num(44)
out["vaso_days"] = num(47)
out["norepi_days"] = num(48)
out["vasopressin_days"] = num(49)
out["epi_days"] = num(50)
out["dobutamine_days"] = num(51)
out["opioid_type2"] = num(53)
out["opioid_mean_dose"] = num(70)
out["opioid_days"] = num(71)
out["rescue_bolus_mean"] = num(88)
out["sed_raw"] = df[90].astype(str).str.strip()
out["propofol_mean_dose"] = num(106)
out["propofol_days"] = num(107)
out["dex_mean_dose"] = num(124)
out["dex_days"] = num(125)
out["opioid_ae"] = df[126].astype(str).str.strip()
out["delirium_discharge"] = num(145)
out["delirium_crf"] = num(146)
out["delirium_duration_crf"] = num(147)
out["prolonged_crf"] = num(148)
out["assess_period_crf"] = num(149)
out["antipsy_raw"] = df[185].astype(str).str.strip()
out["halo_freq"] = num(186)
out["quet_freq"] = num(187)
out["other_analgesic"] = df[189].astype(str).str.strip()

# ---- sedative category from raw string ("1", "2", "1,2", nan) ----
def sed_cat(s):
    s = str(s).replace(" ", "")
    if s in ("nan", "", "0"): return 0
    has1 = "1" in s; has2 = "2" in s
    return 3 if (has1 and has2) else (1 if has1 else (2 if has2 else 0))
out["sed_type_crf"] = out["sed_raw"].map(sed_cat)   # CRF categorical field, kept for comparison only
# NOTE: `sed_type` itself is derived from the daily infusion records further below (see "sedative
# regimen from daily records"). The CRF categorical field contradicts the daily records: it is coded
# "1" (propofol) for all 101 Center B patients although 86 of them have dexmedetomidine recorded on
# >=1 day, and it disagrees with the daily records in 11 further patients at Centers A and C.

def antipsy_cat(s):
    s = str(s).replace(" ", "")
    if s in ("nan", "", "0"): return 0
    if s in ("1.2",): return 3
    has1 = "1" in s; has2 = "2" in s
    return 3 if (has1 and has2) else (1 if has1 else (2 if has2 else 0))
out["antipsychotic"] = out["antipsy_raw"].map(antipsy_cat)   # 0 none, 1 haloperidol, 2 quetiapine, 3 both

# ---- daily blocks ----
DAYS = list(range(0, 15))
opioid_cols = [55] + list(range(56, 70))        # Day 0..14
prop_cols = list(range(91, 106))                 # Day 0..14
dex_cols = list(range(109, 124))                 # Day 0..14
cam_cols = list(range(129, 144))                 # Day 0..14
rass_cols = list(range(152, 167))                # Day 0..14
bps_cols = list(range(169, 184))                 # Day 0..14
bolus_cols = list(range(73, 88))                 # Day 0..14

for name, cols in [("opioid", opioid_cols), ("prop", prop_cols), ("dex", dex_cols),
                   ("cam", cam_cols), ("rass", rass_cols), ("bps", bps_cols), ("bolus", bolus_cols)]:
    assert len(cols) == 15, (name, len(cols))
    for d, c in zip(DAYS, cols):
        lab = str(hdr[c])
        # sanity-check that the header mentions the expected day (where it mentions one)
        m = re.search(r"Day\s*(\d+)", lab)
        if m and int(m.group(1)) != d:
            print(f"WARNING header mismatch {name} col {c}: expected Day {d}, header says Day {m.group(1)}", file=sys.stderr)
        out[f"{name}_d{d}"] = num(c)

# ---- documented data correction (confirmed with investigators, 2026-10-31) ----
# One Center-A patient had a day-4 propofol entry of 637 mg/kg/day (26.5 mg/kg/h), a physiologically
# impossible value caused by a missing decimal point; corrected to 63.7 mg/kg/day. The CRF summary
# field "propofol_mean_dose" (mean of non-zero daily doses) is recomputed for that patient.
_prop_day_cols = [f"prop_d{d}" for d in DAYS]
_fix_rows = out.index[(out[_prop_day_cols] == 637.0).any(axis=1)]
assert len(_fix_rows) == 1, f"expected exactly one 637 entry, found {len(_fix_rows)}"
for _i in _fix_rows:
    out.loc[_i, _prop_day_cols] = out.loc[_i, _prop_day_cols].replace(637.0, 63.7)
    _v = out.loc[_i, _prop_day_cols].astype(float)
    out.loc[_i, "propofol_mean_dose"] = _v[_v > 0].mean()
    print(f"corrected propofol entry for row {_i}: day-4 637 -> 63.7; propofol_mean_dose -> {out.loc[_i, 'propofol_mean_dose']:.2f}", file=sys.stderr)

# ---- sedative regimen from daily records (Day 0..14) ----
# A drug counts as given if a dose > 0 was recorded on at least one day. Same rule at every center.
_dex_day_cols = [f"dex_d{d}" for d in DAYS]
out["prop_days_daily"] = (out[_prop_day_cols] > 0).sum(axis=1)
out["dex_days_daily"] = (out[_dex_day_cols] > 0).sum(axis=1)
_p, _x = out["prop_days_daily"] > 0, out["dex_days_daily"] > 0
out["sed_type"] = np.select([_p & _x, _p, _x], [3, 1, 2], default=0)   # 0 none, 1 propofol, 2 dex, 3 both
print("sed_type reclassified vs CRF field:", int((out.sed_type != out.sed_type_crf).sum()), "patients", file=sys.stderr)

# ---- outcomes derived from daily CAM-ICU (Day 0..14) ----
cam = out[[f"cam_d{d}" for d in DAYS]]
assessable = (cam == 0) | (cam == 1)
out["cam_days_recorded"] = cam.notna().sum(axis=1)
out["cam_days_assessable"] = assessable.sum(axis=1)
out["cam_days_unable"] = (cam == 2).sum(axis=1)
out["cam_days_positive"] = (cam == 1).sum(axis=1)
out["delirium"] = np.where(out["cam_days_recorded"] == 0, np.nan,
                           (out["cam_days_positive"] > 0).astype(float))
out["prolonged"] = np.where(out["cam_days_recorded"] == 0, np.nan,
                            (out["cam_days_positive"] >= 3).astype(float))
first_pos = cam.apply(lambda r: next((d for d, x in zip(DAYS, r) if x == 1), np.nan), axis=1)
out["first_pos_day"] = first_pos
# coma days: RASS <= -4
rass = out[[f"rass_d{d}" for d in DAYS]]
out["rass_days_recorded"] = rass.notna().sum(axis=1)
out["coma_days"] = (rass <= -4).sum(axis=1)
out["deep_sed_days"] = (rass <= -3).sum(axis=1)
out["rass_mean_d0_1"] = rass[["rass_d0", "rass_d1"]].mean(axis=1)
out["rass_min_d0_1"] = rass[["rass_d0", "rass_d1"]].min(axis=1)
out["rass_mean_all"] = rass.mean(axis=1)
out["prop_dose_d0_1"] = out[["prop_d0", "prop_d1"]].mean(axis=1)
out["dex_dose_d0_1"] = out[["dex_d0", "dex_d1"]].mean(axis=1)
out["opioid_dose_d0_1"] = out[["opioid_d0", "opioid_d1"]].mean(axis=1)
out["bps_mean_d0_1"] = out[["bps_d0", "bps_d1"]].mean(axis=1)
out["bolus_d0_1"] = out[["bolus_d0", "bolus_d1"]].mean(axis=1)

import os
os.makedirs(OUT_DIR, exist_ok=True)
out.to_csv(f"{OUT_DIR}/analysis.csv", index=False)

# long format
rows = []
for _, r in out.iterrows():
    for d in DAYS:
        rows.append({"pid": r.pid, "center": r.center, "day": d, "cam": r[f"cam_d{d}"], "rass": r[f"rass_d{d}"],
                     "bps": r[f"bps_d{d}"], "opioid": r[f"opioid_d{d}"], "prop": r[f"prop_d{d}"], "dex": r[f"dex_d{d}"]})
pd.DataFrame(rows).to_csv(f"{OUT_DIR}/daily_long.csv", index=False)

print("rows", len(out))
print(out[["center"]].value_counts().to_dict())
print("sed_type", out.sed_type.value_counts().to_dict())
print("antipsychotic", out.antipsychotic.value_counts().to_dict())
print("delirium derived", out.delirium.value_counts(dropna=False).to_dict())
print("prolonged derived", out.prolonged.value_counts(dropna=False).to_dict())
print("cam_days_recorded==0:", (out.cam_days_recorded == 0).sum(), " assessable==0:", (out.cam_days_assessable == 0).sum())
