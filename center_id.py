"""How well do the predictors identify the center of origin? (RF, 10x repeated stratified 5-fold CV accuracy)"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from features import load, design_A, design_B, SEDATIVE_A, SEDATIVE_B
a = load(); c = a[a.assessable].reset_index(drop=True); y = c["center"].values
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=2024)
rows = []
for name, X in [("A", design_A(c)), ("B", design_B(c)), ("A_no_sedative", design_A(c).drop(columns=SEDATIVE_A)), ("B_no_sedative", design_B(c).drop(columns=SEDATIVE_B))]:
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, random_state=2024, n_jobs=-1)
    acc = cross_val_score(rf, X, y, cv=cv, scoring="accuracy").mean()
    rows.append({"design": name, "cv_accuracy": round(100 * acc, 1)}); print(name, round(100 * acc, 1))
pd.DataFrame(rows).to_csv("./results/center_identification.csv", index=False)
