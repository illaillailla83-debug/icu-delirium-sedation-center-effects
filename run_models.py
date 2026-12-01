"""Main modeling pipeline.

For each design (A full-stay, B 48-h anchored) x outcome (delirium, prolonged, pharm):
  * 10 x repeated stratified 5-fold CV, prespecified hyperparameters (no test-set-based selection)
  * pooled out-of-fold predictions (averaged over repeats) -> AUROC / AUPRC / Brier with bootstrap 95% CI
  * per-repeat AUROC mean +/- SD
  * leave-one-hospital-out (LOHO) validation
Sensitivity analyses (RF, HGB, LR only): without sedative variables; with center indicators;
  original 'any antipsychotic' outcome.
Outputs -> results/*.csv and results/oof_*.csv
"""
import warnings, sys, json, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier
sys.path.insert(0, ".")
from features import load, design_A, design_B, SEDATIVE_A, SEDATIVE_B

SEED = 2026
N_REPEATS = 10
N_BOOT = 1000
OUT = "./results"
import pickle, os
CKPT = f"{OUT}/checkpoint.pkl"

def save_ckpt(perf, loho_rows, oof_store, done):
    with open(CKPT, "wb") as f: pickle.dump(dict(perf=perf, loho_rows=loho_rows, oof_store=oof_store, done=done), f)


def make_models(seed=SEED):
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=0.5)),
        "DT": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=seed),
        "RF": RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt", random_state=seed, n_jobs=-1),
        "HGB": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                              min_samples_leaf=10, random_state=seed),
        "CatBoost": CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=5, verbose=0,
                                       random_seed=seed, thread_count=4),
        "ANN": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-1, max_iter=3000,
                                                            random_state=seed)),
    }


def boot_ci(y, p, fn, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p); n = len(y); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2: continue
        vals.append(fn(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])


def repeated_cv(X, y, model_names, n_repeats=N_REPEATS):
    """Return dict name -> (oof_mean [n], per-repeat AUROC list)."""
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    splits = list(rskf.split(X, y))
    res = {}
    for name in model_names:
        oof = np.zeros((n_repeats, len(y))); aucs = []
        for r in range(n_repeats):
            for a, b in splits[r * 5:(r + 1) * 5]:
                m = make_models(SEED + r)[name]
                m.fit(X.iloc[a], y[a]); oof[r, b] = m.predict_proba(X.iloc[b])[:, 1]
            aucs.append(roc_auc_score(y, oof[r]))
        res[name] = (oof.mean(axis=0), aucs)
    return res


def loho(X, y, centers, model_names, min_train_events=10, min_test_events=5):
    rows = []
    for c in sorted(np.unique(centers)):
        te = centers == c; tr = ~te
        ev_tr, ev_te = int(y[tr].sum()), int(y[te].sum())
        for name in model_names:
            row = dict(test_center=int(c), n_test=int(te.sum()), events_test=ev_te, n_train=int(tr.sum()),
                       events_train=ev_tr, model=name, auroc=np.nan, auroc_lo=np.nan, auroc_hi=np.nan, auprc=np.nan)
            if ev_tr >= min_train_events and ev_te >= min_test_events and ev_te < te.sum():
                m = make_models()[name]; m.fit(X[tr], y[tr]); p = m.predict_proba(X[te])[:, 1]
                lo, hi = boot_ci(y[te], p, roc_auc_score, n_boot=500)
                row.update(auroc=roc_auc_score(y[te], p), auroc_lo=lo, auroc_hi=hi, auprc=average_precision_score(y[te], p))
            rows.append(row)
    return pd.DataFrame(rows)


def summarise(y, res, design, outcome, variant, n, extra=None):
    rows = []
    for name, (oof, aucs) in res.items():
        lo, hi = boot_ci(y, oof, roc_auc_score)
        plo, phi = boot_ci(y, oof, average_precision_score)
        rows.append(dict(design=design, outcome=outcome, variant=variant, model=name, n=n, events=int(y.sum()),
                         auroc=roc_auc_score(y, oof), auroc_lo=lo, auroc_hi=hi,
                         auroc_repeat_mean=np.mean(aucs), auroc_repeat_sd=np.std(aucs),
                         auprc=average_precision_score(y, oof), auprc_lo=plo, auprc_hi=phi,
                         brier=brier_score_loss(y, oof), prevalence=y.mean()))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    a = load(); c = a[a.assessable].reset_index(drop=True)
    centers = c["center"].values
    designs = {"A": design_A(c), "B": design_B(c)}
    outcomes = {"delirium": c["delirium"].astype(int).values,
                "prolonged": c["prolonged"].astype(int).values,
                "pharm": c["pharm"].astype(int).values}
    all_models = list(make_models().keys())
    perf, loho_rows, oof_store, done = [], [], {}, set()
    if os.path.exists(CKPT):
        ck = pickle.load(open(CKPT, "rb")); perf, loho_rows, oof_store, done = ck["perf"], ck["loho_rows"], ck["oof_store"], ck["done"]
        print("resuming; done blocks:", sorted(done), flush=True)

    for dname, X in designs.items():
        for oname, y in outcomes.items():
            if ("main", dname, oname) in done: continue
            print(f"[{time.time()-t0:5.0f}s] main  design {dname} outcome {oname}", flush=True)
            res = repeated_cv(X, y, all_models)
            perf += summarise(y, res, dname, oname, "main", len(y))
            for name, (oof, _) in res.items():
                oof_store[f"{dname}_{oname}_{name}"] = oof
            lh = loho(X, y, centers, all_models); lh["design"] = dname; lh["outcome"] = oname; lh["variant"] = "main"
            loho_rows.append(lh); done.add(("main", dname, oname)); save_ckpt(perf, loho_rows, oof_store, done)

    # ---- sensitivity analyses ----
    sens_models = ["LR", "RF", "HGB"]
    for dname, X in designs.items():
        sed = SEDATIVE_A if dname == "A" else SEDATIVE_B
        X_nosed = X.drop(columns=sed)
        X_cent = X.copy()
        for k in (1, 2, 3): X_cent[f"c{k}"] = (centers == k).astype(int)
        for oname, y in outcomes.items():
            for vname, XX in [("no_sedative", X_nosed), ("with_center", X_cent)]:
                if (vname, dname, oname) in done: continue
                print(f"[{time.time()-t0:5.0f}s] sens  design {dname} outcome {oname} {vname}", flush=True)
                res = repeated_cv(XX, y, sens_models, n_repeats=5)
                perf += summarise(y, res, dname, oname, vname, len(y))
                for name, (oof, _) in res.items():
                    oof_store[f"{dname}_{oname}_{vname}_{name}"] = oof
                if vname == "no_sedative":
                    lh = loho(XX, y, centers, sens_models); lh["design"] = dname; lh["outcome"] = oname; lh["variant"] = vname
                    loho_rows.append(lh)
                done.add((vname, dname, oname)); save_ckpt(perf, loho_rows, oof_store, done)
        # original antipsychotic definition
        y = c["pharm_any"].astype(int).values
        if ("pharm_any", dname) not in done:
            print(f"[{time.time()-t0:5.0f}s] sens  design {dname} pharm_any", flush=True)
            res = repeated_cv(X, y, sens_models, n_repeats=5)
            perf += summarise(y, res, dname, "pharm_any", "original_definition", len(y))
            done.add(("pharm_any", dname)); save_ckpt(perf, loho_rows, oof_store, done)

    perf = pd.DataFrame(perf); perf.to_csv(f"{OUT}/performance.csv", index=False)
    pd.concat(loho_rows).to_csv(f"{OUT}/loho.csv", index=False)
    oof = pd.DataFrame(oof_store); oof.insert(0, "pid", c["pid"].values); oof.insert(1, "center", centers)
    for oname, y in outcomes.items(): oof[f"y_{oname}"] = y
    oof.to_csv(f"{OUT}/oof_predictions.csv", index=False)
    print(perf[perf.variant == "main"].pivot_table(index=["design", "outcome"], columns="model", values="auroc").round(3))
    print(f"done in {time.time()-t0:.0f}s")
