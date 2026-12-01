# ICU delirium: early sedation depth, sedative exposure, and center effects

Analysis code for the manuscript *Early sedation depth, sedative exposure, and center effects in intensive care unit delirium: an exploratory post hoc analysis of a multicenter randomized trial of sufentanil versus fentanyl*. The primary report of the trial is Park C, et al. J Acute Care Surg. 2026;16:106–18.

**Patient-level data are not included.** The de-identified dataset is available from the corresponding author on reasonable request, subject to approval by the participating institutional review boards. The scripts expect the full case-report-form workbook at `data_raw/CRF_full.xlsx`.

## Environment

Python 3.13 with pandas, numpy, scipy 1.18, scikit-learn 1.9, catboost 1.2, shap 0.54, statsmodels 0.15, matplotlib, pillow, openpyxl, python-docx (`pip install -r requirements.txt`).

## Pipeline (run from the repository root, in this order)

| Step | Script | Output |
|---|---|---|
| 1 | `build_dataset.py` | `data/analysis.csv` (one row per enrolled patient, identifiers dropped) and `data/daily_long.csv`. The sedative regimen is derived from the daily infusion records (a drug counts as given if a dose > 0 was recorded on at least one day); the categorical case-report-form field is kept only for comparison. Includes one documented data correction (a propofol entry of 637 mg/kg/day corrected to 63.7, confirmed with the site). |
| 2 | `features.py` | Cohort definition (at least one assessable CAM-ICU day), outcomes derived from the daily records, Design A (full-stay, 28 features) and Design B (day 0–1, 24 features). Imported by the other scripts. |
| 3 | `descriptives.py` | Table 1, center-level table, randomized opioid comparison (Mantel–Haenszel), crude and adjusted logistic models. |
| 4 | `run_models.py` | 10 × repeated stratified 5-fold cross-validation for six algorithms with prespecified hyperparameters, bootstrap confidence intervals, leave-one-hospital-out validation, sensitivity analyses. Resumable via `results/checkpoint.pkl`. |
| 5 | `center_id.py` | Cross-validated accuracy of a random forest for identifying the center of origin from each predictor set. |
| 6 | `figures_eval.py` | Figures 1–4, calibration metrics, selection of the tree-ensemble model per design and outcome. |
| 7 | `shap_analysis.py`, then `replot_shap.py` | SHAP (TreeExplainer) with 50-resample bootstrap rank stability; beeswarm panels. |
| 8 | `fig_flow.py`, `finalize_figures.py` | Patient-flow diagram; stitched SHAP figures; TIFF export. |
| 9 | `reviewer_analyses.py` | Additional analyses in `results/review/`: sedative-regimen classification by source, drug durations with explicit denominators, minimal detectable effect, events per predictor and minimum sample size, center-specific estimates, multiplicity adjustment, cumulative sedation exposure, CAM-ICU ascertainment by center, reconciliation with the primary report, hyperparameters, and the sensitivity analysis with delirium defined as at least two CAM-ICU-positive days. |
| 10 | `build_tables.py`, `build_supplement.py` | Table specifications as JSON (`results/tables.json`). They can be rendered to .docx with `render_docx.py` (python-docx) or with `make_tables_docx.js` (Node.js with the `docx` package). |

Random seeds are fixed in the scripts.

## Citation

If you use this code, please cite the manuscript above.
