# Working Notes for ATAP Interim Report — Pulse-Processing Project

**Purpose of this file**: raw material for a report-writing agent/collaborator to draft
the NUS ATAP Interim Project Report. It follows the required ATAP structure
(title page → summary → acknowledgements → TOC → main report → references →
appendices) and the 7-criteria assessment matrix (value delivered, technical
skill, soft skills, professionalism, verbal/written communication, business
understanding). Sections marked **[NEEDS INPUT]** cannot be inferred from the
codebase and must be filled in by the student before drafting.

Target length for the main report: ~4,000 words, ≤20 A4 pages total,
1.5 line spacing, Times New Roman 11pt (per ATAP format doc).

---

## A. Title Page fields **[NEEDS INPUT]**

- Reporting period (exact start/end dates of internship)
- Project title (e.g. "Data Science Intern — Vascular Age / Pulse Waveform Analytics")
- Project ID
- Company/academic supervisor names
- Host organisation: Synapxe (confirm exact team/department name)

---

## B. Draft Summary (≤200 words — trim/adapt, do not exceed)

> This project explored predicting **vascular age**, a biomarker of arterial
> stiffness and cardiovascular aging, from single-beat pulse waveform
> morphology (PPG / arterial pressure signals). Two datasets were used: a
> real pulse-waveform dataset annotated with five morphological feature
> points per beat (Tang et al.–style JSON), and the public **Pulse Wave
> Database (PWDB)**, a physiological simulation of 4,374 virtual subjects
> used to validate the extraction pipeline against known ground-truth
> haemodynamics. A 29-feature engineering pipeline (timing, amplitude,
> ratio, area, and shape descriptors per pulse beat) was built and used to
> train and compare six modelling approaches — a classical Klemera–Doubal
> Method (KDM) biostatistical estimator and five machine-learning
> regressors (Linear/LASSO, SVR, Random Forest, XGBoost, LightGBM) — under
> 5-fold cross-validation, sex-stratified. A separate validation study
> compared radial (wrist) vs digital (finger) pulse waveform morphology on
> the simulated dataset. Key finding: the KDM baseline (MAE ≈ 3.2–3.7
> years) currently outperforms all ML regressors tested (MAE ≈ 7.8–9.3
> years), motivating further work on feature selection and subject-level
> aggregation.

Subject Descriptors (suggested, verify against ACM CCS): Applied computing –
Health informatics; Computing methodologies – Machine learning; Mathematics
of computing – Statistical software.

Keywords: vascular age, pulse wave analysis, PPG signal processing, feature
engineering, Klemera–Doubal Method, regression modelling.

---

## C. Acknowledgements **[NEEDS INPUT]**

Standard courtesy: thank the host company (Synapxe), company supervisor, and
academic supervisor. One page max, double-spaced. Student to draft personally.

---

## D. Section 1 — Introduction

### 1.1–1.4 Organisational background **[NEEDS INPUT — codebase gives no org context]**

The repository contains no information about Synapxe's organisational
structure, the team the student sits in, or the onboarding/training
programme. The student must supply:
- What Synapxe does (org background/principal activities)
- Which team/department this project sits under (e.g. data science /
  digital health analytics) and how it fits into the wider organisation
- Any company onboarding/training received (tooling, data governance, etc.)

---

## E. Section 2 — Training Schedule and Assignments

The codebase's file history gives a rough two-phase timeline that can anchor
a month-by-month narrative (exact calendar dates need confirming by the
student against their actual reporting period):

**Phase 1 (early work — dataset understanding & first models)**
- Explored the raw pulse-waveform JSON datasets and the `.mat`-format PWDB
  file structure (`Mat_Dataviewer.py`, `data_inspect.py`).
- Built simple batch PDF visualisers of raw waveforms per signal/per patient
  (`Original_Dataset_Plot.py`, "Post Processed Dataset Plot.py") for manual QC.
- Implemented a first end-to-end vascular-age prediction pipeline
  (`VA_Prediction_OG.py`): 18 hand-engineered pulse features, sex-stratified
  train/test split, PCA, and six models (KDM, Random Forest, Multiple Linear
  Regression, LASSO, SVR, XGBoost).

**Phase 2 (methodology hardening & feature engineering)**
- Diagnosed methodological issues in the first pipeline (single train/test
  split with no cross-validation; a KDM implementation that leaked
  information between train/test).
- Rebuilt the pipeline twice with increasing rigor
  (`VA_Prediction_improved.py`, then the cleaner `VA_Prediction_2.py`):
  proper 5-fold cross-validation for every model including KDM, `Pipeline`
  objects to keep feature scaling inside CV folds (avoiding leakage),
  hyperparameter tuning via `RandomizedSearchCV`/`GridSearchCV`, and a full
  exploratory-data-analysis suite (age/BP distributions, feature–age
  correlation charts, correlation heatmaps, Bland–Altman plots, feature
  importance plots).
- Formalised a 29-feature extraction module used consistently across
  scripts (`Feature_extraction_corrected.py`): 15 features faithful to a
  reference paper (Tang et al. 2025) plus 12 additional clinically-motivated
  features (augmentation index, reflection index, signal skewness/kurtosis,
  etc.) plus BMI/SBP/DBP metadata.
- Built a standalone Klemera–Doubal Method (KDM) tool
  (`kdm_vascular_age.py`) producing per-subject vascular-age estimates,
  later joined against an external Traditional-Chinese-Medicine "wiry
  pulse" probability model to test whether TCM pulse classification aligns
  with KDM-estimated vascular age deviation (`threshold_eval.py`) —
  ROC/F1/threshold-sweep analysis.

**Phase 3 (most recent — simulated-data validation work)**
- Built a converter (`PWDB_to_Json.py`) from the PWDB `.mat` physiological
  simulation (4,374 virtual subjects, 6 age groups, multi-site pressure
  waveforms at 500 Hz) into the same JSON schema as the real dataset,
  handling both MATLAB v5 and v7.3/HDF5 file formats and multiple
  measurement sites (radial/wrist, digital/finger, etc.).
- Used this to run a **radial vs digital pulse-site comparison study**
  (`compare_radial_digital.py`): per-subject amplitude ratio, systolic peak
  timing delay, and waveform-shape correlation between wrist and
  finger-measured pulses, with a population-level paired significance test
  — active/most recent work at time of writing.
- Extended waveform-diagram tooling to annotate the five morphological
  feature points on each beat for visual QC (`wave_diagram_with_points.py`,
  `wave_diagram_viewer.py`).

**[NEEDS INPUT]**: map the above three phases onto actual calendar months,
add any non-technical activities (meetings, sharings, onboarding tasks) that
belong in §2.2–2.4 per the ATAP template.

---

## F. Section 3 — Knowledge and Experience Gained

### 3.1 Technical knowledge gained (can be drafted largely from the codebase)

- **Biomedical signal processing**: pulse/PPG waveform morphology, systolic
  peak / dicrotic notch / dicrotic wave interpretation, Savitzky–Golay
  smoothing, baseline removal, min–max normalisation, peak/onset detection.
- **Feature engineering for time-series**: translating clinical/physiological
  concepts (augmentation index, reflection index, pulse transit timing) into
  numerical features computed from raw sample indices and amplitudes,
  including numerical integration (Simpson's rule) for area-based features.
- **Statistical/biostatistical modelling**: implementing the Klemera–Doubal
  Method from its formula, including per-biomarker regression, residual
  outlier trimming, and the closed-form composite-age formula.
- **Applied machine learning practice**: correct cross-validation design
  (avoiding data leakage via `Pipeline`, scaling inside folds), hyperparameter
  search (`RandomizedSearchCV`/`GridSearchCV`), model comparison across
  Linear/LASSO, SVR, Random Forest, XGBoost, LightGBM, and diagnostic
  evaluation (MAE/RMSE/R², Bland–Altman plots, error-vs-age trend analysis).
- **Working with heterogeneous scientific data formats**: parsing MATLAB
  `.mat` files in both legacy (v5, `scipy.io`) and HDF5 (v7.3, `h5py`)
  formats, and WFDB-format physiological waveform records (`wfdb` package).
- **Reproducible reporting tooling**: generating multi-page diagnostic PDFs
  programmatically (ReportLab + matplotlib) for large-scale visual QC across
  thousands of signals/patients.
- **Debugging a research pipeline for correctness, not just runtime errors**:
  identifying that an earlier pipeline version's KDM implementation and lack
  of cross-validation was producing misleadingly optimistic/inconsistent
  results, and re-deriving a corrected version.

### 3.2 Organisational/industry experience **[NEEDS INPUT]**

Codebase gives no evidence of meetings, stakeholder interactions, or process
adherence — student to describe how they worked with supervisor(s)/team,
any review cycles, and how healthcare-data-specific constraints (privacy,
clinical validity) were handled if applicable.

### 3.3 Areas of applicability **[mostly NEEDS INPUT, seed below]**

- Pulse-wave/PPG feature engineering and vascular-age modelling techniques
  are directly transferable to any wearable-health or digital-health
  analytics product line.
- Cross-validation/leakage-avoidance discipline and MATLAB/HDF5 data
  ingestion are general data-science skills applicable beyond this project.

---

## G. Section 4 — Conclusions

### 4.1 Summary of work completed and training received (table)

| Task Type | Notes |
|---|---|
| Data ingestion / conversion | PWDB `.mat` (v5 & v7.3) → JSON converter; raw-signal unit conversion (a.u. → mmHg) |
| Feature engineering | 29-feature pulse-morphology pipeline (15 paper-faithful + 12 novel + metadata) |
| Modelling | KDM baseline; Linear/LASSO, SVR, Random Forest, XGBoost, LightGBM regressors; 3 pipeline iterations with increasing methodological rigor |
| Validation | Radial-vs-digital pulse-site comparison on simulated PWDB data (amplitude, timing, shape-correlation, paired significance test) |
| Exploratory/side analysis | TCM "wiry pulse" probability vs KDM vascular-age deviation threshold analysis |
| Visualisation/QC tooling | Batch waveform PDF generators, feature-point-annotated waveform plots, WFDB record viewer |

### 4.2 Problems faced (technical — can draft from codebase; add personal ones)

- **Methodological pitfalls in early modelling** (`VA_Prediction_OG.py`):
  single train/test split with no cross-validation, and a KDM formula
  implementation that used test-set outcomes at prediction time — required
  a full rebuild (`VA_Prediction_improved.py` → `VA_Prediction_2.py`) with
  proper 5-fold CV and leakage-safe pipelines.
- **Heterogeneous file formats**: the PWDB `.mat` file could be saved in
  either legacy MATLAB v5 or HDF5-based v7.3 format depending on export
  settings, requiring a dual-path loader (`scipy.io` vs `h5py`) with runtime
  format detection.
- **Model performance below expectation**: none of the five ML regressors
  currently beat the classical KDM baseline on the real dataset (ML MAE
  ≈7.8–9.3y vs KDM MAE ≈3.2–3.7y), and Ridge/LASSO regression is unstable on
  some sex-stratified splits (large negative R²) — an open problem
  discussed as a limitation/next-step rather than resolved.
- **[NEEDS INPUT]** any non-technical/organisational problems (time
  management, unclear requirements, access to data, etc.)

### 4.3 Assessment of training experience **[NEEDS INPUT — personal reflection]**

---

## H. Suggested main-report section mapping (Introduction → Conclusions)

1. **Introduction** — vascular age / arterial stiffness background, why it
   matters, project goal (predict VA from pulse morphology), host org context.
2. **Data** — real annotated dataset + PWDB simulated validation dataset.
3. **Methodology** — 29-feature engineering pipeline; KDM vs 5 ML regressors;
   5-fold CV; PCA for linear/KDM/SVR models.
4. **Results** — model comparison table (below); KDM currently best.
5. **Validation study** — radial vs digital pulse-site comparison.
6. **Exploratory side-work** — TCM wiry-pulse threshold analysis.
7. **Problems & limitations** — ML underperformance vs KDM, beat- vs
   subject-level aggregation, feature selection, more data needed.
8. **Knowledge/skills gained** (§3 above) + **Conclusions** (§4 above).

### Results table (5-fold CV, MAE/RMSE in years) — from `VA_Prediction_Final/comparison_All_models.csv`

| Model | Split | MAE | RMSE | R² | r |
|---|---|---|---|---|---|
| KDM | Female | 3.17 | 4.80 | 0.837 | 0.923 |
| KDM | Male | 3.63 | 5.02 | 0.806 | 0.912 |
| KDM | All | 3.74 | 5.60 | 0.823 | 0.920 |
| RF | Female | 7.84 | 10.21 | 0.260 | 0.514 |
| SVR | Female | 7.98 | 10.62 | 0.199 | 0.490 |
| LGBM | Female | 8.19 | 11.01 | 0.140 | 0.432 |
| XGB | Female | 8.39 | 11.11 | 0.124 | 0.418 |
| RF | Male | 8.80 | 10.39 | 0.170 | 0.412 |
| LASSO | Male | 8.96 | 11.08 | 0.055 | 0.338 |
| SVR | Male | 9.01 | 10.95 | 0.078 | 0.383 |
| RF | All | 9.01 | 10.83 | 0.338 | 0.583 |
| XGB | All | 9.02 | 11.19 | 0.293 | 0.556 |
| LGBM | All | 9.03 | 11.17 | 0.296 | 0.554 |
| LGBM | Male | 9.03 | 10.96 | 0.077 | 0.330 |
| XGB | Male | 9.10 | 11.09 | 0.053 | 0.316 |
| Ridge | Male | 9.33 | 21.17 | −2.45 | 0.117 |
| LASSO | Female | 8.38 | 24.29 | −3.19 | 0.175 |
| Ridge | Female | 18.09 | 364.1 | −940 | 0.014 |

Single-feature Pearson correlations with age (top): BMI r=+0.369, SBP
r=+0.387, DBP r=+0.348, augmentation_index r=−0.212 (from
`VA_Prediction_Final/feature_report.csv`) — all "moderate" at best,
supporting the discussion point that per-beat morphology features carry a
real but modest independent age signal.

---

## I. Repository/technical inventory (for appendix / verifying facts)

- **Datasets**: `Post-Processing_DataSet.json` (main annotated beat dataset),
  `Original_DataSet-2.json`/`_mmHg.json` (pre-processed, unit-converted),
  `pwdb_data.mat` (~700MB PWDB simulation, 4,374 subjects), `wfdb/` (WFDB
  waveform records), `simulated_pulse_wave_db/` (PWDB per-site CSV/MAT
  exports), `tcm_model_predictions.csv` (external TCM model output).
- **Core scripts**: `PWDB_to_Json.py`, `Feature_extraction_corrected.py`,
  `kdm_vascular_age.py`, `VA_Prediction_OG.py` / `_improved.py` / `_2.py`,
  `compare_radial_digital.py`, `threshold_eval.py`, plus assorted
  visualisation/QC utilities (`wave_diagram_viewer.py`,
  `wave_diagram_with_points.py`, `Mat_Dataviewer.py`, `data_inspect.py`,
  `original_to_mmHg.py`, `feature_point_edited.py`).
- **Outputs**: `results/`, `results_eda/`, `results_models/` (per-iteration
  figures), `VA_Prediction_Final/` (curated final comparison figures/tables
  — source of the results table above), `output/` (PWDB-derived JSON
  exports for the radial/digital validation study).
- No automated test suite; this is a research/analysis codebase run
  interactively/via CLI flags per script — worth a one-line mention under
  "problems faced" or "areas for improvement" if relevant to soft-skill
  reflection (e.g. reproducibility practices learned).
