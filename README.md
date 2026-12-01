# VA Pulse Processing

Predicting **vascular age** (a marker of arterial stiffness) from single-beat pulse waveform morphology.

The project uses two public datasets:

- **Tang et al. (2025) pulse-waveform dataset**: real PPG/pressure recordings in JSON, with five morphological feature points (H1 to H5) annotated on each beat.
- **Pulse Wave Database (PWDB)**: a physiological simulation of 4,374 virtual subjects. It is converted into the same JSON schema and used to validate the pipeline against known haemodynamics.

## Repository layout

```
scripts/
  dataset_prep/   data_inspect.py, feature_point_edited.py, original_to_mmHg.py
  features/       Feature_extraction_corrected.py      (29-feature extraction module)
  models/         VA_Prediction_2.py                    (current KDM + ML pipeline)
                  KDM_attach_csv.py                     (standalone KDM vascular-age tool)
                  threshold_eval.py                     (TCM "wiry pulse" vs KDM deviation)
  plots/          waveform PDF/QC visualisers, feature-point annotated diagrams
  pwdb/           PWDB_to_Json.py, compare_radial_digital.py, Mat_Dataviewer.py,
                  simulated_waveform_viewer.py
  archive/        VA_Prediction_OG.py, VA_Prediction_improved.py (earlier pipeline versions)
notebooks/        walkthrough.ipynb
docs/             TCM_CVD_Pulse_Primer.html, interim_report_summary.md
output/           PWDB converted to JSON (radial and digital, raw and processed)
VA_Prediction_Final/   final model comparison, EDA figures, feature report
wfdb/             WFDB records index
```

Top-level JSON data files: `Original_DataSet-2.json` (raw), `Original_Dataset-2_mmHg.json` (raw in mmHg), `Post-Processing_DataSet.json` (processed), `feature_point_values*.json` (feature point values per subject).

## Setup

Python 3.11. Install the dependencies:

```bash
pip install numpy scipy pandas scikit-learn xgboost lightgbm matplotlib seaborn reportlab h5py wfdb
```

`pwdb_data.mat`, `*.csv`, `*.png` and `*.pdf` are git-ignored. Download `pwdb_data.mat` from the PWDB release and place it in the repo root.

## Running

Run the scripts **from the repo root**, because they open data files by relative path.

```bash
# Vascular-age modelling: KDM + Linear/LASSO, SVR, RF, XGBoost, LightGBM (5-fold CV, sex-stratified)
python scripts/models/VA_Prediction_2.py

# Standalone KDM vascular age for each subject
python scripts/models/KDM_attach_csv.py --json Post-Processing_DataSet.json

# Convert PWDB .mat (MATLAB v5 or v7.3) to Tang et al. JSON for a chosen measurement site
python scripts/pwdb/PWDB_to_Json.py --mat_file pwdb_data.mat --site Radial
python scripts/pwdb/PWDB_to_Json.py --mat_file pwdb_data.mat --site Digital

# Radial (wrist) vs digital (finger) waveform comparison on PWDB
python scripts/pwdb/compare_radial_digital.py --summary
python scripts/pwdb/compare_radial_digital.py --examples 10
```

`notebooks/walkthrough.ipynb` walks through the pipeline step by step.

## Method

1. **Preprocessing**: Savitzky–Golay smoothing, baseline removal, min–max normalisation, then onset and peak detection.
2. **Features (29)**: 15 timing, amplitude, ratio and area features taken from Tang et al. (2025); 12 additional ones such as augmentation index, reflection index, skewness and kurtosis; plus BMI, SBP and DBP.
3. **Models**: the Klemera–Doubal Method (KDM) biostatistical estimator, compared against five ML regressors. Scaling and tuning happen inside each CV fold, so no information leaks between folds.

## Current results (5-fold CV, years)

| Model | Split  | MAE  | RMSE  | R²    |
|-------|--------|------|-------|-------|
| KDM   | Female | 3.17 | 4.80  | 0.837 |
| KDM   | Male   | 3.63 | 5.02  | 0.806 |
| KDM   | All    | 3.74 | 5.60  | 0.823 |
| RF    | Female | 7.84 | 10.21 | 0.260 |
| RF    | All    | 9.01 | 10.83 | 0.338 |

The full table is in `VA_Prediction_Final/comparison_All_models.csv`. KDM currently beats every ML regressor, so the next steps are better feature selection and aggregating predictions per subject.

## References

- Tang et al. (2025). Pulse-waveform dataset and feature definitions.
- Charlton et al. (2019). *Modeling arterial pulse waves in healthy aging: a database for in silico evaluation of haemodynamics and pulse wave indexes.* (PWDB)
- Klemera, P. & Doubal, S. (2006). *A new approach to the concept and computation of biological age.*
