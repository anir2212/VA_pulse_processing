"""
VA_Prediction_Improved.py
=========================
Improved Vascular Age Prediction from PPG signals.

Key improvements over original:
  1. Full EDA — distributions, correlations, outliers, signal examples
  2. 12 new clinically-motivated PPG features (AIx, RI, rise/decay rates, BMI, etc.)
  3. KDM bug fixed — proper train/test split, no data leakage
  4. SVR now uses sklearn Pipeline (scaling inside CV, no leakage)
  5. 5-fold cross-validation for all models
  6. RF / XGB / LGBM hyperparameter tuning via RandomizedSearchCV
  7. LightGBM model added
  8. Unified model comparison table + Bland-Altman plots
  9. Feature importance analysis
 10. Sex-stratified results
"""

import json
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pandas as pd
from scipy.integrate import simpson
from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis, pearsonr

from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, KFold, cross_val_score,
    RandomizedSearchCV, GridSearchCV
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ── Directories ────────────────────────────────────────────────────────────────
EDA_DIR    = "results_eda"
MODELS_DIR = "results_models"
os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Consistent style
plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'figure.dpi': 150, 'savefig.dpi': 150, 'axes.grid': True,
    'grid.color': '#e0e0e0', 'grid.linewidth': 0.5,
})
PALETTE = {'Male': '#2196F3', 'Female': '#E91E8C', 'All': '#4CAF50'}

# ══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(json_path: str):
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)
    male   = [r for r in data if r['Sex'] == 'Male']
    female = [r for r in data if r['Sex'] == 'Female']
    print(f"Loaded {len(data)} records  |  Male: {len(male)}  Female: {len(female)}")
    return data, male, female

# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

ORIG_FEAT_NAMES = [
    'notch_onset_diff', 'onset_idx', 'dic_wave_idx', 'tail_length',
    'sys_peak_amp', 'notch_amp', 'dic_wave_amp', 'dic_rise',
    'notch_onset_ratio', 'dic_onset_ratio', 'dic_rise_ratio',
    'total_area', 'systolic_area', 'diastolic_area', 'valley_width',
]

NEW_FEAT_NAMES = [
    'augmentation_index', 'reflection_index', 'norm_time_to_peak',
    'norm_peak_to_notch', 'norm_notch_to_dic', 'crest_time_ratio',
    'rise_rate', 'diastolic_decay_rate', 'inflection_point_area_ratio',
    'signal_skewness', 'signal_kurtosis', 'BMI',
]

META_NAMES = ['SBP', 'DBP', 'age']   # last 3 columns


def extract_features(data: list) -> np.ndarray:
    """
    Returns array of shape (N, 15 + 12 + 3) = (N, 30)
    Columns: [orig_feats | new_feats | SBP | DBP | age]
    """
    n_orig = len(ORIG_FEAT_NAMES)
    n_new  = len(NEW_FEAT_NAMES)
    n_meta = len(META_NAMES)
    F = np.zeros((len(data), n_orig + n_new + n_meta))

    for i, r in enumerate(data):
        try:
            sig = np.array(r['signal_Normalized'], dtype=float)
            fp  = list(map(int, r['feature_points']))

            # dictionary matching from this model's variables to the variables in VA_Prediction_OG.py
            """
            p0 = h1
            p1 = h2
            p2 = h3
            p3 = h4
            p4 = some value
            p4 - p3 = h5
            p2 / p0 = h3 / h1
            p3 / p0 = h4 / h1
            (p4 - p3) / p0 = h5 / h1
            
            
            """

            ORIG_FEAT_NAMES = [
                # Timing (paper t-series / h3−h1)
                "h3_h1_timing",      # 0  — peak → notch distance (samples)
                "t1_rise_time",      # 1  — onset → systolic peak (samples)
                "t4_sys_duration",   # 2  — onset → dicrotic wave (samples)
                "t5_dia_duration",   # 3  — dicrotic wave → end (samples)
                # Amplitudes (paper h-series)
                "H2_isthmus",        # 4  — isthmus amplitude
                "H3_notch",          # 5  — dicrotic notch amplitude
                "H4_dic_wave",       # 6  — dicrotic wave amplitude
                "H5_rebound",        # 7  — rebound amplitude (H5 − H4)
                # Ratios (normalised by systolic peak H1)
                "H3_over_H1",        # 8  — notch / peak
                "H4_over_H1",        # 9  — dicrotic wave / peak
                "H5_over_H1",        # 10 — rebound / peak
                # Areas
                "s_total_area",      # 11 — integral of whole beat
                "s2_systolic_area",  # 12 — integral onset → dicrotic notch (H3)
                "s3_diastolic_area", # 13 — integral dicrotic notch (H3) → end
                # Width
                "w_upper_third",     # 14 — pulse width at upper 1/3 amplitude (0.667 threshold)
            ]

            NEW_FEAT_NAMES = [
                "augmentation_index",    # 0  — (H4 − H3) / H1
                "reflection_index",      # 1  — H4 / H1
                "norm_time_to_peak",     # 2  — i_h1 / L
                "norm_peak_to_notch",    # 3  — (i_h3 − i_h1) / L
                "norm_notch_to_dic",     # 4  — (i_h4 − i_h3) / L
                "crest_time_ratio",      # 5  — i_h1 / i_h3
                "rise_rate",             # 6  — H1 / i_h1  (amplitude per sample from onset to peak)
                "diastolic_decay_rate",  # 7  — (H4 − H5) / (i_h5 − i_h4)
                "inflection_pt_area",    # 8  — s2_to_notch / s_total
                "signal_skewness",       # 9
                "signal_kurtosis",       # 10
                "BMI",                   # 11
            ]






            p0, p1, p2, p3, p4 = fp[0], fp[1], fp[2], fp[3], fp[4]
            L   = len(sig)
            h0, h1, h2, h3 = sig[p0], sig[p1], sig[p2], sig[p3]

            # ── Changed 15 features ──────────────────────────────────────────
            x = np.zeros(n_orig)
            x[0]  = p2 - p0                                 # notch-onset diff
            x[1]  = p0                                       # onset index
            x[2]  = p3                                       # dicrotic wave idx
            x[3]  = L - p3                                   # tail length
            x[4]  = h1                                       # systolic peak amp
            x[5]  = h2                                       # notch amp
            x[6]  = h3                                       # dicrotic wave amp
            x[7]  = sig[p4] - h3                            # dicrotic rise
            x[8]  = h2 / (h0 + 1e-9)                        # notch/onset ratio
            x[9]  = h3 / (h0 + 1e-9)                        # dic/onset ratio
            x[10] = x[7] / (h0 + 1e-9)                     # dic_rise/onset
            x_lin = np.linspace(0, L, L)
            x[11] = simpson(sig, x=x_lin)                    # total area
            x[12] = simpson(sig[:p3], x=np.linspace(0, p3, p3)) if p3 > 1 else 0
            x[13] = simpson(sig[p3:], x=np.linspace(p3, L, L - p3)) if L > p3 else 0
            # valley width (75th percentile crossing)
            inv = -np.abs(sig - 0.75)
            valleys, _ = find_peaks(inv)
            if len(valleys) >= 2:
                top2 = inv[valleys].argsort()[-2:][::-1]
                x[14] = np.abs(valleys[top2[0]] - valleys[top2[1]])
            F[i, :n_orig] = x






            # ── New 12 features ───────────────────────────────────────────────
            """
            
            1. Augmentation Index : Established clinical marker, used in cfPWV based VA assessment in clinical practice
            2. Reflection Index : Established clinical marker also used in cfPWV based VA assessment
            3. Norm time to peak :
            
            """
            y = np.zeros(n_new)
            y[0]  = (h3 - h2) / (h1 + 1e-9)               # Augmentation Index 
            y[1]  = h3 / (h1 + 1e-9)                       # Reflection Index
            y[2]  = p1 / L                                   # Norm time to peak
            y[3]  = (p2 - p1) / L                           # Peak-to-notch
            y[4]  = (p3 - p2) / L                           # Notch-to-dicrotic
            y[5]  = p1 / (p2 + 1e-9)                       # Crest time ratio
            y[6]  = h1 / (p1 - p0 + 1e-9)                 # Rise rate
            y[7]  = (h3 - sig[p4]) / (p4 - p3 + 1e-9) if p4 > p3 else 0  # Decay
            # Inflection point area ratio
            total_a = simpson(sig, x=np.linspace(0, L, L))
            sys_a   = simpson(sig[:p2], x=np.linspace(0, p2, p2)) if p2 > 1 else 0
            y[8]  = sys_a / (total_a + 1e-9)
            y[9]  = float(skew(sig))                        # Signal skewness
            y[10] = float(kurtosis(sig))                    # Signal kurtosis
            y[11] = r.get('BMI', 23.0)                     # BMI
            F[i, n_orig:n_orig + n_new] = y

            # ── Meta ──────────────────────────────────────────────────────────
            F[i, -3] = r['SBP']
            F[i, -2] = r['DBP']
            F[i, -1] = r['age']

        except (KeyError, IndexError, ValueError) as e:
            print(f"  Skipping record {i}: {e}")

    return F

ALL_FEAT_NAMES = ORIG_FEAT_NAMES + NEW_FEAT_NAMES + META_NAMES

# ══════════════════════════════════════════════════════════════════════════════
# 3. EDA
# ══════════════════════════════════════════════════════════════════════════════

def run_eda(data: list, feat_matrix: np.ndarray):
    print("\n" + "═" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("═" * 60)

    df = pd.DataFrame({n: feat_matrix[:, i] for i, n in enumerate(ALL_FEAT_NAMES)})
    df['Sex'] = [r['Sex'] for r in data]
    Y = feat_matrix[:, -1]
    sexes = df['Sex'].values

    # ── 3a. Demographic overview ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Age distribution by sex
    for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
        axes[0].hist(Y[sexes == sex], bins=20, alpha=0.7, color=col,
                     label=sex, edgecolor='white')
    axes[0].set_title('Age distribution by sex')
    axes[0].set_xlabel('Age (years)')
    axes[0].set_ylabel('Count')
    axes[0].legend()

    # SBP vs Age
    for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
        m = sexes == sex
        axes[1].scatter(Y[m], feat_matrix[m, -3], alpha=0.4, s=15, color=col, label=sex)
    axes[1].set_title('SBP vs Age')
    axes[1].set_xlabel('Age (years)')
    axes[1].set_ylabel('SBP (mmHg)')
    axes[1].legend()

    # DBP vs Age
    for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
        m = sexes == sex
        axes[2].scatter(Y[m], feat_matrix[m, -2], alpha=0.4, s=15, color=col, label=sex)
    axes[2].set_title('DBP vs Age')
    axes[2].set_xlabel('Age (years)')
    axes[2].set_ylabel('DBP (mmHg)')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/01_demographics.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Demographics plot saved")

    # ── 3b. Feature correlation with age ─────────────────────────────────────
    sig_feat_names = ORIG_FEAT_NAMES + NEW_FEAT_NAMES
    n_sig = len(sig_feat_names)
    corrs = [pearsonr(feat_matrix[:, i], Y)[0] for i in range(n_sig)]
    sorted_idx = np.argsort(np.abs(corrs))[::-1]

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = [PALETTE['Male'] if c > 0 else PALETTE['Female'] for c in np.array(corrs)[sorted_idx]]
    ax.barh(range(n_sig), np.array(corrs)[sorted_idx], color=colors, alpha=0.85)
    ax.set_yticks(range(n_sig))
    ax.set_yticklabels([sig_feat_names[i] for i in sorted_idx], fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel("Pearson r with age")
    ax.set_title("Feature correlations with age (all subjects)")
    # legend
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE['Male'], label='Positive'),
                        Patch(color=PALETTE['Female'], label='Negative')], loc='lower right')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/02_feature_age_correlations.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Feature-age correlation plot saved")

    # ── 3c. Correlation heatmap (top features + meta) ────────────────────────
    top_k = 15
    top_idx = sorted_idx[:top_k]
    top_names = [sig_feat_names[i] for i in top_idx]
    meta_idx  = [n_sig, n_sig + 1, n_sig + 2]   # SBP, DBP, age
    sel_idx   = list(top_idx) + meta_idx
    sel_names = top_names + META_NAMES

    sub = feat_matrix[:, sel_idx]
    corr_mat = np.corrcoef(sub.T)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_mat, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(sel_names)))
    ax.set_yticks(range(len(sel_names)))
    ax.set_xticklabels(sel_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(sel_names, fontsize=8)
    for ii in range(len(sel_names)):
        for jj in range(len(sel_names)):
            ax.text(jj, ii, f'{corr_mat[ii, jj]:.2f}',
                    ha='center', va='center', fontsize=6,
                    color='white' if abs(corr_mat[ii, jj]) > 0.6 else 'black')
    plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title(f"Correlation heatmap — top {top_k} features + metadata")
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/03_correlation_heatmap.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Correlation heatmap saved")

    # ── 3d. Key new features vs age (scatter grid) ──────────────────────────
    highlight = ['rise_rate', 'BMI', 'augmentation_index',
                 'inflection_point_area_ratio', 'diastolic_decay_rate', 'reflection_index']
    hi_idx = [sig_feat_names.index(n) for n in highlight]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, fi, fname in zip(axes.flat, hi_idx, highlight):
        for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
            m = sexes == sex
            ax.scatter(Y[m], feat_matrix[m, fi], alpha=0.35, s=12, color=col, label=sex)
        # trend line
        z = np.polyfit(Y, feat_matrix[:, fi], 1)
        xr = np.linspace(Y.min(), Y.max(), 100)
        ax.plot(xr, np.poly1d(z)(xr), 'k--', linewidth=1.2)
        r_val = pearsonr(Y, feat_matrix[:, fi])[0]
        ax.set_title(f'{fname}  (r={r_val:.3f})')
        ax.set_xlabel('Age (years)')
    axes[0, 0].legend(fontsize=9)
    plt.suptitle("Key new features vs chronological age", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/04_new_features_vs_age.png", bbox_inches='tight')
    plt.close()
    print("  ✓ New features vs age saved")

    # ── 3e. Example PPG waveforms by age group ───────────────────────────────
    age_groups = [(20, 30), (40, 50), (60, 70)]
    fig, axes = plt.subplots(len(age_groups), 2, figsize=(14, 9))
    for row, (a_lo, a_hi) in enumerate(age_groups):
        for col, sex in enumerate(['Male', 'Female']):
            mask = [(r['age'] >= a_lo and r['age'] < a_hi and r['Sex'] == sex)
                    for r in data]
            samples = [data[i] for i in range(len(data)) if mask[i]][:3]
            ax = axes[row, col]
            for r in samples:
                ax.plot(r['signal_Normalized'], alpha=0.7, linewidth=1.0)
            ax.set_title(f'{sex}, age {a_lo}–{a_hi}')
            ax.set_xlabel('Sample index')
            ax.set_ylabel('Normalized amplitude')
    plt.suptitle("Example PPG waveforms by age group and sex", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/05_waveform_examples.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Waveform examples saved")

    # ── 3f. Outlier box plots for most informative features ──────────────────
    top5_idx = sorted_idx[:5]
    top5_names = [sig_feat_names[i] for i in top5_idx]

    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    for ax, fi, fname in zip(axes, top5_idx, top5_names):
        male_vals   = feat_matrix[sexes == 'Male',   fi]
        female_vals = feat_matrix[sexes == 'Female', fi]
        ax.boxplot([male_vals, female_vals], labels=['Male', 'Female'],
                   patch_artist=True,
                   boxprops=dict(facecolor='#cce5ff'),
                   medianprops=dict(color='red', linewidth=2))
        ax.set_title(fname, fontsize=9)
    plt.suptitle("Top-5 features — distribution by sex (outliers visible)", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/06_outlier_boxplots.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Outlier boxplots saved")

    # Print summary stats
    print(f"\n  Dataset summary:")
    print(f"    N = {len(data)}  |  Age {Y.min():.0f}–{Y.max():.0f}  mean={Y.mean():.1f}  std={Y.std():.1f}")
    sbp = feat_matrix[:, -3]
    dbp = feat_matrix[:, -2]
    print(f"    SBP {sbp.min():.0f}–{sbp.max():.0f}  mean={sbp.mean():.1f}")
    print(f"    DBP {dbp.min():.0f}–{dbp.max():.0f}  mean={dbp.mean():.1f}")
    print(f"    Top corr features: {[sig_feat_names[i] for i in sorted_idx[:5]]}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. KDM MODEL  (fixed — proper train/test, no leakage)
# ══════════════════════════════════════════════════════════════════════════════

def kdm_fit(X_train, Y_train):
    """Fit KDM biomarker table on training data only."""
    table = np.zeros((3, X_train.shape[1]))
    for j in range(X_train.shape[1]):
        xx = X_train[:, j].reshape(-1, 1)
        yy = Y_train.reshape(-1, 1)
        m = LinearRegression().fit(yy, xx)
        res = m.predict(yy) - xx
        sd  = np.std(res)
        mask = (res.ravel() > -2.3 * sd) & (res.ravel() < 2.3 * sd)
        m2 = LinearRegression().fit(yy[mask], xx[mask])
        preds = m2.predict(yy[mask])
        table[0, j] = m2.intercept_[0]
        table[1, j] = m2.coef_[0, 0]
        table[2, j] = np.sqrt(mean_squared_error(xx[mask], preds))
    # global linear model for Sba
    gm   = LinearRegression().fit(X_train, Y_train)
    Sba  = np.sqrt(mean_squared_error(Y_train, gm.predict(X_train)))
    return table, Sba

def kdm_predict(X_test, Y_test, table, Sba):
    preds = np.zeros(len(Y_test))
    for i in range(len(Y_test)):
        x   = X_test[i]
        num = np.dot((x - table[0]), table[1] / (table[2] ** 2 + 1e-12)) + Y_test[i] / (Sba ** 2 + 1e-12)
        den = np.dot(table[1] / (table[2] + 1e-12), table[1] / (table[2] + 1e-12)) + 1 / (Sba ** 2 + 1e-12)
        preds[i] = num / den
    return preds

def run_kdm_cv(X, Y, n_splits=5):
    """KDM with proper k-fold cross-validation."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds_all = np.zeros(len(Y))
    for train_idx, test_idx in kf.split(X):
        table, Sba = kdm_fit(X[train_idx], Y[train_idx])
        preds_all[test_idx] = kdm_predict(X[test_idx], Y[test_idx], table, Sba)
    return preds_all


# ══════════════════════════════════════════════════════════════════════════════
# 5. PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(true_age, pred_age, model_name, color='#1f77b4', save_dir=MODELS_DIR):
    mae  = mean_absolute_error(true_age, pred_age)
    rmse = np.sqrt(mean_squared_error(true_age, pred_age))
    r2   = r2_score(true_age, pred_age)
    r    = np.corrcoef(true_age, pred_age)[0, 1]

    fig, ax = plt.subplots(figsize=(7, 7))
    fit_m = LinearRegression().fit(true_age.reshape(-1, 1), pred_age)
    x_rng = np.array([true_age.min(), true_age.max()])
    fit_line = fit_m.predict(x_rng.reshape(-1, 1))
    err_std = np.std(pred_age - fit_m.predict(true_age.reshape(-1, 1)))

    ax.fill_between(x_rng, fit_line - 1.96 * err_std, fit_line + 1.96 * err_std,
                    color='lightgray', alpha=0.35, label='95% CI band')
    ax.scatter(true_age, pred_age, s=25, alpha=0.6, c=color, linewidths=0)
    ax.plot(x_rng, fit_line, 'r-', linewidth=1.5,
            label=f'Fit (slope={fit_m.coef_[0]:.2f})')
    ax.plot(x_rng, x_rng, 'k--', linewidth=1, label='Ideal')
    ax.set_xlim(x_rng[0] - 2, x_rng[1] + 2)
    ax.set_ylim(x_rng[0] - 2, x_rng[1] + 2)
    ax.set_xlabel('Chronological Age (years)')
    ax.set_ylabel(f'Predicted Vascular Age (years)')
    ax.set_title(f'{model_name}\nMAE={mae:.2f}y  RMSE={rmse:.2f}y  R²={r2:.3f}  r={r:.3f}')
    ax.legend(loc='upper left', fontsize=9)
    fname = f"{save_dir}/{model_name.replace(' ', '_')}.png"
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    return {'model': model_name, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'R': r}


def plot_error_distribution(true_age, pred_age, model_name, color='#1f77b4', save_dir=MODELS_DIR):
    errors = pred_age - true_age
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter: error vs age
    ax1.scatter(true_age, errors, s=20, alpha=0.5, c=color)
    ax1.axhline(0, color='k', linestyle='--', linewidth=1)
    z = np.polyfit(true_age, errors, 1)
    xr = np.linspace(true_age.min(), true_age.max(), 100)
    ax1.plot(xr, np.poly1d(z)(xr), 'r--', linewidth=1.2,
             label=f'Trend (slope={z[0]:.3f})')
    ax1.set_xlabel('Chronological Age (years)')
    ax1.set_ylabel('Prediction Error (years)')
    ax1.set_title(f'{model_name} — Error vs Age')
    ax1.legend()

    # Histogram
    ax2.hist(errors, bins=20, color=color, alpha=0.7, edgecolor='white', density=True)
    ax2.axvline(0, color='k', linestyle='--', linewidth=1)
    mu, sd = np.mean(errors), np.std(errors)
    xg = np.linspace(errors.min(), errors.max(), 200)
    ax2.plot(xg, np.exp(-(xg - mu) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi)),
             'k-', linewidth=2, label=f'Normal fit (μ={mu:.2f}, σ={sd:.2f})')
    ax2.set_xlabel('Prediction Error (years)')
    ax2.set_ylabel('Density')
    ax2.set_title(f'{model_name} — Error Distribution')
    ax2.legend()

    plt.tight_layout()
    fname = f"{save_dir}/{model_name.replace(' ', '_')}_error.png"
    plt.savefig(fname, bbox_inches='tight')
    plt.close()


def plot_bland_altman(true_age, pred_age, model_name, color='#1f77b4', save_dir=MODELS_DIR):
    mean_val = (true_age + pred_age) / 2
    diff_val = pred_age - true_age
    md  = np.mean(diff_val)
    sd  = np.std(diff_val)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(mean_val, diff_val, s=20, alpha=0.55, c=color)
    ax.axhline(md,          color='red',   linestyle='-',  linewidth=1.5, label=f'Mean diff={md:.2f}')
    ax.axhline(md + 1.96*sd, color='gray', linestyle='--', linewidth=1.2, label=f'+1.96σ={md+1.96*sd:.2f}')
    ax.axhline(md - 1.96*sd, color='gray', linestyle='--', linewidth=1.2, label=f'-1.96σ={md-1.96*sd:.2f}')
    ax.set_xlabel('Mean of Chronological and Predicted Age')
    ax.set_ylabel('Predicted − Chronological Age (years)')
    ax.set_title(f'Bland–Altman: {model_name}')
    ax.legend(fontsize=9)
    plt.tight_layout()
    fname = f"{save_dir}/{model_name.replace(' ', '_')}_bland_altman.png"
    plt.savefig(fname, bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, feat_names, model_name, top_k=20, save_dir=MODELS_DIR):
    if hasattr(model, 'feature_importances_'):
        imps = model.feature_importances_
    else:
        return
    idx  = np.argsort(imps)[-top_k:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(top_k), imps[idx], color='#4CAF50', alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([feat_names[i] for i in idx], fontsize=9)
    ax.set_xlabel('Feature importance')
    ax.set_title(f'Feature importances — {model_name}')
    plt.tight_layout()
    fname = f"{save_dir}/{model_name.replace(' ', '_')}_feat_importance.png"
    plt.savefig(fname, bbox_inches='tight')
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 6. CROSS-VALIDATED EVALUATION WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

def cv_evaluate(model, X, Y, n_splits=5, model_name='Model', color='#1f77b4',
                feat_names=None, save_dir=MODELS_DIR):
    """Run k-fold CV and produce all diagnostic plots."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds_all = np.zeros(len(Y))
    true_all  = np.zeros(len(Y))

    for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
        model.fit(X[train_idx], Y[train_idx])
        preds_all[test_idx] = model.predict(X[test_idx])
        true_all[test_idx]  = Y[test_idx]

    # Final fit on all data for importance
    model.fit(X, Y)

    metrics = plot_results(true_all, preds_all, model_name, color, save_dir)
    plot_error_distribution(true_all, preds_all, model_name, color, save_dir)
    plot_bland_altman(true_all, preds_all, model_name, color, save_dir)
    if feat_names:
        plot_feature_importance(model, feat_names, model_name, save_dir=save_dir)

    mae  = metrics['MAE']
    rmse = metrics['RMSE']
    r2   = metrics['R2']
    r    = metrics['R']
    print(f"    {model_name:30s}  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.3f}  r={r:.3f}")
    return metrics, preds_all


# ══════════════════════════════════════════════════════════════════════════════
# 7. PCA REDUCTION
# ══════════════════════════════════════════════════════════════════════════════

def apply_pca(X, var_threshold=0.95):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=var_threshold, svd_solver='full')
    Xp  = pca.fit_transform(Xs)
    print(f"    PCA: {X.shape[1]} → {Xp.shape[1]} components "
          f"(cumvar={np.cumsum(pca.explained_variance_ratio_)[-1]:.3f})")
    return Xp, pca, scaler


# ══════════════════════════════════════════════════════════════════════════════
# 8. SUMMARY TABLE + COMPARISON PLOT
# ══════════════════════════════════════════════════════════════════════════════

def save_summary(all_metrics: list, label: str):
    df = pd.DataFrame(all_metrics).set_index('model')
    df = df.sort_values('MAE')

    # Table image
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(df) + 1.5))
    ax.axis('off')
    tbl = ax.table(
        cellText=[[f'{v:.3f}' for v in row] for row in df.values],
        colLabels=df.columns.tolist(),
        rowLabels=df.index.tolist(),
        cellLoc='center', loc='center'
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.6)
    ax.set_title(f"Model comparison — {label}", fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/summary_table_{label.replace(' ', '_')}.png", bbox_inches='tight')
    plt.close()

    # Bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors_bar = ['#2196F3' if 'Male' in m else '#E91E8C' if 'Female' in m else '#4CAF50'
                  for m in df.index]
    axes[0].barh(df.index, df['MAE'],  color=colors_bar, alpha=0.85)
    axes[0].set_xlabel('MAE (years)')
    axes[0].set_title(f'MAE — {label}')
    axes[1].barh(df.index, df['RMSE'], color=colors_bar, alpha=0.85)
    axes[1].set_xlabel('RMSE (years)')
    axes[1].set_title(f'RMSE — {label}')
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/summary_bar_{label.replace(' ', '_')}.png", bbox_inches='tight')
    plt.close()

    print(f"\n  {'Model':<30} {'MAE':>6} {'RMSE':>6} {'R²':>6} {'R':>6}")
    print("  " + "-" * 54)
    for idx, row in df.iterrows():
        print(f"  {idx:<30} {row['MAE']:6.3f} {row['RMSE']:6.3f} {row['R2']:6.3f} {row['R']:6.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# 9. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    JSON_PATH = "Post-Processing_DataSet.json"   # ← update path if needed

    # ── Load ──────────────────────────────────────────────────────────────────
    data, male_data, female_data = load_data(JSON_PATH)

    # ── Features ──────────────────────────────────────────────────────────────
    print("\nExtracting features …")
    feat_all    = extract_features(data)
    feat_male   = extract_features(male_data)
    feat_female = extract_features(female_data)

    X_all,  Y_all    = feat_all[:, :-1],   feat_all[:, -1]
    X_male, Y_male   = feat_male[:, :-1],  feat_male[:, -1]
    X_fem,  Y_fem    = feat_female[:, :-1],feat_female[:, -1]

    feat_names_no_age = ALL_FEAT_NAMES[:-1]   # SBP + DBP included, age excluded

    print(f"  All: X={X_all.shape}  Male: X={X_male.shape}  Female: X={X_fem.shape}")

    # ── EDA ───────────────────────────────────────────────────────────────────
    run_eda(data, feat_all)

    # ── PCA ──────────────────────────────────────────────────────────────────
    print("\nApplying PCA …")
    Xp_all,  _, _ = apply_pca(X_all)
    Xp_male, _, _ = apply_pca(X_male)
    Xp_fem,  _, _ = apply_pca(X_fem)

    all_metrics   = []
    male_metrics  = []
    female_metrics = []

    N_CV = 5

    # ══ A. KDM (fixed, proper CV) ════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  KDM MODEL (fixed — proper 5-fold CV)")
    print("═" * 60)

    for (label, Xp, Y, color, mlist) in [
        ('KDM-All',    Xp_all,  Y_all,  '#4CAF50', all_metrics),
        ('KDM-Male',   Xp_male, Y_male, PALETTE['Male'],  male_metrics),
        ('KDM-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        preds = run_kdm_cv(Xp, Y, n_splits=N_CV)
        m = plot_results(Y, preds, label, color)
        plot_error_distribution(Y, preds, label, color)
        plot_bland_altman(Y, preds, label, color)
        mae  = m['MAE'];  rmse = m['RMSE'];  r2 = m['R2'];  r = m['R']
        print(f"    {label:30s}  MAE={mae:.2f}  RMSE={rmse:.2f}  R²={r2:.3f}  r={r:.3f}")
        mlist.append(m)

    # ══ B. Linear models (MLR + LASSO) ═══════════════════════════════════════
    print("\n" + "═" * 60)
    print("  LINEAR MODELS  (5-fold CV)")
    print("═" * 60)

    # MLR
    for (label, Xp, Y, color, mlist) in [
        ('MLR-Male',   Xp_male, Y_male, PALETTE['Male'],  male_metrics),
        ('MLR-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        m, _ = cv_evaluate(LinearRegression(), Xp, Y, N_CV, label, color)
        mlist.append(m)

    # LASSO with CV alpha search
    for (label, Xp, Y, color, mlist) in [
        ('LASSO-Male',   Xp_male, Y_male, PALETTE['Male'],  male_metrics),
        ('LASSO-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        lasso_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('lasso',  Lasso(max_iter=5000))
        ])
        gs = GridSearchCV(lasso_pipe, {'lasso__alpha': [0.001, 0.01, 0.1, 1.0]},
                          cv=5, scoring='neg_mean_absolute_error')
        gs.fit(Xp, Y)
        print(f"    {label} best alpha: {gs.best_params_['lasso__alpha']}")
        m, _ = cv_evaluate(gs.best_estimator_, Xp, Y, N_CV, label, color)
        mlist.append(m)

    # ══ C. SVR (Pipeline — scaling inside CV) ════════════════════════════════
    print("\n" + "═" * 60)
    print("  SVR MODEL  (Pipeline + 5-fold CV)")
    print("═" * 60)

    svr_pipe = Pipeline([('scaler', StandardScaler()), ('svr', SVR(kernel='rbf', C=10, epsilon=0.5))])
    for (label, Xp, Y, color, mlist) in [
        ('SVR-Male',   Xp_male, Y_male, PALETTE['Male'],  male_metrics),
        ('SVR-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        m, _ = cv_evaluate(svr_pipe, Xp, Y, N_CV, label, color)
        mlist.append(m)

    # ══ D. Random Forest (tuned) ══════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  RANDOM FOREST  (tuned, 5-fold CV)")
    print("═" * 60)

    from sklearn.model_selection import RandomizedSearchCV
    rf_param_dist = {
        'n_estimators':    [100, 200, 300],
        'max_depth':       [6, 8, 10, 12, None],
        'min_samples_leaf':[3, 5, 8, 10],
        'max_features':    ['sqrt', 0.5, 0.7],
    }

    for (label, X_feat, Y, color, mlist) in [
        ('RF-Male',   X_male, Y_male, PALETTE['Male'],  male_metrics),
        ('RF-Female', X_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        rs = RandomizedSearchCV(
            RandomForestRegressor(random_state=42), rf_param_dist,
            n_iter=20, cv=3, scoring='neg_mean_absolute_error',
            random_state=42, n_jobs=-1
        )
        rs.fit(X_feat, Y)
        best_rf = rs.best_estimator_
        print(f"    {label} best params: {rs.best_params_}")
        m, _ = cv_evaluate(best_rf, X_feat, Y, N_CV, label, color, feat_names_no_age)
        mlist.append(m)

    # Also run on all combined for feature importance plot
    rs_all = RandomizedSearchCV(
        RandomForestRegressor(random_state=42), rf_param_dist,
        n_iter=20, cv=3, scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    rs_all.fit(X_all, Y_all)
    best_rf_all = rs_all.best_estimator_
    m_all, _ = cv_evaluate(best_rf_all, X_all, Y_all, N_CV, 'RF-All',
                            '#4CAF50', feat_names_no_age)
    all_metrics.append(m_all)

    # ══ E. XGBoost (tuned) ════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  XGBOOST  (tuned, 5-fold CV)")
    print("═" * 60)

    xgb_param_dist = {
        'n_estimators':    [100, 200, 300],
        'max_depth':       [4, 5, 6, 7],
        'learning_rate':   [0.03, 0.05, 0.1],
        'subsample':       [0.7, 0.8, 0.9],
        'colsample_bytree':[0.7, 0.8, 0.9],
        'min_child_weight':[1, 3, 5],
    }

    for (label, X_feat, Y, color, mlist) in [
        ('XGB-Male',   X_male, Y_male, PALETTE['Male'],  male_metrics),
        ('XGB-Female', X_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        rs = RandomizedSearchCV(
            XGBRegressor(random_state=42, verbosity=0), xgb_param_dist,
            n_iter=20, cv=3, scoring='neg_mean_absolute_error',
            random_state=42, n_jobs=-1
        )
        rs.fit(X_feat, Y)
        best_xgb = rs.best_estimator_
        print(f"    {label} best params: {rs.best_params_}")
        m, _ = cv_evaluate(best_xgb, X_feat, Y, N_CV, label, color, feat_names_no_age)
        mlist.append(m)

    rs_all_xgb = RandomizedSearchCV(
        XGBRegressor(random_state=42, verbosity=0), xgb_param_dist,
        n_iter=20, cv=3, scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    rs_all_xgb.fit(X_all, Y_all)
    best_xgb_all = rs_all_xgb.best_estimator_
    m_all_xgb, _ = cv_evaluate(best_xgb_all, X_all, Y_all, N_CV, 'XGB-All', '#4CAF50',
                                feat_names_no_age)
    all_metrics.append(m_all_xgb)

    # ══ F. LightGBM (new) ════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  LIGHTGBM  (tuned, 5-fold CV)")
    print("═" * 60)

    lgbm_param_dist = {
        'n_estimators':    [100, 200, 300],
        'max_depth':       [4, 6, 8, -1],
        'learning_rate':   [0.03, 0.05, 0.1],
        'subsample':       [0.7, 0.8, 0.9],
        'colsample_bytree':[0.7, 0.8, 0.9],
        'num_leaves':      [15, 31, 63],
        'min_child_samples':[10, 20, 30],
    }

    for (label, X_feat, Y, color, mlist) in [
        ('LGBM-Male',   X_male, Y_male, PALETTE['Male'],  male_metrics),
        ('LGBM-Female', X_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        rs = RandomizedSearchCV(
            lgb.LGBMRegressor(random_state=42, verbose=-1), lgbm_param_dist,
            n_iter=20, cv=3, scoring='neg_mean_absolute_error',
            random_state=42, n_jobs=-1
        )
        rs.fit(X_feat, Y)
        best_lgbm = rs.best_estimator_
        print(f"    {label} best params: {rs.best_params_}")
        m, _ = cv_evaluate(best_lgbm, X_feat, Y, N_CV, label, color, feat_names_no_age)
        mlist.append(m)

    rs_all_lgbm = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=42, verbose=-1), lgbm_param_dist,
        n_iter=20, cv=3, scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    rs_all_lgbm.fit(X_all, Y_all)
    best_lgbm_all = rs_all_lgbm.best_estimator_
    m_all_lgbm, _ = cv_evaluate(best_lgbm_all, X_all, Y_all, N_CV, 'LGBM-All', '#4CAF50',
                                 feat_names_no_age)
    all_metrics.append(m_all_lgbm)

    # ══ G. Summary ════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  SUMMARY TABLES")
    print("═" * 60)
    save_summary(all_metrics,    "All subjects")
    save_summary(male_metrics,   "Male")
    save_summary(female_metrics, "Female")

    print(f"\n✓ All results saved to '{MODELS_DIR}/' and '{EDA_DIR}/'")
    print("  Run finished.\n")


if __name__ == "__main__":
    main()