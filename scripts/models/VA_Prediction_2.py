"""
VA_Prediction_v2.py
====================
Vascular Age Prediction from PPG signals.

Feature point mapping (confirmed from data inspection):
    feature_points = [i_h1, i_h2, i_h3, i_h4, i_h5]
    i_h1 = fp[0] → H1 systolic peak        (amp ≈ 1.0, always highest)
    i_h2 = fp[1] → H2 isthmus/shoulder
    i_h3 = fp[2] → H3 dicrotic notch
    i_h4 = fp[3] → H4 dicrotic wave peak
    i_h5 = fp[4] → H5 rebound/end
    onset = index 0 (start of pre-segmented beat, amp ≈ 0)

Features (29 total):
    Block A — Original 15  (paper-faithful, Tang et al. 2025)
    Block B — New 12       (clinically-motivated additions)
    Block C — Metadata 2   (SBP, DBP)
    Target  — age          (not a feature)
"""

# ══════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ══════════════════════════════════════════════════════════════════════════════

import json
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from scipy.integrate  import simpson
from scipy.signal     import find_peaks
from scipy.stats      import skew, kurtosis, pearsonr

from sklearn.linear_model    import LinearRegression, Lasso
from sklearn.ensemble        import RandomForestRegressor
from sklearn.svm             import SVR
from sklearn.decomposition   import PCA
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.model_selection import (
    KFold, cross_val_score,
    RandomizedSearchCV, GridSearchCV
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# DIRECTORIES & STYLE
# ══════════════════════════════════════════════════════════════════════════════

EDA_DIR    = "results_eda"
MODELS_DIR = "results_models"
os.makedirs(EDA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

plt.rcParams.update({
    'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
    'figure.dpi': 150, 'savefig.dpi': 150,
    'axes.grid': True, 'grid.color': '#e0e0e0', 'grid.linewidth': 0.5,
})
PALETTE = {'Male': '#2196F3', 'Female': '#E91E8C', 'All': '#4CAF50'}

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

ORIG_FEAT_NAMES = [
    # ── Timing ──────────────────────────────────────────────────────────────
    "h3_h1_timing",      # 0  h3−h1 : samples from systolic peak → dicrotic notch
    "t1_rise_time",      # 1  t1    : onset → systolic peak (rise duration)
    "t4_sys_duration",   # 2  t4    : onset → dicrotic wave (total systolic duration)
    "t5_dia_duration",   # 3  t5    : dicrotic wave → end of beat (diastolic duration)
    # ── Amplitudes ──────────────────────────────────────────────────────────
    "H2_isthmus",        # 4  h2    : isthmus/shoulder amplitude
    "H3_notch",          # 5  h3    : dicrotic notch amplitude
    "H4_dic_wave",       # 6  h4    : dicrotic wave peak amplitude
    "H5_rebound",        # 7  h5    : rebound amplitude = H5 − H4
    # ── Ratios (denominator = H1 systolic peak) ──────────────────────────────
    "H3_over_H1",        # 8  h3/h1 : notch / peak — vascular elasticity proxy
    "H4_over_H1",        # 9  h4/h1 : dic wave / peak — peripheral resistance proxy
    "H5_over_H1",        # 10 h5/h1 : rebound / peak — aortic elasticity proxy
    # ── Areas ───────────────────────────────────────────────────────────────
    "s_total_area",      # 11 s     : integral of whole beat (cardiac output proxy)
    "s2_systolic_area",  # 12 s2    : integral onset → dicrotic notch
    "s3_diastolic_area", # 13 s3    : integral dicrotic notch → end
    # ── Width ───────────────────────────────────────────────────────────────
    "w_upper_third",     # 14 w     : pulse width at upper 1/3 (threshold = 0.667)
]

NEW_FEAT_NAMES = [
    # ── Established clinical markers ─────────────────────────────────────────
    "augmentation_index",    # 15 AIx  : (H4 − H3) / H1  — central stiffness
    "reflection_index",      # 16 RI   : H4 / H1          — peripheral reflection
    # ── Normalised timing ratios ─────────────────────────────────────────────
    "norm_time_to_peak",     # 17      : i_h1 / L         — faster = stiffer
    "norm_peak_to_notch",    # 18      : (i_h3 − i_h1) / L
    "norm_notch_to_dic",     # 19      : (i_h4 − i_h3) / L
    "crest_time_ratio",      # 20      : i_h1 / i_h3
    # ── Dynamic rate features ────────────────────────────────────────────────
    "rise_rate",             # 21      : H1 / i_h1        — upstroke steepness
    "diastolic_decay_rate",  # 22      : (H4 − H5) / (i_h5 − i_h4)
    # ── Shape features ───────────────────────────────────────────────────────
    "inflection_pt_area",    # 23 IPA  : s2 / s_total
    "signal_skewness",       # 24      : skewness of beat
    "signal_kurtosis",       # 25      : kurtosis of beat
    # ── Subject-level metadata ───────────────────────────────────────────────
    "BMI",                   # 26      : body mass index
]

META_NAMES = ["SBP", "DBP"]  # indices 27, 28

ALL_FEAT_NAMES = ORIG_FEAT_NAMES + NEW_FEAT_NAMES + META_NAMES
N_ORIG = len(ORIG_FEAT_NAMES)   # 15
N_NEW  = len(NEW_FEAT_NAMES)    # 12
N_META = len(META_NAMES)        # 2
N_FEAT = N_ORIG + N_NEW + N_META  # 29

# ══════════════════════════════════════════════════════════════════════════════
# 1. FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_one(sig: np.ndarray, fp: list, bmi: float,
                sbp: float, dbp: float) -> np.ndarray:
    """
    Extract all 29 features from one normalised PPG beat.

    Parameters
    ----------
    sig : 1-D array, normalised 0–1
    fp  : [i_h1, i_h2, i_h3, i_h4, i_h5]
    bmi, sbp, dbp : subject metadata

    Returns
    -------
    np.ndarray shape (29,)
    """
    L = len(sig)

    # ── Unpack feature-point indices ─────────────────────────────────────────
    i_h1 = int(fp[0])   # systolic peak
    i_h2 = int(fp[1])   # isthmus
    i_h3 = int(fp[2])   # dicrotic notch
    i_h4 = int(fp[3])   # dicrotic wave
    i_h5 = int(fp[4])   # rebound / end

    # ── Amplitudes ───────────────────────────────────────────────────────────
    H1 = sig[i_h1]   # systolic peak  ≈ 1.0 (signal is normalised to this)
    H2 = sig[i_h2]   # isthmus
    H3 = sig[i_h3]   # dicrotic notch
    H4 = sig[i_h4]   # dicrotic wave
    H5 = sig[i_h5]   # rebound

    out = np.zeros(N_FEAT)

    # ════════════════════════════════════════════════════════════════════
    # BLOCK A — Original 15  (paper-faithful, Tang et al. 2025 Table 2)
    # ════════════════════════════════════════════════════════════════════

    # Timing
    out[0]  = i_h3 - i_h1              # h3−h1 : peak → notch (samples)
    out[1]  = i_h1                     # t1    : onset(0) → peak
    out[2]  = i_h4                     # t4    : onset(0) → dicrotic wave
    out[3]  = L - i_h4                 # t5    : dicrotic wave → end

    # Amplitudes
    out[4]  = H2                       # h2 isthmus
    out[5]  = H3                       # h3 notch
    out[6]  = H4                       # h4 dicrotic wave
    out[7]  = H5 - H4                  # h5 rebound

    # Ratios — all divided by H1 (systolic peak, ≈ 1.0 after normalisation)
    out[8]  = H3 / H1                  # h3/h1
    out[9]  = H4 / H1                  # h4/h1
    out[10] = out[7] / H1              # h5/h1

    # Areas
    lin = np.linspace(0, L, L)
    out[11] = simpson(sig, x=lin)      # s total

    # s2: onset → dicrotic NOTCH (paper boundary)
    if i_h3 > 1:
        out[12] = simpson(sig[:i_h3],
                          x=np.linspace(0, i_h3, i_h3))

    # s3: dicrotic NOTCH → end
    if L > i_h3:
        out[13] = simpson(sig[i_h3:],
                          x=np.linspace(i_h3, L, L - i_h3))

    # Width at upper 1/3 of main wave
    # Paper defines w as width at the upper third → threshold = 2/3 = 0.667
    inv = -np.abs(sig - (2.0 / 3.0))
    vls, _ = find_peaks(inv)
    if len(vls) >= 2:
        top2 = inv[vls].argsort()[-2:][::-1]
        out[14] = np.abs(vls[top2[0]] - vls[top2[1]])

    # ════════════════════════════════════════════════════════════════════
    # BLOCK B — New 12
    # ════════════════════════════════════════════════════════════════════

    # Augmentation Index (AIx)
    # Clinical: (reflected pressure) / (pulse pressure)
    # PPG proxy: (H4 − H3) / H1
    out[15] = (H4 - H3) / H1

    # Reflection Index (RI)
    # Dicrotic wave height relative to systolic peak
    out[16] = H4 / H1

    # Normalised time to peak
    # Smaller = peak arrives earlier relative to beat length = stiffer vessels
    out[17] = i_h1 / L

    # Normalised peak-to-notch
    # Ejection duration as fraction of beat length
    out[18] = (i_h3 - i_h1) / L

    # Normalised notch-to-dicrotic
    # Reflected wave travel time as fraction of beat length
    out[19] = (i_h4 - i_h3) / L

    # Crest time ratio
    # Peak index / notch index — where within systole does peak occur?
    out[20] = i_h1 / (i_h3 + 1e-9)

    # Systolic rise rate
    # H1 / i_h1 — how steeply does the signal rise from onset to peak?
    # Note: i_h1 == t1 because onset is index 0
    out[21] = H1 / (i_h1 + 1e-9)

    # Diastolic decay rate
    # (H4 − H5) / (i_h5 − i_h4) — how fast does pressure drop after dic wave?
    if i_h5 > i_h4:
        out[22] = (H4 - H5) / (i_h5 - i_h4)

    # Inflection-point area ratio (IPA)
    # Systolic area (s2) / total area — forward flow fraction
    # Reuses out[12] already computed above
    out[23] = out[12] / (out[11] + 1e-9)

    # Signal statistics (whole-beat shape)
    out[24] = float(skew(sig))
    out[25] = float(kurtosis(sig))

    # BMI
    out[26] = float(bmi)

    # ════════════════════════════════════════════════════════════════════
    # BLOCK C — Metadata
    # ════════════════════════════════════════════════════════════════════
    out[27] = float(sbp)
    out[28] = float(dbp)

    return out


def extract_features(data: list) -> tuple:
    """
    Extract features from a list of records.

    Returns
    -------
    F      : np.ndarray (N, 29)
    Y      : np.ndarray (N,)     — chronological age (target)
    groups : list[str]           — subject IDs for GroupKFold
    """
    F      = np.zeros((len(data), N_FEAT))
    Y      = np.zeros(len(data))
    groups = []
    skipped = 0

    for i, r in enumerate(data):
        try:
            sig = np.array(r['signal_Normalized'], dtype=float)
            fp  = r['feature_points']
            F[i] = extract_one(sig, fp,
                               r.get('BMI', 23.0),
                               r['SBP'], r['DBP'])
            Y[i] = r['age']
            groups.append(r['signal_id'].split('_')[0])
        except Exception as e:
            skipped += 1
            groups.append('skip')

    if skipped:
        print(f"  Skipped {skipped} records")
    return F, Y, groups


# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(json_path: str):
    with open(json_path, encoding='utf-8') as f:
        data = json.load(f)
    male   = [r for r in data if r['Sex'] == 'Male']
    female = [r for r in data if r['Sex'] == 'Female']
    print(f"Loaded {len(data)} records  |  Male: {len(male)}  Female: {len(female)}")
    return data, male, female


# ══════════════════════════════════════════════════════════════════════════════
# 3. EDA
# ══════════════════════════════════════════════════════════════════════════════

def run_eda(data: list, F: np.ndarray, Y: np.ndarray):
    print("\n" + "═" * 60)
    print("  EXPLORATORY DATA ANALYSIS")
    print("═" * 60)

    sexes = np.array([r['Sex'] for r in data])

    # ── 3a. Demographics ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
        m = sexes == sex
        axes[0].hist(Y[m], bins=20, alpha=0.7, color=col,
                     label=sex, edgecolor='white')
    axes[0].set(title='Age distribution by sex',
                xlabel='Age (years)', ylabel='Count')
    axes[0].legend()

    for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
        m = sexes == sex
        axes[1].scatter(Y[m], F[m, 27], alpha=0.4, s=15, color=col, label=sex)
    axes[1].set(title='SBP vs Age', xlabel='Age (years)', ylabel='SBP (mmHg)')
    axes[1].legend()

    for sex, col in [('Male', PALETTE['Male']), ('Female', PALETTE['Female'])]:
        m = sexes == sex
        axes[2].scatter(Y[m], F[m, 28], alpha=0.4, s=15, color=col, label=sex)
    axes[2].set(title='DBP vs Age', xlabel='Age (years)', ylabel='DBP (mmHg)')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/01_demographics.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Demographics")

    # ── 3b. Feature–age correlations ─────────────────────────────────────────
    n_sig = N_ORIG + N_NEW
    corrs = [pearsonr(F[:, i], Y)[0] for i in range(n_sig)]
    order = np.argsort(np.abs(corrs))[::-1]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors_bar = [PALETTE['Male'] if corrs[i] > 0 else PALETTE['Female']
                  for i in order]
    ax.barh(range(n_sig), [corrs[i] for i in order],
            color=colors_bar, alpha=0.85)
    ax.set_yticks(range(n_sig))
    ax.set_yticklabels([ALL_FEAT_NAMES[i] for i in order], fontsize=8)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set(xlabel='Pearson r with age',
           title='Feature correlations with age')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE['Male'],   label='Positive'),
                       Patch(color=PALETTE['Female'], label='Negative')],
              loc='lower right')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/02_feature_correlations.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Feature correlations")

    # ── 3c. Correlation heatmap (top 15 + SBP + DBP + age) ───────────────────
    top15 = [ALL_FEAT_NAMES[i] for i in order[:15]]
    sel_names = top15 + ['SBP', 'DBP', 'age']
    sel_idx   = list(order[:15]) + [27, 28]
    sel_data  = np.column_stack([F[:, sel_idx], Y])
    corr_mat  = np.corrcoef(sel_data.T)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr_mat, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(sel_names)))
    ax.set_yticks(range(len(sel_names)))
    ax.set_xticklabels(sel_names, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(sel_names, fontsize=8)
    for ii in range(len(sel_names)):
        for jj in range(len(sel_names)):
            v = corr_mat[ii, jj]
            ax.text(jj, ii, f'{v:.2f}', ha='center', va='center',
                    fontsize=6, color='white' if abs(v) > 0.6 else 'black')
    plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title('Correlation heatmap — top 15 features + metadata + age')
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/03_correlation_heatmap.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Correlation heatmap")

    # ── 3d. Top-6 new features vs age ────────────────────────────────────────
    new_corrs  = [(abs(pearsonr(F[:, N_ORIG + j], Y)[0]), j)
                  for j in range(N_NEW)]
    new_corrs.sort(reverse=True)
    top6_new   = [j for _, j in new_corrs[:6]]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, j in zip(axes.flat, top6_new):
        fi = N_ORIG + j
        for sex, col in [('Male', PALETTE['Male']),
                         ('Female', PALETTE['Female'])]:
            m = sexes == sex
            ax.scatter(Y[m], F[m, fi], alpha=0.35, s=12,
                       color=col, label=sex)
        z  = np.polyfit(Y, F[:, fi], 1)
        xr = np.linspace(Y.min(), Y.max(), 100)
        ax.plot(xr, np.poly1d(z)(xr), 'k--', linewidth=1.2)
        r_v = pearsonr(Y, F[:, fi])[0]
        ax.set(title=f'{NEW_FEAT_NAMES[j]}  (r={r_v:.3f})',
               xlabel='Age (years)')
    axes[0, 0].legend(fontsize=8)
    plt.suptitle('Top-6 new features vs chronological age', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/04_new_features_vs_age.png", bbox_inches='tight')
    plt.close()
    print("  ✓ New features vs age")

    # ── 3e. Waveform examples by age group ───────────────────────────────────
    age_groups = [(20, 30), (40, 50), (60, 70)]
    fig, axes  = plt.subplots(len(age_groups), 2, figsize=(14, 9))
    for row, (lo, hi) in enumerate(age_groups):
        for col, sex in enumerate(['Male', 'Female']):
            samples = [r for r in data
                       if lo <= r['age'] < hi and r['Sex'] == sex][:3]
            ax = axes[row, col]
            for r in samples:
                ax.plot(r['signal_Normalized'], alpha=0.7, linewidth=1.0)
            ax.set(title=f'{sex}, age {lo}–{hi}',
                   xlabel='Sample index', ylabel='Amplitude')
    plt.suptitle('PPG waveforms by age group and sex', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/05_waveform_examples.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Waveform examples")

    # ── 3f. Outlier box plots ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 5, figsize=(16, 4))
    for ax, fi in zip(axes, order[:5]):
        mv = F[sexes == 'Male',   fi]
        fv = F[sexes == 'Female', fi]
        ax.boxplot([mv, fv], labels=['M', 'F'], patch_artist=True,
                   boxprops=dict(facecolor='#cce5ff'),
                   medianprops=dict(color='red', linewidth=2))
        ax.set_title(ALL_FEAT_NAMES[fi], fontsize=8)
    plt.suptitle('Top-5 features — distribution by sex', fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{EDA_DIR}/06_boxplots.png", bbox_inches='tight')
    plt.close()
    print("  ✓ Box plots")

    print(f"\n  N={len(data)}  Age {Y.min():.0f}–{Y.max():.0f}"
          f"  mean={Y.mean():.1f}  std={Y.std():.1f}")
    print(f"  Top-5 corr features: {[ALL_FEAT_NAMES[i] for i in order[:5]]}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. KDM  (statistical reference — not a true ML predictor)
# ══════════════════════════════════════════════════════════════════════════════

def _kdm_fit(X_tr: np.ndarray, Y_tr: np.ndarray):
    table = np.zeros((3, X_tr.shape[1]))
    for j in range(X_tr.shape[1]):
        xx = X_tr[:, j].reshape(-1, 1)
        yy = Y_tr.reshape(-1, 1)
        m  = LinearRegression().fit(yy, xx)
        res = m.predict(yy) - xx
        sd  = np.std(res)
        mask = (res.ravel() > -2.3 * sd) & (res.ravel() < 2.3 * sd)
        m2 = LinearRegression().fit(yy[mask], xx[mask])
        table[0, j] = m2.intercept_[0]
        table[1, j] = m2.coef_[0, 0]
        table[2, j] = np.sqrt(mean_squared_error(xx[mask], m2.predict(yy[mask])))
    gm  = LinearRegression().fit(X_tr, Y_tr)
    Sba = np.sqrt(mean_squared_error(Y_tr, gm.predict(X_tr)))
    return table, Sba


def _kdm_predict(X_te: np.ndarray, Y_te: np.ndarray,
                 table: np.ndarray, Sba: float) -> np.ndarray:
    preds = np.zeros(len(Y_te))
    for i in range(len(Y_te)):
        x   = X_te[i]
        num = (np.dot((x - table[0]), table[1] / (table[2] ** 2 + 1e-12))
               + Y_te[i] / (Sba ** 2 + 1e-12))
        den = (np.dot(table[1] / (table[2] + 1e-12),
                      table[1] / (table[2] + 1e-12))
               + 1.0 / (Sba ** 2 + 1e-12))
        preds[i] = num / den
    return preds


def run_kdm_cv(X: np.ndarray, Y: np.ndarray, n_splits: int = 5) -> np.ndarray:
    """5-fold CV for KDM. Note: KDM uses true Y at prediction time (not a pure predictor)."""
    kf    = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds = np.zeros(len(Y))
    for tr, te in kf.split(X):
        tbl, Sba    = _kdm_fit(X[tr], Y[tr])
        preds[te]   = _kdm_predict(X[te], Y[te], tbl, Sba)
    return preds


# ══════════════════════════════════════════════════════════════════════════════
# 5. PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def plot_results(true_age: np.ndarray, pred_age: np.ndarray,
                 model_name: str, color: str = '#1f77b4',
                 save_dir: str = MODELS_DIR) -> dict:
    mae  = mean_absolute_error(true_age, pred_age)
    rmse = np.sqrt(mean_squared_error(true_age, pred_age))
    r2   = r2_score(true_age, pred_age)
    r    = np.corrcoef(true_age, pred_age)[0, 1]

    fig, ax = plt.subplots(figsize=(7, 7))
    fm  = LinearRegression().fit(true_age.reshape(-1, 1), pred_age)
    xr  = np.array([true_age.min(), true_age.max()])
    fl  = fm.predict(xr.reshape(-1, 1))
    es  = np.std(pred_age - fm.predict(true_age.reshape(-1, 1)))

    ax.fill_between(xr, fl - 1.96 * es, fl + 1.96 * es,
                    color='lightgray', alpha=0.35, label='95% CI band')
    ax.scatter(true_age, pred_age, s=25, alpha=0.6, c=color, linewidths=0)
    ax.plot(xr, fl,  'r-',  linewidth=1.5,
            label=f'Fit (slope={fm.coef_[0]:.2f})')
    ax.plot(xr, xr, 'k--', linewidth=1.0, label='Ideal')
    ax.set_xlim(xr[0] - 2, xr[1] + 2)
    ax.set_ylim(xr[0] - 2, xr[1] + 2)
    ax.set(xlabel='Chronological Age (years)',
           ylabel='Predicted Vascular Age (years)',
           title=f'{model_name}\n'
                 f'MAE={mae:.2f}y  RMSE={rmse:.2f}y  R²={r2:.3f}  r={r:.3f}')
    ax.legend(loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name.replace(' ', '_')}.png",
                bbox_inches='tight')
    plt.close()
    return {'model': model_name, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'R': r}


def plot_error_distribution(true_age: np.ndarray, pred_age: np.ndarray,
                             model_name: str, color: str = '#1f77b4',
                             save_dir: str = MODELS_DIR):
    errors = pred_age - true_age
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.scatter(true_age, errors, s=20, alpha=0.5, c=color)
    ax1.axhline(0, color='k', linestyle='--', linewidth=1)
    z  = np.polyfit(true_age, errors, 1)
    xr = np.linspace(true_age.min(), true_age.max(), 100)
    ax1.plot(xr, np.poly1d(z)(xr), 'r--', linewidth=1.2,
             label=f'Trend (slope={z[0]:.3f})')
    ax1.set(xlabel='Chronological Age (years)',
            ylabel='Prediction Error (years)',
            title=f'{model_name} — Error vs Age')
    ax1.legend()

    ax2.hist(errors, bins=20, color=color, alpha=0.7,
             edgecolor='white', density=True)
    ax2.axvline(0, color='k', linestyle='--', linewidth=1)
    mu, sd = np.mean(errors), np.std(errors)
    xg = np.linspace(errors.min(), errors.max(), 200)
    ax2.plot(xg,
             np.exp(-(xg - mu) ** 2 / (2 * sd ** 2)) / (sd * np.sqrt(2 * np.pi)),
             'k-', linewidth=2, label=f'Normal fit (μ={mu:.2f}, σ={sd:.2f})')
    ax2.set(xlabel='Prediction Error (years)', ylabel='Density',
            title=f'{model_name} — Error Distribution')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name.replace(' ', '_')}_error.png",
                bbox_inches='tight')
    plt.close()


def plot_bland_altman(true_age: np.ndarray, pred_age: np.ndarray,
                      model_name: str, color: str = '#1f77b4',
                      save_dir: str = MODELS_DIR):
    mean_v = (true_age + pred_age) / 2
    diff_v = pred_age - true_age
    md, sd = np.mean(diff_v), np.std(diff_v)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(mean_v, diff_v, s=20, alpha=0.55, c=color)
    ax.axhline(md,           color='red',  linestyle='-',  linewidth=1.5,
               label=f'Mean diff={md:.2f}')
    ax.axhline(md + 1.96*sd, color='gray', linestyle='--', linewidth=1.2,
               label=f'+1.96σ={md+1.96*sd:.2f}')
    ax.axhline(md - 1.96*sd, color='gray', linestyle='--', linewidth=1.2,
               label=f'−1.96σ={md-1.96*sd:.2f}')
    ax.set(xlabel='Mean of Chronological and Predicted Age',
           ylabel='Predicted − Chronological Age (years)',
           title=f'Bland–Altman: {model_name}')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name.replace(' ', '_')}_bland_altman.png",
                bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, model_name: str, top_k: int = 20,
                             save_dir: str = MODELS_DIR):
    if not hasattr(model, 'feature_importances_'):
        return
    imps = model.feature_importances_
    idx  = np.argsort(imps)[-top_k:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(top_k), imps[idx], color='#4CAF50', alpha=0.85)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([ALL_FEAT_NAMES[i] for i in idx], fontsize=9)
    ax.set(xlabel='Feature importance',
           title=f'Feature importances — {model_name}')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{model_name.replace(' ', '_')}_importance.png",
                bbox_inches='tight')
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# 6. CROSS-VALIDATED EVALUATION WRAPPER
# ══════════════════════════════════════════════════════════════════════════════

def cv_evaluate(model, X: np.ndarray, Y: np.ndarray,
                n_splits: int = 5, model_name: str = 'Model',
                color: str = '#1f77b4', plot_imp: bool = False,
                save_dir: str = MODELS_DIR) -> tuple:
    """5-fold CV, full diagnostic plots, returns (metrics_dict, oof_predictions)."""
    kf        = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    preds_all = np.zeros(len(Y))
    true_all  = np.zeros(len(Y))

    for tr, te in kf.split(X):
        model.fit(X[tr], Y[tr])
        preds_all[te] = model.predict(X[te])
        true_all[te]  = Y[te]

    # Fit on full data for importance plot
    model.fit(X, Y)

    metrics = plot_results(true_all, preds_all, model_name, color, save_dir)
    plot_error_distribution(true_all, preds_all, model_name, color, save_dir)
    plot_bland_altman(true_all, preds_all, model_name, color, save_dir)
    if plot_imp:
        plot_feature_importance(model, model_name, save_dir=save_dir)

    print(f"    {model_name:<30}  "
          f"MAE={metrics['MAE']:.2f}  RMSE={metrics['RMSE']:.2f}  "
          f"R²={metrics['R2']:.3f}  r={metrics['R']:.3f}")
    return metrics, preds_all


# ══════════════════════════════════════════════════════════════════════════════
# 7. PCA
# ══════════════════════════════════════════════════════════════════════════════

def apply_pca(X: np.ndarray, var_threshold: float = 0.95) -> tuple:
    sc  = StandardScaler()
    Xs  = sc.fit_transform(X)
    pca = PCA(n_components=var_threshold, svd_solver='full')
    Xp  = pca.fit_transform(Xs)
    cum = np.cumsum(pca.explained_variance_ratio_)[-1]
    print(f"    PCA: {X.shape[1]} → {Xp.shape[1]} components  (cumvar={cum:.3f})")
    return Xp, pca, sc


# ══════════════════════════════════════════════════════════════════════════════
# 8. SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def save_summary(all_metrics: list, label: str):
    df = pd.DataFrame(all_metrics).set_index('model').sort_values('MAE')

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
    ax.set_title(f'Model comparison — {label}', fontsize=12, pad=15)
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/summary_table_{label.replace(' ', '_')}.png",
                bbox_inches='tight')
    plt.close()

    # Bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cb = ['#2196F3' if 'Male' in m and 'Female' not in m
          else '#E91E8C' if 'Female' in m else '#4CAF50'
          for m in df.index]
    axes[0].barh(df.index, df['MAE'],  color=cb, alpha=0.85)
    axes[0].set(xlabel='MAE (years)', title=f'MAE — {label}')
    axes[1].barh(df.index, df['RMSE'], color=cb, alpha=0.85)
    axes[1].set(xlabel='RMSE (years)', title=f'RMSE — {label}')
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/summary_bar_{label.replace(' ', '_')}.png",
                bbox_inches='tight')
    plt.close()

    print(f"\n  {'Model':<30} {'MAE':>6} {'RMSE':>6} {'R²':>6} {'R':>6}")
    print("  " + "─" * 54)
    for idx, row in df.iterrows():
        print(f"  {idx:<30} {row['MAE']:6.3f} {row['RMSE']:6.3f} "
              f"{row['R2']:6.3f} {row['R']:6.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# 9. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():

    
    JSON_PATH = "Post-Processing_DataSet.json"

    # ── Load ──────────────────────────────────────────────────────────────────
    data, male_data, female_data = load_data(JSON_PATH)

    # ── Extract features ──────────────────────────────────────────────────────
    print("\nExtracting features …")
    F_all,  Y_all,  _ = extract_features(data)
    F_male, Y_male, _ = extract_features(male_data)
    F_fem,  Y_fem,  _ = extract_features(female_data)

    # X = all features (SBP + DBP included), age excluded
    X_all  = F_all
    X_male = F_male
    X_fem  = F_fem

    print(f"  All: {X_all.shape}  |  Male: {X_male.shape}  |  Female: {X_fem.shape}")

    # ── EDA ───────────────────────────────────────────────────────────────────
    run_eda(data, F_all, Y_all)

    # ── PCA (for KDM and linear models) ──────────────────────────────────────
    print("\nApplying PCA …")
    Xp_all,  _, _ = apply_pca(X_all)
    Xp_male, _, _ = apply_pca(X_male)
    Xp_fem,  _, _ = apply_pca(X_fem)

    all_metrics    = []
    male_metrics   = []
    female_metrics = []
    N_CV           = 5

    # ════════════════════════════════════════════════════════════════════════
    # A. KDM  (statistical reference — kept for comparison, not a true ML model)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  KDM  (5-fold CV — note: uses true age at prediction time)")
    print("═" * 60)

    for label, Xp, Y, color, mlist in [
        ('KDM-All',    Xp_all,  Y_all,  PALETTE['All'],    all_metrics),
        ('KDM-Male',   Xp_male, Y_male, PALETTE['Male'],   male_metrics),
        ('KDM-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        preds = run_kdm_cv(Xp, Y, n_splits=N_CV)
        m = plot_results(Y, preds, label, color)
        plot_error_distribution(Y, preds, label, color)
        plot_bland_altman(Y, preds, label, color)
        print(f"    {label:<30}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}  "
              f"R²={m['R2']:.3f}  r={m['R']:.3f}")
        mlist.append(m)

    # ════════════════════════════════════════════════════════════════════════
    # B. Linear models  (on PCA-compressed features)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  LINEAR MODELS  (5-fold CV, PCA features)")
    print("═" * 60)

    # MLR
    for label, Xp, Y, color, mlist in [
        ('MLR-Male',   Xp_male, Y_male, PALETTE['Male'],   male_metrics),
        ('MLR-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        m, _ = cv_evaluate(LinearRegression(), Xp, Y, N_CV, label, color)
        mlist.append(m)

    # LASSO (alpha tuned via GridSearchCV)
    for label, Xp, Y, color, mlist in [
        ('LASSO-Male',   Xp_male, Y_male, PALETTE['Male'],   male_metrics),
        ('LASSO-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        lasso_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('lasso',  Lasso(max_iter=5000))
        ])
        gs = GridSearchCV(
            lasso_pipe,
            {'lasso__alpha': [0.001, 0.01, 0.1, 1.0]},
            cv=5, scoring='neg_mean_absolute_error'
        )
        gs.fit(Xp, Y)
        print(f"    {label} best alpha: {gs.best_params_['lasso__alpha']}")
        m, _ = cv_evaluate(gs.best_estimator_, Xp, Y, N_CV, label, color)
        mlist.append(m)

    # ════════════════════════════════════════════════════════════════════════
    # C. SVR  (Pipeline keeps scaler inside CV — no leakage)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  SVR  (Pipeline + 5-fold CV, PCA features)")
    print("═" * 60)

    svr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('svr',    SVR(kernel='rbf', C=10, epsilon=0.5))
    ])
    for label, Xp, Y, color, mlist in [
        ('SVR-Male',   Xp_male, Y_male, PALETTE['Male'],   male_metrics),
        ('SVR-Female', Xp_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        m, _ = cv_evaluate(svr_pipe, Xp, Y, N_CV, label, color)
        mlist.append(m)

    # ════════════════════════════════════════════════════════════════════════
    # D. Random Forest  (tuned, raw features)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  RANDOM FOREST  (tuned, 5-fold CV, raw features)")
    print("═" * 60)

    rf_param_dist = {
        'n_estimators':     [100, 200, 300],
        'max_depth':        [6, 8, 10, 12, None],
        'min_samples_leaf': [3, 5, 8, 10],
        'max_features':     ['sqrt', 0.5, 0.7],
    }

    for label, X, Y, color, mlist in [
        ('RF-Male',   X_male, Y_male, PALETTE['Male'],   male_metrics),
        ('RF-Female', X_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        rs = RandomizedSearchCV(
            RandomForestRegressor(random_state=42),
            rf_param_dist, n_iter=20, cv=3,
            scoring='neg_mean_absolute_error',
            random_state=42, n_jobs=-1
        )
        rs.fit(X, Y)
        print(f"    {label} best: {rs.best_params_}")
        m, _ = cv_evaluate(rs.best_estimator_, X, Y, N_CV,
                            label, color, plot_imp=True)
        mlist.append(m)

    # RF on combined data for importance reference
    rs_all = RandomizedSearchCV(
        RandomForestRegressor(random_state=42),
        rf_param_dist, n_iter=20, cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    rs_all.fit(X_all, Y_all)
    m_rf_all, _ = cv_evaluate(rs_all.best_estimator_, X_all, Y_all, N_CV,
                               'RF-All', PALETTE['All'], plot_imp=True)
    all_metrics.append(m_rf_all)

    # ════════════════════════════════════════════════════════════════════════
    # E. XGBoost  (tuned, raw features)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  XGBOOST  (tuned, 5-fold CV, raw features)")
    print("═" * 60)

    xgb_param_dist = {
        'n_estimators':     [100, 200, 300],
        'max_depth':        [4, 5, 6, 7],
        'learning_rate':    [0.03, 0.05, 0.1],
        'subsample':        [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'min_child_weight': [1, 3, 5],
    }

    for label, X, Y, color, mlist in [
        ('XGB-Male',   X_male, Y_male, PALETTE['Male'],   male_metrics),
        ('XGB-Female', X_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        rs = RandomizedSearchCV(
            XGBRegressor(random_state=42, verbosity=0),
            xgb_param_dist, n_iter=20, cv=3,
            scoring='neg_mean_absolute_error',
            random_state=42, n_jobs=-1
        )
        rs.fit(X, Y)
        print(f"    {label} best: {rs.best_params_}")
        m, _ = cv_evaluate(rs.best_estimator_, X, Y, N_CV,
                            label, color, plot_imp=True)
        mlist.append(m)

    rs_all_xgb = RandomizedSearchCV(
        XGBRegressor(random_state=42, verbosity=0),
        xgb_param_dist, n_iter=20, cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    rs_all_xgb.fit(X_all, Y_all)
    m_xgb_all, _ = cv_evaluate(rs_all_xgb.best_estimator_, X_all, Y_all, N_CV,
                                'XGB-All', PALETTE['All'], plot_imp=True)
    all_metrics.append(m_xgb_all)

    # ════════════════════════════════════════════════════════════════════════
    # F. LightGBM  (tuned, raw features)
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  LIGHTGBM  (tuned, 5-fold CV, raw features)")
    print("═" * 60)

    lgbm_param_dist = {
        'n_estimators':     [100, 200, 300],
        'max_depth':        [4, 6, 8, -1],
        'learning_rate':    [0.03, 0.05, 0.1],
        'subsample':        [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'num_leaves':       [15, 31, 63],
        'min_child_samples': [10, 20, 30],
    }

    for label, X, Y, color, mlist in [
        ('LGBM-Male',   X_male, Y_male, PALETTE['Male'],   male_metrics),
        ('LGBM-Female', X_fem,  Y_fem,  PALETTE['Female'], female_metrics),
    ]:
        rs = RandomizedSearchCV(
            lgb.LGBMRegressor(random_state=42, verbose=-1),
            lgbm_param_dist, n_iter=20, cv=3,
            scoring='neg_mean_absolute_error',
            random_state=42, n_jobs=-1
        )
        rs.fit(X, Y)
        print(f"    {label} best: {rs.best_params_}")
        m, _ = cv_evaluate(rs.best_estimator_, X, Y, N_CV,
                            label, color, plot_imp=True)
        mlist.append(m)

    rs_all_lgbm = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=42, verbose=-1),
        lgbm_param_dist, n_iter=20, cv=3,
        scoring='neg_mean_absolute_error',
        random_state=42, n_jobs=-1
    )
    rs_all_lgbm.fit(X_all, Y_all)
    m_lgbm_all, _ = cv_evaluate(rs_all_lgbm.best_estimator_, X_all, Y_all, N_CV,
                                 'LGBM-All', PALETTE['All'], plot_imp=True)
    all_metrics.append(m_lgbm_all)

    # ════════════════════════════════════════════════════════════════════════
    # G. Summary
    # ════════════════════════════════════════════════════════════════════════
    print("\n" + "═" * 60)
    print("  SUMMARY")
    print("═" * 60)
    save_summary(all_metrics,    "All subjects")
    save_summary(male_metrics,   "Male")
    save_summary(female_metrics, "Female")

    print(f"\n✓ Done. Results in '{MODELS_DIR}/'  EDA in '{EDA_DIR}/'")


if __name__ == "__main__":
    main()