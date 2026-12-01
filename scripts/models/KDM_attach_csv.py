"""
kdm_vascular_age.py
====================
Computes KDM (Klemera-Doubal Method) vascular age from the
Post-Processing_DataSet.json pulse waveform dataset.

Uses the 15 time-domain pulse features defined in Tang et al. 2025 (Table 2)
plus SBP and DBP as biomarkers.

Feature point mapping (normalised signal, 0-1):
    fp[0] = systolic peak      (H1, ~1.0)
    fp[1] = isthmus/shoulder   (H2)
    fp[2] = pre-dicrotic       (H3)
    fp[3] = dicrotic notch     (H4, local minimum)
    fp[4] = dicrotic wave      (H5)

KDM formula:
    VA = [ Σⱼ (xⱼ − gⱼ)(hⱼ/sⱼ²) + CA/sD² ]
         / [ Σⱼ (hⱼ/sⱼ)² + 1/sD² ]

    xⱼ = biomarker value for subject
    gⱼ = intercept of linear regression: xⱼ ~ CA
    hⱼ = slope of linear regression:     xⱼ ~ CA
    sⱼ = RMSE of that regression (after outlier removal)
    CA = chronological age
    sD = RMSE of global regression: CA ~ all biomarkers

Output:
    kdm_vascular_age.csv — one row per subject with:
        subject_id, age, Sex, vascular_age_kdm, va_minus_ca

Usage:
    python kdm_vascular_age.py
    python kdm_vascular_age.py --json path/to/Post-Processing_DataSet.json
                               --output kdm_results.csv
"""

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import simpson
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE NAMES (17 total: 15 pulse features + SBP + DBP)
# ══════════════════════════════════════════════════════════════════════════════

FEAT_NAMES = [
    # ── Timing (4) ────────────────────────────────────────────────────────────
    "h3_h1_timing",      # samples from systolic peak → dicrotic notch
    "t1_rise_time",      # onset → systolic peak
    "t4_sys_duration",   # onset → dicrotic wave
    "t5_dia_duration",   # dicrotic wave → end of beat
    # ── Amplitudes (4) ───────────────────────────────────────────────────────
    "H2_isthmus",        # isthmus/shoulder amplitude
    "H3_notch",          # dicrotic notch amplitude
    "H4_dic_wave",       # dicrotic wave peak amplitude
    "H5_rebound",        # rebound = H5 - H4
    # ── Ratios vs H1 (3) ─────────────────────────────────────────────────────
    "H3_over_H1",        # notch / peak
    "H4_over_H1",        # dicrotic wave / peak
    "H5_over_H1",        # rebound / peak
    # ── Areas (3) ────────────────────────────────────────────────────────────
    "s_total_area",      # integral of whole beat
    "s2_systolic_area",  # integral onset → dicrotic notch
    "s3_diastolic_area", # integral dicrotic notch → end
    # ── Width (1) ────────────────────────────────────────────────────────────
    "w_upper_third",     # pulse width at upper 1/3 threshold (2/3 = 0.667)
    # ── Metadata (2) ─────────────────────────────────────────────────────────
    "SBP",
    "DBP",
]


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Feature extraction (per beat)
# ══════════════════════════════════════════════════════════════════════════════

def extract_one(sig: np.ndarray, fp: list, sbp: float, dbp: float) -> np.ndarray:
    """
    Extract all 17 features from one normalised PPG beat.

    Parameters
    ----------
    sig : 1-D array, normalised 0-1
    fp  : [i_h1, i_h2, i_h3, i_h4, i_h5]  — feature point indices
    sbp, dbp : systolic / diastolic blood pressure (mmHg)

    Returns
    -------
    np.ndarray shape (17,)
    """
    L = len(sig)
    i_h1, i_h2, i_h3, i_h4, i_h5 = [int(fp[i]) for i in range(5)]

    H1 = sig[i_h1]
    H2 = sig[i_h2]
    H3 = sig[i_h3]
    H4 = sig[i_h4]
    H5 = sig[i_h5]

    out = np.zeros(17)

    # Timing
    out[0] = i_h3 - i_h1          # peak → notch
    out[1] = i_h1                  # onset → peak
    out[2] = i_h4                  # onset → dicrotic wave
    out[3] = L - i_h4              # dicrotic wave → end

    # Amplitudes
    out[4] = H2
    out[5] = H3
    out[6] = H4
    out[7] = H5 - H4               # rebound above dicrotic wave

    # Ratios (denominator = H1 ≈ 1.0 after normalisation)
    out[8]  = H3 / (H1 + 1e-9)
    out[9]  = H4 / (H1 + 1e-9)
    out[10] = out[7] / (H1 + 1e-9)

    # Areas
    lin = np.linspace(0, L, L)
    out[11] = simpson(sig, x=lin)                                   # total
    if i_h3 > 1:
        out[12] = simpson(sig[:i_h3], x=np.linspace(0, i_h3, i_h3))  # systolic
    if L > i_h3:
        out[13] = simpson(sig[i_h3:], x=np.linspace(i_h3, L, L - i_h3))  # diastolic

    # Width at upper 1/3 (threshold = 2/3 of peak)
    inv = -np.abs(sig - (2.0 / 3.0))
    vls, _ = find_peaks(inv)
    if len(vls) >= 2:
        top2 = inv[vls].argsort()[-2:][::-1]
        out[14] = np.abs(vls[top2[0]] - vls[top2[1]])

    # Metadata
    out[15] = float(sbp)
    out[16] = float(dbp)

    return out


def extract_all_beats(post: list) -> pd.DataFrame:
    """Extract features from every beat, return per-subject mean."""
    rows = []
    skipped = 0
    for r in post:
        try:
            sig = np.array(r["signal_Normalized"], dtype=float)
            fp  = r["feature_points"]
            feats = extract_one(sig, fp, r["SBP"], r["DBP"])
            rows.append({
                "subject_id": int(r["signal_id"].rsplit("_", 1)[0]),
                "age":        r["age"],
                "Sex":        r["Sex"],
                **{n: feats[i] for i, n in enumerate(FEAT_NAMES)},
            })
        except Exception:
            skipped += 1

    if skipped:
        print(f"  Skipped {skipped} beats (feature extraction error)")

    df_beats = pd.DataFrame(rows)

    # Average across beats per subject
    df_subj = df_beats.groupby("subject_id").agg(
        {"age": "first", "Sex": "first",
         **{n: "mean" for n in FEAT_NAMES}}
    ).reset_index()

    n_beats_per = df_beats.groupby("subject_id").size()
    print(f"  Subjects:       {len(df_subj)}")
    print(f"  Total beats:    {len(df_beats)}")
    print(f"  Beats/subject:  min={n_beats_per.min()}  "
          f"max={n_beats_per.max()}  mean={n_beats_per.mean():.1f}")
    return df_subj


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — KDM fitting
# ══════════════════════════════════════════════════════════════════════════════

def kdm_fit(X: np.ndarray, Y: np.ndarray):
    """
    Fit KDM parameters from a training set.

    For each biomarker j:
        1. Regress xⱼ on CA (linear regression)
        2. Remove outliers > 2.3σ from the residuals
        3. Refit on cleaned data → store gⱼ (intercept), hⱼ (slope), sⱼ (RMSE)

    Also compute sD: RMSE of the global regression CA ~ all biomarkers.

    Returns
    -------
    table : np.ndarray (3, n_features)
        Row 0 = gⱼ (intercepts)
        Row 1 = hⱼ (slopes)
        Row 2 = sⱼ (RMSE after outlier removal)
    sD : float
        Residual SD of global age regression
    """
    n_feat = X.shape[1]
    table  = np.zeros((3, n_feat))

    for j in range(n_feat):
        xj  = X[:, j].reshape(-1, 1)
        yy  = Y.reshape(-1, 1)

        # First pass — get residual SD
        m1  = LinearRegression().fit(yy, xj)
        res = xj.ravel() - m1.predict(yy).ravel()
        sd  = np.std(res)

        # Remove outliers beyond ±2.3σ
        mask = np.abs(res) < 2.3 * sd
        m2   = LinearRegression().fit(yy[mask], xj[mask])

        table[0, j] = m2.intercept_[0]
        table[1, j] = m2.coef_[0, 0]
        table[2, j] = np.sqrt(mean_squared_error(
            xj[mask], m2.predict(yy[mask])))

    # Global regression: CA ~ all biomarkers (for sD)
    gm = LinearRegression().fit(X, Y)
    sD = np.sqrt(mean_squared_error(Y, gm.predict(X)))

    return table, sD


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — KDM prediction
# ══════════════════════════════════════════════════════════════════════════════

def kdm_predict(X: np.ndarray, Y_ca: np.ndarray,
                table: np.ndarray, sD: float) -> np.ndarray:
    """
    Apply the KDM formula to predict vascular age.

    VA = [ Σⱼ (xⱼ − gⱼ)(hⱼ/sⱼ²) + CA/sD² ]
         / [ Σⱼ (hⱼ/sⱼ)² + 1/sD² ]

    Parameters
    ----------
    X     : (N, n_features) biomarker matrix
    Y_ca  : (N,) chronological ages
    table : (3, n_features) KDM parameter table from kdm_fit()
    sD    : float, global residual SD

    Returns
    -------
    np.ndarray (N,) — predicted vascular ages
    """
    preds = np.zeros(len(Y_ca))
    h_over_s  = table[1] / (table[2] + 1e-12)
    h_over_s2 = table[1] / (table[2] ** 2 + 1e-12)
    denominator_fixed = np.dot(h_over_s, h_over_s) + 1.0 / (sD ** 2 + 1e-12)

    for i in range(len(Y_ca)):
        numerator = (np.dot(X[i] - table[0], h_over_s2)
                     + Y_ca[i] / (sD ** 2 + 1e-12))
        preds[i] = numerator / denominator_fixed

    return preds


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Summary statistics
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(Y_ca: np.ndarray, va: np.ndarray):
    from scipy.stats import pearsonr
    r, p = pearsonr(Y_ca, va)
    mae  = np.mean(np.abs(va - Y_ca))
    bias = np.mean(va - Y_ca)
    sd   = np.std(va - Y_ca)

    print(f"\n  {'Metric':<35} {'Value':>10}")
    print("  " + "─" * 47)
    print(f"  {'Pearson r (VA vs CA)':<35} {r:>10.3f}  (p={p:.2e})")
    print(f"  {'MAE (years)':<35} {mae:>10.2f}")
    print(f"  {'Mean bias (VA − CA)':<35} {bias:>10.2f}")
    print(f"  {'Std dev of (VA − CA)':<35} {sd:>10.2f}")
    print(f"  {'Chronological age mean':<35} {Y_ca.mean():>10.1f}")
    print(f"  {'Vascular age mean':<35} {va.mean():>10.1f}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="KDM Vascular Age from PPG dataset")
    parser.add_argument("--json",   default="Post-Processing_DataSet.json",
                        help="Path to Post-Processing_DataSet.json")
    parser.add_argument("--output", default="kdm_vascular_age.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"Loading {args.json} …")
    with open(args.json, encoding="utf-8") as f:
        post = json.load(f)
    print(f"  Records loaded: {len(post)}")

    # ── Extract features ──────────────────────────────────────────────────────
    print("\nExtracting features …")
    df_subj = extract_all_beats(post)

    X  = df_subj[FEAT_NAMES].values
    Y  = df_subj["age"].values

    # ── Fit KDM ───────────────────────────────────────────────────────────────
    print("\nFitting KDM parameters …")
    table, sD = kdm_fit(X, Y)
    print(f"  sD (global residual SD): {sD:.3f} years")

    # ── Predict ───────────────────────────────────────────────────────────────
    print("\nPredicting vascular age …")
    va = kdm_predict(X, Y, table, sD)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n=== KDM VASCULAR AGE — SUMMARY ===")
    print_summary(Y, va)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_df = df_subj[["subject_id", "age", "Sex"]].copy()
    out_df["vascular_age_kdm"] = va.round(1)
    out_df["va_minus_ca"]      = (va - Y).round(1)
    out_df = out_df.sort_values("subject_id").reset_index(drop=True)

    out_df.to_csv(args.output, index=False)
    print(f"\n  Saved: {args.output}  ({len(out_df)} subjects)")
    print("\nDone.")


if __name__ == "__main__":
    main()