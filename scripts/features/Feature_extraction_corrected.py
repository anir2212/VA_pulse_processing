"""
feature_extraction_corrected.py
================================
Corrected feature extraction for VA prediction from PPG signals.

Feature point mapping (from dataset):
    feature_points = [i_h1, i_h2, i_h3, i_h4, i_h5]

    i_h1 = sample index of H1 (systolic peak)        ← fp[0]
    i_h2 = sample index of H2 (isthmus/shoulder)     ← fp[1]
    i_h3 = sample index of H3 (dicrotic notch)       ← fp[2]
    i_h4 = sample index of H4 (dicrotic wave peak)   ← fp[3]
    i_h5 = sample index of H5 (rebound/end)          ← fp[4]

    onset = 0  (start of pre-segmented beat, amplitude ≈ 0)

Paper h-series amplitudes:
    H1 = sig[i_h1]   systolic peak
    H2 = sig[i_h2]   isthmus
    H3 = sig[i_h3]   dicrotic notch
    H4 = sig[i_h4]   dicrotic wave
    H5 = sig[i_h5]   rebound
"""

import numpy as np
from scipy.integrate import simpson
from scipy.signal     import find_peaks
from scipy.stats      import skew, kurtosis

# ── Feature name lists ────────────────────────────────────────────────────────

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

META_NAMES = ["SBP", "DBP"]   # age is the target, stored separately

ALL_FEAT_NAMES = ORIG_FEAT_NAMES + NEW_FEAT_NAMES + META_NAMES
N_ORIG = len(ORIG_FEAT_NAMES)  # 15
N_NEW  = len(NEW_FEAT_NAMES)   # 12
N_META = len(META_NAMES)       # 2
N_FEAT = N_ORIG + N_NEW + N_META  # 29


# ── Core extraction (single beat) ─────────────────────────────────────────────

def extract_one(sig: np.ndarray, fp: list, bmi: float, sbp: float, dbp: float) -> np.ndarray:
    """
    Extract all 29 features from one normalised PPG beat.

    Parameters
    ----------
    sig : normalised beat signal (0–1 range)
    fp  : [i_h1, i_h2, i_h3, i_h4, i_h5]  — feature point sample indices
    bmi, sbp, dbp : subject metadata

    Returns
    -------
    np.ndarray of shape (29,)  — [orig_15 | new_12 | SBP | DBP]
    """
    L = len(sig)

    # ── Point indices ──────────────────────────────────────────────────────────
    i_h1, i_h2, i_h3, i_h4, i_h5 = int(fp[0]), int(fp[1]), int(fp[2]), int(fp[3]), int(fp[4])

    # ── Amplitudes (paper h-series) ───────────────────────────────────────────
    H1 = sig[i_h1]   # systolic peak      — always ≈ 1.0 (normalised)
    H2 = sig[i_h2]   # isthmus
    H3 = sig[i_h3]   # dicrotic notch
    H4 = sig[i_h4]   # dicrotic wave
    H5 = sig[i_h5]   # rebound / end

    out = np.zeros(N_FEAT)

    # ══ BLOCK A — Original 15 ═════════════════════════════════════════════════

    # — Timing ——————————————————————————————————————————————————————————————————
    out[0]  = i_h3 - i_h1                  # h3−h1: samples from peak to notch
    out[1]  = i_h1                          # t1: onset(0) → systolic peak
    out[2]  = i_h4                          # t4: onset(0) → dicrotic wave
    out[3]  = L - i_h4                      # t5: dicrotic wave → end of beat

    # — Amplitudes ——————————————————————————————————————————————————————————————
    out[4]  = H2                            # h2: isthmus amplitude
    out[5]  = H3                            # h3: dicrotic notch amplitude
    out[6]  = H4                            # h4: dicrotic wave amplitude
    out[7]  = H5 - H4                      # h5: rebound amplitude (rise after dic wave)

    # — Ratios (all divided by H1, the systolic peak) ───────────────────────────
    out[8]  = H3 / (H1 + 1e-9)            # h3/h1: notch-to-peak ratio
    out[9]  = H4 / (H1 + 1e-9)            # h4/h1: dic wave-to-peak ratio
    out[10] = out[7] / (H1 + 1e-9)        # h5/h1: rebound-to-peak ratio, the 1e-9 term is a guard against division by 0 

    # — Areas ——————————————————————————————————————————————————————————————————
    lin = np.linspace(0, L, L)
    out[11] = simpson(sig, x=lin)           # s: total pulse area

    # s2: systolic area — onset to dicrotic NOTCH (paper boundary = H3)
    if i_h3 > 1:
        out[12] = simpson(sig[:i_h3], x=np.linspace(0, i_h3, i_h3))
    # s3: diastolic area — dicrotic NOTCH to end
    if L > i_h3:
        out[13] = simpson(sig[i_h3:], x=np.linspace(i_h3, L, L - i_h3))

    # — Width at upper 1/3 of main wave (threshold = 2/3 of normalised range) ──
    # Paper: "width at upper 1/3 of the main wave" → amplitude threshold = 0.667
    inv = -np.abs(sig - (2.0 / 3.0))
    vls, _ = find_peaks(inv)
    if len(vls) >= 2:
        top2 = inv[vls].argsort()[-2:][::-1]
        out[14] = np.abs(vls[top2[0]] - vls[top2[1]])

    # ══ BLOCK B — New 12 ══════════════════════════════════════════════════════

    # Augmentation Index (AIx) — central arterial stiffness
    # Clinical def: reflected wave augmentation / pulse pressure
    # PPG proxy: (dic_wave_amp − notch_amp) / systolic_peak_amp
    out[15] = (H4 - H3) / (H1 + 1e-9)

    # Reflection Index (RI) — peripheral wave reflection magnitude
    # H4 / H1: dicrotic wave height relative to systolic peak
    out[16] = H4 / (H1 + 1e-9)

    # Normalised time to peak — onset → H1 as fraction of beat length
    # Faster peak arrival (smaller value) = stiffer vessels
    out[17] = i_h1 / L

    # Normalised peak-to-notch — ejection duration fraction
    out[18] = (i_h3 - i_h1) / L

    # Normalised notch-to-dicrotic — reflected wave travel time fraction
    out[19] = (i_h4 - i_h3) / L

    # Crest time ratio — where in the systolic phase is the peak?
    # i_h1 / i_h3: peak index / notch index
    out[20] = i_h1 / (i_h3 + 1e-9)

    # Systolic rise rate — H1 / t1
    # Steeper rise = higher contractility (or stiffer, faster-propagating wave)
    out[21] = H1 / (i_h1 + 1e-9)          # i_h1 = t1 (onset is index 0)

    # Diastolic decay rate — (H4 − H5) / decay_samples
    # How fast does pressure drop after the dicrotic wave?
    if i_h5 > i_h4:
        out[22] = (H4 - H5) / (i_h5 - i_h4)
    else:
        out[22] = 0.0

    # Inflection-point area ratio (IPA) — systolic area / total area
    # Reuses s2 (already computed at out[12])
    out[23] = out[12] / (out[11] + 1e-9)

    # Signal statistics — whole-beat shape descriptors
    out[24] = float(skew(sig))
    out[25] = float(kurtosis(sig))

    # BMI — metabolic/vascular risk factor
    out[26] = float(bmi)

    # ══ BLOCK C — Metadata ════════════════════════════════════════════════════
    out[27] = float(sbp)
    out[28] = float(dbp)

    return out


# ── Dataset-level extraction ───────────────────────────────────────────────────

def extract_dataset(data: list) -> tuple:
    """
    Extract features from all records.

    Returns
    -------
    F     : np.ndarray (N, 29)  — feature matrix
    Y     : np.ndarray (N,)     — target ages
    groups: list of str          — subject IDs (for GroupKFold)
    """
    N = len(data)
    F = np.zeros((N, N_FEAT))
    Y = np.zeros(N)
    groups = []
    skipped = 0

    for i, r in enumerate(data):
        try:
            sig = np.array(r['signal_Normalized'], dtype=float)
            fp  = r['feature_points']
            bmi = r.get('BMI', 23.0)
            sbp = r['SBP']
            dbp = r['DBP']
            age = r['age']

            F[i] = extract_one(sig, fp, bmi, sbp, dbp)
            Y[i] = age
            groups.append(r['signal_id'].split('_')[0])

        except Exception as e:
            skipped += 1
            groups.append('skip')

    if skipped:
        print(f"  Skipped {skipped} records due to errors")

    return F, Y, groups


# ── Quick self-test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import json
    from scipy.stats import pearsonr

    print("Loading dataset …")
    with open('Post-Processing_DataSet.json') as f:
        data = json.load(f)

    print(f"Extracting features for {len(data)} records …")
    F, Y, groups = extract_dataset(data)

    print(f"\nFeature matrix: {F.shape}")
    print(f"Age range: {Y.min():.0f}–{Y.max():.0f}  mean={Y.mean():.1f}")
    print(f"\nAll 27 feature correlations with age:")
    print(f"{'#':>3}  {'Name':<25}  {'r':>7}")
    print("─" * 42)
    for i, name in enumerate(ALL_FEAT_NAMES):
        r, _ = pearsonr(F[:, i], Y)
        bar = '█' * int(abs(r) * 20)
        sign = '+' if r >= 0 else '-'
        print(f"{i:>3}  {name:<25}  {sign}{abs(r):.3f}  {bar}")

    print(f"\nNaN/Inf check: {np.any(~np.isfinite(F))}")
    print("\nDone.")