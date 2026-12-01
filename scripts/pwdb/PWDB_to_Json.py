"""
PWDB .mat → Tang et al. JSON Format Converter
==============================================
Extracts radial artery pressure waveforms from pwdb_data.mat and outputs
them in the same JSON format used by Tang et al. (2025).

Tang et al. JSON format (raw waveform file):
{
    "signal_id": "0016157",
    "age": 20,
    "sex": "male" | "female",
    "BMI": 17.0,
    "SBP": 124,
    "DBP": 82,
    "signal": [[cycle1_sample1, ...], [cycle2_sample1, ...], ...]
}

PWDB field mapping (from pwdb_data.mat documentation):
    data.waves.P_Radial          → signal  (radial artery pressure, mmHg)
    data.haemods.age             → age
    data.haemods.SBP             → SBP  (brachial systolic BP, mmHg)
    data.haemods.DBP             → DBP  (brachial diastolic BP, mmHg)
    data.config.age              → age (cross-check)
    data.haemods.PWV_cf          → cfPWV  (ground truth label)

Notes:
  - PWDB has no sex or BMI fields (all virtual subjects, no demographics).
    Sex is set to "unknown" and BMI to null unless you supply a mapping file.
  - The "signal" field in Tang et al. stores ~10 individual pulse cycles.
    PWDB stores one continuous multi-cycle waveform per subject.
    This script segments it into individual cycles using onset_times.
  - PWDB pressure is already in mmHg — no unit conversion needed.
  - Signal values are kept as raw mmHg floats (Tang et al. raw file format).
    A separate "processed" JSON with normalised [0-1] signals is also written.

Usage:
    python pwdb_to_json.py --mat_file /path/to/pwdb_data.mat

Optional flags:
    --output_dir   Where to save JSON files (default: ./output)
    --max_subjects Number of subjects to extract (default: all)
    --age_filter   Only extract subjects of this age e.g. --age_filter 45
    --processed    Also write a processed (normalised) JSON file
    --explore      Just print the .mat file structure and exit
"""

import argparse
import json
import os
import sys
import numpy as np
from scipy.signal import savgol_filter


# ─────────────────────────────────────────────────────────────
# .MAT LOADING  (handles v5 and v7.3/HDF5)
# ─────────────────────────────────────────────────────────────

def load_mat_smart(path):
    """
    Try scipy.io.loadmat first (MATLAB v5).
    Fall back to h5py if the file is MATLAB v7.3 (HDF5).
    Returns (data, format_string).
    """
    print(f"Loading: {path}")
    try:
        import scipy.io as sio
        mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        # scipy returns __version__ etc for v5; check for our key
        if "data" not in mat:
            raise KeyError("'data' key not found — may be v7.3 format")
        print("  Format: MATLAB v5")
        return mat["data"], "v5"
    except Exception as e:
        msg = str(e).lower()
        if any(x in msg for x in ["hdf", "version", "matlab", "key"]):
            print(f"  v5 load failed ({e}), trying HDF5 (v7.3)...")
            try:
                import h5py
            except ImportError:
                sys.exit(
                    "ERROR: Your .mat file is MATLAB v7.3 (HDF5).\n"
                    "Install h5py:  pip install h5py\n"
                )
            f = h5py.File(path, "r")
            print("  Format: MATLAB v7.3 / HDF5")
            return f["data"], "hdf5"
        raise


def explore_mat(path):
    """Print .mat structure to help diagnose field names."""
    data, fmt = load_mat_smart(path)
    print(f"\n{'='*60}")
    print(f"File format: {fmt}")
    print(f"{'='*60}")

    if fmt == "v5":
        def _show(obj, indent=0):
            pad = "  " * indent
            if hasattr(obj, "_fieldnames"):
                for field in obj._fieldnames:
                    val = getattr(obj, field)
                    if hasattr(val, "_fieldnames"):
                        print(f"{pad}[{field}]  struct  fields={val._fieldnames}")
                        if indent < 2:
                            _show(val, indent + 1)
                    elif isinstance(val, np.ndarray):
                        print(f"{pad}[{field}]  ndarray  shape={val.shape}  "
                              f"dtype={val.dtype}")
                    else:
                        print(f"{pad}[{field}]  {type(val).__name__}")
        _show(data)
    else:
        import h5py
        def _show_hdf5(obj, indent=0):
            pad = "  " * indent
            for k in list(obj.keys())[:30]:   # cap at 30 keys per level
                item = obj[k]
                if isinstance(item, h5py.Dataset):
                    print(f"{pad}[{k}]  Dataset  shape={item.shape}  "
                          f"dtype={item.dtype}")
                elif isinstance(item, h5py.Group):
                    print(f"{pad}[{k}]  Group  ({len(item)} items)")
                    if indent < 2:
                        _show_hdf5(item, indent + 1)
        _show_hdf5(data)


# ─────────────────────────────────────────────────────────────
# DATA EXTRACTION
# ─────────────────────────────────────────────────────────────

def safe_array(val):
    """Convert any scalar/array/mat-struct to a flat numpy array."""
    arr = np.atleast_1d(np.array(val, dtype=float)).flatten()
    return arr


def unwrap_struct(obj):
    """
    When scipy loads a MATLAB struct with squeeze_me=True, nested structs
    sometimes come back wrapped in a 0-d or (1,) numpy object array instead
    of being returned directly. This unwraps them back to the actual struct.

    Handles three cases:
      Case 1: obj is already a struct with _fieldnames  → return as-is
      Case 2: obj is a 0-d object array wrapping a struct  → obj[()]
      Case 3: obj is a (1,) or (1,1) object array          → obj.flat[0]
    """
    if hasattr(obj, "_fieldnames"):
        return obj                          # already unwrapped
    if isinstance(obj, np.ndarray):
        if obj.shape == ():
            return obj[()]                  # 0-d array
        if obj.size == 1:
            return obj.flat[0]              # (1,) or (1,1) array
    return obj                              # return whatever it is


def extract_field_from_struct_array(struct_array, field_name):
    """
    Extract a field from a (N,) array of mat_structs — one struct per subject.
    This is the actual PWDB storage pattern confirmed from the real file:
        data.haemods  →  shape (4374,)  array of structs
        data.haemods[i].age  →  scalar value for subject i
    Returns a flat 1D numpy array of length N.
    """
    values = []
    for i in range(len(struct_array)):
        val = getattr(struct_array[i], field_name, None)
        if val is None:
            values.append(np.nan)
        else:
            values.append(float(np.atleast_1d(val).flatten()[0]))
    return np.array(values)


def extract_wave_from_struct_array(struct_array, field_name):
    """
    Extract a waveform field from a (N,) array of mat_structs.
    Each struct element contains a 1D waveform array.
    Returns a 2D numpy array of shape (N, n_samples).
    """
    waves = []
    for i in range(len(struct_array)):
        val = getattr(struct_array[i], field_name, None)
        if val is None:
            waves.append(None)
        else:
            waves.append(np.array(val).flatten())
    # Pad to same length if needed (should all be equal in PWDB)
    lengths = [len(w) for w in waves if w is not None]
    n_samples = max(lengths) if lengths else 0
    result = np.zeros((len(waves), n_samples))
    for i, w in enumerate(waves):
        if w is not None:
            result[i, :len(w)] = w
    return result


def extract_v5(data, max_subjects=None, age_filter=None, site="Radial"):
    """
    Extract fields from scipy-loaded MATLAB v5 struct.

    Confirmed PWDB structure (from real file inspection):
        data               — mat_struct
        data.waves         — mat_struct  containing waveform fields
        data.haemods       — ndarray shape (4374,) of mat_structs, one per subject
        data.haemods[i].age, .SBP_b, .PWV_cf etc  — per-subject scalar values
        data.waves.P_<site> — ndarray shape (n_samples, 4374) or (4374, n_samples)
          e.g. P_Radial (radial artery, wrist) or P_Digital (finger)
    """

    # ── Unwrap top-level struct ────────────────────────────────
    data  = unwrap_struct(data)
    waves = unwrap_struct(data.waves)

    # ── Sampling frequency ─────────────────────────────────────
    fs = int(np.atleast_1d(waves.fs).flatten()[0])
    print(f"  Sampling frequency: {fs} Hz")

    # ── Show available P_ wave fields ──────────────────────────
    if hasattr(waves, "_fieldnames"):
        p_fields = [f for f in waves._fieldnames if f.startswith("P_")]
        print(f"  Available P_ wave fields: {p_fields}")

    # ── Pressure waveforms at the requested site ────────────────
    # waves.P_<site> is a 2D array (n_samples × n_subjects) or (n_subjects × n_samples)
    P_raw = None
    candidates = [f"P_{site}", f"P_{site.lower()}",
                  f"P_{site}_l", f"P_{site}_r",
                  f"P_{site.lower()}_l", f"P_{site.lower()}_r"]
    for candidate in candidates:
        if hasattr(waves, candidate):
            P_raw = np.array(getattr(waves, candidate))
            print(f"  P_raw raw shape before any transpose: {P_raw.shape}")
            print(f"  Using '{site}' pressure field: '{candidate}'  "
                  f"raw shape={P_raw.shape}")
            break
    if P_raw is None:
        available = waves._fieldnames if hasattr(waves, "_fieldnames") else "unknown"
        raise AttributeError(
            f"Cannot find '{site}' pressure field (tried {candidates}).\n"
            f"Available wave fields: {available}\n"
            f"Run --explore to inspect your file."
        )

    # Ensure shape (n_subjects, n_samples) — PWDB stores as (n_samples, n_subjects)
    if P_raw.ndim == 1:
        P_raw_list = [np.array(P_raw[i]).flatten() for i in range(len(P_raw))]
        P_raw = P_raw_list
        #print(f" Radial pressure loaded as 1D array, reshaped to {P_raw.shape}")
    elif P_raw.shape[0] > P_raw.shape[1]:
        P_raw = P_raw.T
    #print(f"  Radial pressure shape: {P_raw.shape}  (subjects × samples)")

    # ── Onset times ────────────────────────────────────────────
    onset_times = None
    try:
        ot = unwrap_struct(waves.onset_times)
        ot_raw = getattr(ot, f"P_{site}")
        print(f"  ot_raw type: {type(ot_raw)}")
        print(f"  ot_raw shape: {np.array(ot_raw).shape}")
        print(f"  ot_raw[0]: {ot_raw[0]}")
        print(f"  ot_raw[0] type: {type(ot_raw[0])}")
        onset_times = [np.array(ot_raw[i]).flatten() for i in range(len(ot_raw))]
        print(f"  Onset times loaded for {len(onset_times)} subjects")
        print(f"  Subject 0 onsets: {onset_times[0]}")
    except AttributeError as e:
        print(f"  Warning: onset_times.P_Radial not found — {e} — will use peak detection")

    # ── Haemodynamic parameters ────────────────────────────────
    # CONFIRMED: data.haemods is shape (4374,) — array of structs, one per subject
    # Access pattern: data.haemods[i].field_name
    haemods_arr = data.haemods
    print(f"  haemods type: {type(haemods_arr)}  shape: {haemods_arr.shape}")

    # Show available fields from first subject
    first = haemods_arr[0]
    if hasattr(first, "_fieldnames"):
        print(f"  haemods fields: {first._fieldnames[:12]} ...")

    # Extract each field across all subjects using the confirmed pattern
    ages  = extract_field_from_struct_array(haemods_arr, "age")
    sbp   = extract_field_from_struct_array(haemods_arr, "SBP_b")   # brachial SBP
    dbp   = extract_field_from_struct_array(haemods_arr, "DBP_b")   # brachial DBP

    cfpwv = None
    try:
        cfpwv = extract_field_from_struct_array(haemods_arr, "PWV_cf")
        print(f"  cfPWV range: {np.nanmin(cfpwv):.2f} – {np.nanmax(cfpwv):.2f} m/s")
    except Exception:
        print("  Note: PWV_cf not found")

    # Optional fields — use .get-style check on first subject
    def _try_extract(field):
        if hasattr(haemods_arr[0], field):
            return extract_field_from_struct_array(haemods_arr, field)
        return None

    hr   = _try_extract("HR")
    mbp  = _try_extract("MBP_b")    # brachial MBP
    pp   = _try_extract("PP_b")     # brachial pulse pressure
    ai   = _try_extract("AI_b")     # augmentation index at brachial
    lvet = _try_extract("LVET")

    n_total = len(ages)
    print(f"  Total virtual subjects: {n_total}")
    print(f"  Age groups: {sorted(np.unique(ages.astype(int)).tolist())}")

    return {
        "P_raw": P_raw, "fs": fs, "onset_times": onset_times,
        "ages": ages, "sbp": sbp, "dbp": dbp, "cfpwv": cfpwv,
        "hr": hr, "mbp": mbp, "pp": pp, "ai": ai, "lvet": lvet,
        "n_total": n_total,
    }


def extract_hdf5(data, max_subjects=None, age_filter=None, site="Radial"):
    """Extract fields from h5py-loaded MATLAB v7.3 file."""
    import h5py

    waves = data["waves"]
    fs = int(np.array(waves["fs"]).flatten()[0])
    print(f"  Sampling frequency: {fs} Hz")

    # Find pressure field at the requested site
    P_raw = None
    for candidate in [f"P_{site}", f"P_{site.lower()}",
                       f"P_{site}_l", f"P_{site}_r"]:
        if candidate in waves:
            P_raw = np.array(waves[candidate]).T   # HDF5 is column-major
            print(f"  Found '{site}' pressure as: {candidate}")
            break
    if P_raw is None:
        wave_keys = [k for k in waves.keys() if k.startswith("P_")]
        raise KeyError(
            f"Cannot find '{site}' pressure. Available P_ fields: {wave_keys}"
        )

    if P_raw.shape[0] > P_raw.shape[1]:
        P_raw = P_raw.T
    print(f"  Radial pressure shape: {P_raw.shape}")

    hd = data["haemods"]
    ages  = np.array(hd["age"]).flatten()
    sbp   = np.array(hd["SBP"]).flatten()
    dbp   = np.array(hd["DBP"]).flatten()

    cfpwv = np.array(hd["PWV_cf"]).flatten() if "PWV_cf" in hd else None
    hr    = np.array(hd["HR"]).flatten()     if "HR"     in hd else None
    mbp   = np.array(hd["MBP"]).flatten()    if "MBP"    in hd else None
    pp    = np.array(hd["PP"]).flatten()     if "PP"     in hd else None
    ai    = np.array(hd["AI"]).flatten()     if "AI"     in hd else None
    lvet  = np.array(hd["LVET"]).flatten()   if "LVET"   in hd else None

    # Onset times
    onset_times = None
    try:
        ot = data["waves"]["onset_times"]
        for candidate in [site, f"P_{site}", site.lower()]:
            if candidate in ot:
                onset_times = np.array(ot[candidate])
                break
    except Exception:
        pass

    n_total = len(ages)
    print(f"  Total virtual subjects: {n_total}")

    return {
        "P_raw": P_raw,
        "fs": fs,
        "onset_times": onset_times,
        "ages": ages,
        "sbp": sbp,
        "dbp": dbp,
        "cfpwv": cfpwv,
        "hr": hr,
        "mbp": mbp,
        "pp": pp,
        "ai": ai,
        "lvet": lvet,
        "n_total": n_total,
    }


# ─────────────────────────────────────────────────────────────
# CYCLE SEGMENTATION
# ─────────────────────────────────────────────────────────────

def segment_cycles_onset(signal, onset_times_s, fs, max_cycles=10):
    """
    Segment a continuous waveform into individual cycles using onset times.
    onset_times_s : array of onset times in seconds
    Returns list of 1D arrays, one per cycle.
    """
    onset_samples = np.round(onset_times_s * fs).astype(int)
    onset_samples = onset_samples[onset_samples < len(signal)]

    cycles = []
    for i in range(len(onset_samples) - 1):
        start = onset_samples[i]
        end   = onset_samples[i + 1]
        if end - start > 10:   # sanity: at least 10 samples
            cycles.append(signal[start:end])
        if len(cycles) >= max_cycles:
            break
    return cycles


def segment_cycles_peaks(signal, fs, max_cycles=10):
    """
    Fallback cycle segmentation using systolic peak detection.
    Estimates cycle length from heart rate, then finds onsets as
    the minimum just before each systolic peak.
    """
    from scipy.signal import find_peaks

    # Smooth first
    sg = savgol_filter(signal, window_length=51, polyorder=3)

    # Minimum expected cycle length: 400 ms (150 bpm max)
    min_dist = int(0.4 * fs)
    peaks, _ = find_peaks(sg, distance=min_dist, prominence=np.std(sg) * 0.5)

    if len(peaks) < 2:
        # Just return the whole signal as one "cycle"
        return [signal]

    # Find onset (minimum) in window before each peak
    search_back = int(0.15 * fs)   # look 150ms before peak
    onsets = []
    for p in peaks:
        start = max(0, p - search_back)
        local_min = start + np.argmin(sg[start:p])
        onsets.append(local_min)

    cycles = []
    for i in range(len(onsets) - 1):
        cycles.append(signal[onsets[i]:onsets[i + 1]])
        if len(cycles) >= max_cycles:
            break
    return cycles


# ─────────────────────────────────────────────────────────────
# TANG ET AL. PREPROCESSING
# ─────────────────────────────────────────────────────────────

def sg_filter(signal, window=51, polyorder=3):
    if window % 2 == 0:
        window += 1
    return savgol_filter(signal, window_length=window, polyorder=polyorder)


def remove_baseline(signal):
    bl = np.linspace(signal[0], signal[-1], len(signal))
    return signal - bl


def normalise_01(signal):
    lo, hi = signal.min(), signal.max()
    if hi - lo < 1e-10:
        return np.zeros_like(signal)
    return (signal - lo) / (hi - lo)


def preprocess_cycle(cycle):
    """Apply Tang et al. preprocessing to a single cycle."""
    sg       = sg_filter(cycle)
    detrend  = remove_baseline(sg)
    norm     = normalise_01(detrend)
    return norm


# ─────────────────────────────────────────────────────────────
# BUILD JSON RECORDS
# ─────────────────────────────────────────────────────────────

def build_records(extracted, max_subjects=None, age_filter=None,
                  include_processed=False, max_cycles=10):
    """
    Convert extracted arrays into Tang et al.-style JSON records.

    raw_records       : signal = raw mmHg values per cycle (mirrors Tang raw file)
    processed_records : signal = normalised [0-1] values per cycle
    """
    P_raw        = extracted["P_raw"]
    fs           = extracted["fs"]
    onset_times  = extracted["onset_times"]
    ages         = extracted["ages"]
    sbp          = extracted["sbp"]
    dbp          = extracted["dbp"]
    cfpwv        = extracted["cfpwv"]
    hr           = extracted["hr"]
    mbp          = extracted["mbp"]
    pp           = extracted["pp"]
    ai           = extracted["ai"]
    lvet         = extracted["lvet"]
    n_total      = extracted["n_total"]

    
    

    # Apply filters
    indices = np.arange(n_total)
    if age_filter is not None:
        indices = indices[ages[indices] == age_filter]
        print(f"  Age filter {age_filter}y → {len(indices)} subjects")
    if max_subjects is not None:
        indices = indices[:max_subjects]
        print(f"  Capped at {max_subjects} subjects")

    raw_records  = []
    proc_records = []

    for rank, i in enumerate(indices):
        signal_full = P_raw[i]
        #print(f"  onset_times shape: {onset_times.shape}")
        #print(f"  onset_times[0]: {onset_times[0]}")
        #print(f"  onset_times[1]: {onset_times[1]}")

        """
        # ── Segment into cycles ─────────────────────────────
        if onset_times is not None:
            # onset_times may be (n_subjects, n_onsets) or (n_onsets,)
            ot_i = onset_times[i]
            ot_i = ot_i[~np.isnan(ot_i)]   # remove NaNs
            #print(f"  ot_i[:5]: {ot_i[:5]}")
            #print(f"  ot_i range: {ot_i.min():.4f} – {ot_i.max():.4f}")
            #print(f"  signal_full length: {len(signal_full)}")
            cycles = segment_cycles_onset(signal_full, ot_i, fs, max_cycles)
            #print(f"  cycles found: {len(cycles)}")

            
            cycles = segment_cycles_peaks(signal_full, fs, max_cycles)

        if len(cycles) == 0:
            #print(f"  Warning: no cycles extracted for subject {i} — skipping")
            continue
        """
        # ── Signal ID  (zero-padded 7-digit, matching Tang et al. format) ──
        signal_id = f"{i:07d}"

        # ── Common metadata fields ──────────────────────────
        age_val  = int(ages[i])
        sbp_val  = round(float(sbp[i]), 2)
        dbp_val  = round(float(dbp[i]), 2)

        # PWDB has no sex or BMI — mark as unknown
        # If you have a supplementary mapping file, add it here
        sex_val  = "unknown"
        bmi_val  = None

        # Ground truth fields (extra, beyond Tang et al.)
        extra = {}
        if cfpwv  is not None: extra["cfPWV_ms"]    = round(float(cfpwv[i]),  4)
        if hr     is not None: extra["HR_bpm"]       = round(float(hr[i]),     2)
        if mbp    is not None: extra["MBP_mmHg"]     = round(float(mbp[i]),    2)
        if pp     is not None: extra["PP_mmHg"]      = round(float(pp[i]),     2)
        if ai     is not None: extra["AI_pct"]       = round(float(ai[i]),     4)
        if lvet   is not None: extra["LVET_ms"]      = round(float(lvet[i]),   2)

        # ── RAW record  (mmHg, mirrors Tang et al. raw JSON) ──
        
      
        cycles = [signal_full]

        raw_signal = [
            [round(float(v), 6) for v in cycle]
            for cycle in cycles
        ]
        raw_rec = {
            "signal_id": signal_id,
            "age":       age_val,
            "sex":       sex_val,
            "BMI":       bmi_val,
            "SBP":       sbp_val,
            "DBP":       dbp_val,
            "signal":    raw_signal,
            **extra
        }
        raw_records.append(raw_rec)

        # ── PROCESSED record  (normalised [0-1], mirrors Tang processed JSON) ──
        if include_processed:
            proc_signal = [
                [round(float(v), 6) for v in preprocess_cycle(cycle)]
                for cycle in cycles
            ]
            proc_rec = {
                "signal_id":        signal_id,
                "age":              age_val,
                "sex":              sex_val,
                "BMI":              bmi_val,
                "SBP":              sbp_val,
                "DBP":              dbp_val,
                "signal_normalised": proc_signal,
                **extra
            }
            proc_records.append(proc_rec)

        # Progress
        if (rank + 1) % 100 == 0 or (rank + 1) == len(indices):
            print(f"  Processed {rank + 1}/{len(indices)} subjects...", end="\r")

    print()   # newline after progress
    return raw_records, proc_records


# ─────────────────────────────────────────────────────────────
# SAVE JSON
# ─────────────────────────────────────────────────────────────

def save_json(records, path):
    """Save records to a JSON file with clean formatting."""
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  Saved: {path}  ({len(records)} records, {size_mb:.1f} MB)")


def save_jsonl(records, path):
    """
    Save as newline-delimited JSON (one record per line).
    More memory-efficient for large datasets; easier to stream.
    """
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"  Saved: {path}  ({len(records)} records, {size_mb:.1f} MB)")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Convert PWDB .mat file to Tang et al. JSON format"
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mat_file", type=str,
                      help="Path to pwdb_data.mat")
    mode.add_argument("--explore", type=str, metavar="MAT_FILE",
                      help="Print .mat structure and exit")

    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Directory to save JSON files (default: ./output)")
    parser.add_argument("--max_subjects", type=int, default=None,
                        help="Max subjects to extract (default: all ~4374)")
    parser.add_argument("--age_filter", type=int, default=None,
                        help="Only extract subjects of this age (25/35/45/55/65/75)")
    parser.add_argument("--processed", action="store_true",
                        help="Also write processed (normalised) JSON file")
    parser.add_argument("--jsonl", action="store_true",
                        help="Write .jsonl (one record per line) instead of JSON array")
    parser.add_argument("--max_cycles", type=int, default=10,
                        help="Max pulse cycles per subject (default: 10)")
    parser.add_argument("--site", type=str, default="Radial",
                        help="PWDB measurement site to extract, e.g. Radial "
                             "(wrist) or Digital (finger). Default: Radial")

    args = parser.parse_args()

    # ── Explore mode ──────────────────────────────────────────
    if args.explore:
        explore_mat(args.explore)
        return

    # ── Load ──────────────────────────────────────────────────
    data, fmt = load_mat_smart(args.mat_file)

    # ── Extract ───────────────────────────────────────────────
    print("\nExtracting fields...")
    if fmt == "v5":
        extracted = extract_v5(data, args.max_subjects, args.age_filter, args.site)
    else:
        extracted = extract_hdf5(data, args.max_subjects, args.age_filter, args.site)

    # ── Build records ─────────────────────────────────────────
    print("\nBuilding JSON records...")
    raw_recs, proc_recs = build_records(
        extracted,
        max_subjects   = args.max_subjects,
        age_filter     = args.age_filter,
        include_processed = args.processed,
        max_cycles     = args.max_cycles,
    )

    # ── Save ──────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"\nSaving to: {args.output_dir}/")

    suffix = f"_age{args.age_filter}" if args.age_filter else ""
    n_sfx  = f"_n{args.max_subjects}" if args.max_subjects else ""
    site_sfx = "" if args.site.lower() == "radial" else f"_{args.site.lower()}"

    raw_name  = f"pwdb_raw{site_sfx}{suffix}{n_sfx}"
    proc_name = f"pwdb_processed{site_sfx}{suffix}{n_sfx}"

    save_fn = save_jsonl if args.jsonl else save_json
    ext     = ".jsonl"  if args.jsonl else ".json"

    save_fn(raw_recs,  os.path.join(args.output_dir, raw_name  + ext))
    if args.processed and proc_recs:
        save_fn(proc_recs, os.path.join(args.output_dir, proc_name + ext))

    # ── Summary ───────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"Extraction complete")
    print(f"  Subjects extracted : {len(raw_recs)}")
    if raw_recs:
        sample = raw_recs[0]
        n_cyc  = len(sample["signal"])
        n_samp = len(sample["signal"][0])
        print(f"  Cycles per subject : {n_cyc}")
        print(f"  Samples per cycle  : {n_samp}")
        print(f"\nSample record (first subject):")
        preview = {k: v for k, v in sample.items() if k != "signal"}
        preview["signal"] = f"[[{n_cyc} cycles × {n_samp} samples]]"
        for k, v in preview.items():
            print(f"  {k:20s}: {v}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()