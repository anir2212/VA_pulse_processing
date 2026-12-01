"""
Radial vs Digital (Finger) Pulse Waveform Comparison
=====================================================
Compares, for the same simulated PWDB subject, the pressure waveform
measured at the radial artery (wrist) against the digital artery (finger),
produced by PWDB_to_Json.py --site Radial / --site Digital.

Both output/pwdb_raw.json (radial) and output/pwdb_raw_digital.json (digital)
were built from the same pwdb_data.mat with no subject filtering, so records
at the same list index / signal_id refer to the same virtual patient.

Usage:
    # Side-by-side plot for one patient
    python compare_radial_digital.py --signal_id 0000000

    # Random patient
    python compare_radial_digital.py --random

    # Population-level summary (amplitude ratio, peak delay, shape
    # correlation across all subjects) with a paired significance test
    python compare_radial_digital.py --summary

    # A multi-page PDF of N example patients, side by side
    python compare_radial_digital.py --examples 10
"""

import argparse
import json
import random

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

RADIAL_JSON  = "output/pwdb_raw.json"
DIGITAL_JSON = "output/pwdb_raw_digital.json"

# PWDB waveforms were extracted at this sampling frequency (see
# PWDB_to_Json.py extract_v5 -> "Sampling frequency: 500 Hz").
FS_HZ = 500


def load_data():
    with open(RADIAL_JSON) as f:
        radial = json.load(f)
    with open(DIGITAL_JSON) as f:
        digital = json.load(f)

    radial_by_id  = {r["signal_id"]: r for r in radial}
    digital_by_id = {r["signal_id"]: r for r in digital}

    common_ids = sorted(set(radial_by_id) & set(digital_by_id))
    if not common_ids:
        raise RuntimeError("No matching signal_id between radial and digital JSON files.")

    return radial_by_id, digital_by_id, common_ids


def get_cycle(record):
    """Each record's 'signal' is a list of cycles; PWDB extraction keeps one."""
    return np.array(record["signal"][0], dtype=float)


def resample_to_shape(signal, n_points=200):
    """Resample a single cycle onto a common [0, 1] cycle-fraction axis so
    two cycles of different sample length can be compared by shape alone."""
    x_orig = np.linspace(0, 1, len(signal))
    x_new  = np.linspace(0, 1, n_points)
    return np.interp(x_new, x_orig, signal)


def compute_metrics(radial_record, digital_record, fs=FS_HZ):
    radial  = get_cycle(radial_record)
    digital = get_cycle(digital_record)

    amp_radial  = float(radial.max() - radial.min())
    amp_digital = float(digital.max() - digital.min())

    peak_t_radial  = float(np.argmax(radial))  / fs
    peak_t_digital = float(np.argmax(digital)) / fs

    r_shape = resample_to_shape(radial)
    d_shape = resample_to_shape(digital)
    shape_corr = float(np.corrcoef(r_shape, d_shape)[0, 1])

    return {
        "amp_radial_mmHg":   amp_radial,
        "amp_digital_mmHg":  amp_digital,
        "amp_ratio":         amp_digital / amp_radial if amp_radial else np.nan,
        "peak_delay_ms":     (peak_t_digital - peak_t_radial) * 1000,
        "shape_corr":        shape_corr,
    }


# ─────────────────────────────────────────────────────────────
# SINGLE-PATIENT SIDE-BY-SIDE PLOT
# ─────────────────────────────────────────────────────────────

def plot_patient(signal_id, radial_record, digital_record, ax_pair=None):
    radial  = get_cycle(radial_record)
    digital = get_cycle(digital_record)
    metrics = compute_metrics(radial_record, digital_record)

    t_radial  = np.arange(len(radial))  / FS_HZ
    t_digital = np.arange(len(digital)) / FS_HZ

    if ax_pair is None:
        fig, (ax_raw, ax_shape) = plt.subplots(1, 2, figsize=(13, 4.5))
    else:
        ax_raw, ax_shape = ax_pair
        fig = ax_raw.figure

    # Left: raw pressure waveforms on their own time/amplitude scale
    ax_raw.plot(t_radial,  radial,  color="dodgerblue", linewidth=1.5, label="Radial (wrist)")
    ax_raw.plot(t_digital, digital, color="crimson",    linewidth=1.5, label="Digital (finger)")
    ax_raw.set_title("Raw pressure waveform")
    ax_raw.set_xlabel("Time (s)")
    ax_raw.set_ylabel("Pressure (mmHg)")
    ax_raw.grid(True, linestyle="--", alpha=0.5)
    ax_raw.legend(fontsize=8)

    # Right: normalised shape overlay (amplitude + cycle-fraction), so
    # morphology can be compared independent of absolute pressure/timing
    r_shape = resample_to_shape(radial)
    d_shape = resample_to_shape(digital)
    r_norm = (r_shape - r_shape.min()) / (r_shape.max() - r_shape.min())
    d_norm = (d_shape - d_shape.min()) / (d_shape.max() - d_shape.min())
    frac = np.linspace(0, 1, len(r_norm))

    ax_shape.plot(frac, r_norm, color="dodgerblue", linewidth=1.5, label="Radial (wrist)")
    ax_shape.plot(frac, d_norm, color="crimson",    linewidth=1.5, label="Digital (finger)")
    ax_shape.set_title("Normalised shape overlay")
    ax_shape.set_xlabel("Cycle fraction")
    ax_shape.set_ylabel("Normalised amplitude")
    ax_shape.grid(True, linestyle="--", alpha=0.5)
    ax_shape.legend(fontsize=8)

    metrics_txt = (
        f"Amplitude: radial {metrics['amp_radial_mmHg']:.1f} mmHg vs "
        f"digital {metrics['amp_digital_mmHg']:.1f} mmHg "
        f"(ratio {metrics['amp_ratio']:.2f})\n"
        f"Systolic peak delay (digital − radial): {metrics['peak_delay_ms']:.1f} ms\n"
        f"Shape correlation: {metrics['shape_corr']:.3f}"
    )

    age = radial_record.get("age", "?")
    fig.suptitle(
        f"Patient {signal_id}   (age {age})\n{metrics_txt}",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.82])
    return fig, metrics


# ─────────────────────────────────────────────────────────────
# POPULATION-LEVEL SUMMARY
# ─────────────────────────────────────────────────────────────

def run_summary(radial_by_id, digital_by_id, common_ids, out_path="output/radial_vs_digital_summary.pdf"):
    rows = []
    for sid in common_ids:
        m = compute_metrics(radial_by_id[sid], digital_by_id[sid])
        m["signal_id"] = sid
        rows.append(m)

    amp_ratio    = np.array([r["amp_ratio"] for r in rows])
    peak_delay   = np.array([r["peak_delay_ms"] for r in rows])
    shape_corr   = np.array([r["shape_corr"] for r in rows])
    amp_radial   = np.array([r["amp_radial_mmHg"] for r in rows])
    amp_digital  = np.array([r["amp_digital_mmHg"] for r in rows])

    # Paired test: is finger pulse amplitude systematically different from
    # radial for the same subjects?
    t_stat, p_val = stats.ttest_rel(amp_digital, amp_radial)

    print(f"Subjects compared: {len(rows)}")
    print(f"Amplitude (mmHg)   radial  mean={amp_radial.mean():.2f}  digital mean={amp_digital.mean():.2f}")
    print(f"Amplitude ratio (digital/radial)  mean={amp_ratio.mean():.3f}  sd={amp_ratio.std():.3f}")
    print(f"Systolic peak delay (ms)          mean={peak_delay.mean():.2f}  sd={peak_delay.std():.2f}")
    print(f"Shape correlation                 mean={shape_corr.mean():.3f}  sd={shape_corr.std():.3f}")
    print(f"Paired t-test on amplitude (digital vs radial): t={t_stat:.2f}, p={p_val:.3e}")

    with PdfPages(out_path) as pdf:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))

        axes[0, 0].hist(amp_ratio, bins=50, color="mediumseagreen", edgecolor="white")
        axes[0, 0].set_title("Amplitude ratio (digital / radial)")
        axes[0, 0].axvline(1.0, color="black", linestyle="--", linewidth=1)

        axes[0, 1].hist(peak_delay, bins=50, color="darkorange", edgecolor="white")
        axes[0, 1].set_title("Systolic peak delay, digital − radial (ms)")
        axes[0, 1].axvline(0.0, color="black", linestyle="--", linewidth=1)

        axes[1, 0].hist(shape_corr, bins=50, color="steelblue", edgecolor="white")
        axes[1, 0].set_title("Waveform shape correlation")

        axes[1, 1].scatter(amp_radial, amp_digital, s=4, alpha=0.3, color="crimson")
        lims = [min(amp_radial.min(), amp_digital.min()), max(amp_radial.max(), amp_digital.max())]
        axes[1, 1].plot(lims, lims, color="black", linestyle="--", linewidth=1)
        axes[1, 1].set_xlabel("Radial amplitude (mmHg)")
        axes[1, 1].set_ylabel("Digital amplitude (mmHg)")
        axes[1, 1].set_title("Radial vs digital amplitude")

        for ax in axes.flat:
            ax.grid(True, linestyle="--", alpha=0.4)

        fig.suptitle(
            f"Radial vs Digital Pulse Comparison  (n={len(rows)})\n"
            f"Paired t-test on amplitude: t={t_stat:.2f}, p={p_val:.2e}",
            fontsize=12, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Saved summary figures to: {out_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Compare radial vs digital (finger) PWDB pulse waveforms")
    parser.add_argument("--signal_id", type=str, help="Plot one specific patient (e.g. 0000000)")
    parser.add_argument("--random", action="store_true", help="Plot one random patient")
    parser.add_argument("--examples", type=int, default=0, help="Save a multi-page PDF of N example patients")
    parser.add_argument("--summary", action="store_true", help="Run population-level statistical summary")
    parser.add_argument("--out", type=str, default=None, help="Output path for single-patient plot (PNG)")
    args = parser.parse_args()

    radial_by_id, digital_by_id, common_ids = load_data()

    if args.summary:
        run_summary(radial_by_id, digital_by_id, common_ids)
        return

    if args.examples > 0:
        chosen = random.sample(common_ids, min(args.examples, len(common_ids)))
        out_path = "output/radial_vs_digital_examples.pdf"
        with PdfPages(out_path) as pdf:
            for sid in chosen:
                fig, _ = plot_patient(sid, radial_by_id[sid], digital_by_id[sid])
                pdf.savefig(fig)
                plt.close(fig)
        print(f"Saved {len(chosen)} example comparisons to: {out_path}")
        return

    if args.random:
        signal_id = random.choice(common_ids)
    elif args.signal_id:
        signal_id = args.signal_id
        if signal_id not in radial_by_id or signal_id not in digital_by_id:
            raise SystemExit(f"signal_id '{signal_id}' not found in both files.")
    else:
        signal_id = common_ids[0]

    fig, metrics = plot_patient(signal_id, radial_by_id[signal_id], digital_by_id[signal_id])
    out_path = args.out or f"output/radial_vs_digital_{signal_id}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
