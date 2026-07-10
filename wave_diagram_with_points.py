"""
signal_wave_diagrams.py
========================
Generates a PDF of waveform diagrams with annotated feature points.

Feature point mapping:
    fp[0] = systolic peak       (red)
    fp[1] = isthmus/shoulder    (orange)
    fp[2] = pre-dicrotic        (green)
    fp[3] = dicrotic wave       (blue)
    fp[4] = rebound             (purple)
"""

from reportlab.platypus import (
    SimpleDocTemplate,
    PageBreak,
    Paragraph,
    Spacer,
    Image,
)
from reportlab.lib.styles import getSampleStyleSheet

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import os

JSON_PATH1 = "Post-Processing_DataSet.json"
OUTPUT_PDF = "signal_wave_diagrams_final.pdf"

# Feature point colours and labels
FP_STYLES = [
    ("fp0 — systolic peak",    "red"),
    ("fp1 — isthmus",          "orange"),
    ("fp2 — pre-dicrotic",     "green"),
    ("fp3 — dicrotic wave",    "royalblue"),
    ("fp4 — rebound",          "purple"),
]


def plot_waveform(signal, feature_points, signal_id):
    fig, ax = plt.subplots(figsize=(7, 2.5))
    ax.plot(signal, color="steelblue", linewidth=1.2, zorder=1)

    for i, (fp_idx, (label, color)) in enumerate(
        zip(feature_points, FP_STYLES)
    ):
        fp_idx = int(fp_idx)
        val    = signal[fp_idx]
        # Vertical dashed line
        ax.axvline(fp_idx, color=color, linestyle="--", linewidth=0.8,
                   alpha=0.6, zorder=2)
        # Marker dot
        ax.scatter(fp_idx, val, color=color, s=40, zorder=3,
                   edgecolors="white", linewidths=0.5)
        # Label above/below alternating to avoid overlap
        offset = 0.05 if i % 2 == 0 else -0.10
        ax.text(fp_idx, val + offset, f"fp{i}", fontsize=6,
                color=color, ha="center", va="bottom", fontweight="bold")

    ax.set_title(f"Signal ID: {signal_id}", fontsize=9)
    ax.set_xlabel("Sample", fontsize=8)
    ax.set_ylabel("Amplitude (norm)", fontsize=8)
    ax.tick_params(labelsize=7)

    # Legend
    legend_handles = [
        mpatches.Patch(color=color, label=label)
        for label, color in FP_STYLES
    ]
    ax.legend(handles=legend_handles, fontsize=5.5, loc="upper right",
              ncol=2, framealpha=0.7)

    plt.tight_layout()
    return fig


def main():
    with open(JSON_PATH1, "r") as f:
        data = json.load(f)

    doc      = SimpleDocTemplate(OUTPUT_PDF)
    styles   = getSampleStyleSheet()
    elements = [Paragraph("Wave Diagrams — Annotated Feature Points",
                           styles["Title"])]

    for i, record in enumerate(data):
        signal_id     = record["signal_id"]
        signal        = record["signal_Normalized"]
        feature_points = record["feature_points"]

        fig = plot_waveform(signal, feature_points, signal_id)

        img_path = f"{signal_id}.png"
        fig.savefig(img_path, dpi=150)
        plt.close(fig)

        # Metadata line
        meta = (f"Age: {record['age']}  |  Sex: {record['Sex']}  |  "
                f"BMI: {record['BMI']}  |  SBP: {record['SBP']}  |  "
                f"DBP: {record['DBP']}  |  "
                f"fp values: "
                + "  ".join(
                    [f"fp{j}={signal[int(feature_points[j])]:.3f}"
                     for j in range(5)]
                ))

        elements.append(Paragraph(f"Signal ID: {signal_id}",
                                   styles["Heading2"]))
        elements.append(Paragraph(meta, styles["Normal"]))
        elements.append(Spacer(1, 4))
        elements.append(Image(img_path, width=450, height=160))
        elements.append(Spacer(1, 8))

        if i < len(data) - 1:
            elements.append(PageBreak())

    doc.build(elements)

    for record in data:
        img_path = f"{record['signal_id']}.png"
        if os.path.exists(img_path):
            os.remove(img_path)

    print(f"Generated {OUTPUT_PDF} with {len(data)} waveform diagrams.")


if __name__ == "__main__":
    main()