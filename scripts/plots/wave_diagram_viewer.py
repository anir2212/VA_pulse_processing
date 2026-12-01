from reportlab.platypus import (
    SimpleDocTemplate,
    PageBreak,
    Paragraph,
    Spacer,
    Image,
)
from reportlab.lib.styles import getSampleStyleSheet

import matplotlib.pyplot as plt
import json
import os
from collections import defaultdict


# Path to your JSON file
JSON_PATH1 = "Post-Processing_DataSet.json"
JSON_PATH2 = "Original_Dataset-2.json"

# Output PDFs
OUTPUT_PDF = "Post_processing_waveforms.pdf"
OUTPUT_PDF_BY_PATIENT = "Post_processing_waveforms_by_patient.pdf"


def get_patient_id(signal_id):
    return signal_id.rsplit("_", 1)[0]


def main():
    # Load JSON data
    with open(JSON_PATH1, "r") as f:
        data = json.load(f)

    # Create PDF document
    doc = SimpleDocTemplate(OUTPUT_PDF)
    styles = getSampleStyleSheet()

    elements = [
        Paragraph("Wave Diagrams by Signal ID", styles["Title"])
    ]

    # Generate waveform for each signal
    for i, record in enumerate(data):
        
        signal_id = record["signal_id"]


        signal = record["signal_Normalized"]
        

        # Create waveform plot
        plt.figure(figsize=(7, 2.5))
        plt.plot(signal)
        plt.title(f"Signal ID: {signal_id}")
        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.tight_layout()

        # Save temporary image
        img_path = f"{signal_id}.png"
        plt.savefig(img_path, dpi=150)
        plt.close()

        # Add to PDF
        elements.append(
            Paragraph(f"Signal ID: {signal_id}", styles["Heading2"])
        )
        elements.append(
            Image(img_path, width=450, height=160)
        )
        elements.append(Spacer(1, 8))

        # Page break between signals
        if i < len(data) - 1:
            elements.append(PageBreak())

    # Build PDF
    doc.build(elements)

    # Optional cleanup of temporary PNGs
    for record in data:
        signal_id = record["signal_id"]
        img_path = f"{signal_id}.png"
        if os.path.exists(img_path):
            os.remove(img_path)

    print(
        f"Generated {OUTPUT_PDF} with {len(data)} waveform diagrams."
    )


def generate_by_patient():
    # Load JSON data
    with open(JSON_PATH1, "r") as f:
        data = json.load(f)

    # Group records by patient id (signal_id minus the trailing wave index)
    patients = defaultdict(list)
    for record in data:
        patients[get_patient_id(record["signal_id"])].append(record)

    patient_ids = sorted(patients.keys())

    # Create PDF document
    doc = SimpleDocTemplate(OUTPUT_PDF_BY_PATIENT)
    styles = getSampleStyleSheet()

    elements = [
        Paragraph("Combined Wave Diagrams by Patient", styles["Title"])
    ]

    img_paths = []

    for i, patient_id in enumerate(patient_ids):
        records = patients[patient_id]

        # Concatenate all of this patient's waveforms side by side so they
        # read as one continuous signal instead of overlapping on the same
        # x-axis range.
        plt.figure(figsize=(7, 3.5))
        offset = 0
        for record in records:
            signal = record["signal_Normalized"]
            x = range(offset, offset + len(signal))
            plt.plot(x, signal, label=record["signal_id"])
            offset += len(signal)
        plt.title(f"Patient: {patient_id} ({len(records)} waves)")
        plt.xlabel("Sample")
        plt.ylabel("Amplitude")
        plt.legend(fontsize=6, loc="upper right")
        plt.tight_layout()

        # Save temporary image
        img_path = f"patient_{patient_id}.png"
        plt.savefig(img_path, dpi=150)
        plt.close()
        img_paths.append(img_path)

        # Add to PDF
        elements.append(
            Paragraph(f"Patient: {patient_id}", styles["Heading2"])
        )
        elements.append(
            Image(img_path, width=450, height=225)
        )
        elements.append(Spacer(1, 8))

        # Page break between patients
        if i < len(patient_ids) - 1:
            elements.append(PageBreak())

    # Build PDF
    doc.build(elements)

    # Optional cleanup of temporary PNGs
    for img_path in img_paths:
        if os.path.exists(img_path):
            os.remove(img_path)

    print(
        f"Generated {OUTPUT_PDF_BY_PATIENT} with {len(patient_ids)} patient diagrams."
    )


if __name__ == "__main__":
    main()
    #generate_by_patient()