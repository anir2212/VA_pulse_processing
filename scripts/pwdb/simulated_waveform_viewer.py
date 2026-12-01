import os
import re

import wfdb
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Folder containing the WFDB records (.hea and .dat files)
WFDB_FOLDER = "wfdb"

# Output PDF
OUTPUT_PDF = "radial_waveforms.pdf"

with PdfPages(OUTPUT_PDF) as pdf:

    # Iterate through every record
    for filename in sorted(os.listdir(WFDB_FOLDER)):
        if not filename.endswith(".hea"):
            continue

        record_name = os.path.join(WFDB_FOLDER, filename[:-4])

        # Load only channel 16 (Pressure)
        signals, fields = wfdb.rdsamp(record_name, channels=[16])
        header = wfdb.rdheader(record_name)

        # -------------------------
        # Extract age and sex
        # -------------------------
        age = "Unknown"
        gender = "Unknown"

        for comment in header.comments:
            match = re.search(
                r"<age>:\s*(\d+)\s*<sex>:\s*(male|female)",
                comment,
                re.IGNORECASE,
            )

            if match:
                age = match.group(1)
                gender = match.group(2).capitalize()
                break

        # -------------------------
        # Prepare plot
        # -------------------------
        fs = fields["fs"]
        time = np.arange(len(signals)) / fs

        unit = fields["units"][0].strip(",")
        sig_name = fields["sig_name"][0].strip(",")

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(time, signals[:, 0], color="dodgerblue", linewidth=1)

        ax.set_title(sig_name)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"Pressure ({unit})")
        ax.grid(True, linestyle="--", alpha=0.5)

        fig.suptitle(
            f"Record: {filename[:-4]}\nAge: {age}    Sex: {gender}",
            fontsize=14,
            fontweight="bold",
        )

        plt.tight_layout(rect=[0, 0, 1, 0.92])

        # Save this page to the PDF
        pdf.savefig(fig)
        plt.close(fig)

print(f"Finished! PDF saved as '{OUTPUT_PDF}'.")