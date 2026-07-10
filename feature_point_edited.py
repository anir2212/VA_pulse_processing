"""
feature_point_values.py
========================
Extracts h1-h5 feature point values from the raw signal,
then averages across all cycles per subject.

Output: one record per subject (not per beat).
"""

import json
import numpy as np
from collections import defaultdict

JSON_PATH   = "Post-Processing_DataSet.json"
OUTPUT_PATH = "feature_point_values_final.json"

with open(JSON_PATH) as f:
    data = json.load(f)

# Group beats by subject
subjects = defaultdict(list)
for r in data:
    subject_id = r["signal_id"].rsplit("_", 1)[0]
    sig = np.array(r["signal"], dtype=float)
    fp  = r["feature_points"]

    vals = [float(sig[int(fp[i])]) for i in range(5)]

    subjects[subject_id].append({
        "age":  r["age"],
        "sex":  r["Sex"],
        "SBP":  r["SBP"],
        "DBP":  r["DBP"],
        "h1":   vals[0],
        "h2":   vals[1],
        "h3":   vals[2],
        "h4":   vals[3],
        "h5":   vals[4] - vals[3],
        "fp4":  vals[4]   # rebound = H5 - H4
    })

# Average across cycles per subject
output = []
for subject_id, cycles in subjects.items():
    n = len(cycles)
    avg = {
        "signal_id":  subject_id,
        "n_cycles":   n,
        "age":        cycles[0]["age"],
        "sex":        cycles[0]["sex"],
        "SBP":        cycles[0]["SBP"],
        "DBP":        cycles[0]["DBP"],
        "h1":         round(np.mean([c["h1"] for c in cycles]), 6),
        "h2":         round(np.mean([c["h2"] for c in cycles]), 6),
        "h3":         round(np.mean([c["h3"] for c in cycles]), 6),
        "h4":         round(np.mean([c["h4"] for c in cycles]), 6),
        "h5":         round(np.mean([c["h5"] for c in cycles]), 6),
        "fp4":        round(np.mean([c["fp4"] for c in cycles]), 6),
        # Standard deviations across cycles (beat-to-beat variability)
        "h1_std":     round(np.std([c["h1"] for c in cycles]), 6),
        "h2_std":     round(np.std([c["h2"] for c in cycles]), 6),
        "h3_std":     round(np.std([c["h3"] for c in cycles]), 6),
        "h4_std":     round(np.std([c["h4"] for c in cycles]), 6),
        "h5_std":     round(np.std([c["h5"] for c in cycles]), 6),
        "fp4_std":    round(np.std([c["fp4"] for c in cycles]), 6),
    }
    output.append(avg)

# Sort by subject ID
output.sort(key=lambda x: x["signal_id"])

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"Saved {len(output)} subjects to {OUTPUT_PATH}")
print(f"(averaged from {len(data)} total beats, "
      f"{len(data)/len(output):.1f} beats/subject on average)")

# Quick preview
print(f"\n{'subject_id':<12} {'n':>3} {'age':>4} {'sex':>7} | "
      f"{'h1':>8} {'h2':>8} {'h3':>8} {'h4':>8} {'h5':>8}")
print("─" * 75)
for r in output[:10]:
    print(f"{r['signal_id']:<12} {r['n_cycles']:>3} {r['age']:>4} "
          f"{r['sex']:>7} | {r['h1']:>8.4f} {r['h2']:>8.4f} "
          f"{r['h3']:>8.4f} {r['h4']:>8.4f} {r['h5']:>8.4f}")