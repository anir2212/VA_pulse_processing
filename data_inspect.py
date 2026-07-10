import json
import numpy as np

JSON_PATH = "Post-Processing_DataSet.json"
OUTPUT_PATH = "feature_point_values.json"

with open(JSON_PATH) as f:
    data = json.load(f)

output = []

for r in data:
    sig = np.array(r["signal"], dtype=float)
    fp = r["feature_points"]

    vals = [float(sig[int(fp[i])]) for i in range(5)]

    output.append({
        "signal_id": r["signal_id"],
        "age": r["age"],
        "sex": r["Sex"],
        "SBP": r["SBP"],
        "DBP": r["DBP"],
        "h1": vals[0],
        "h2": vals[1],
        "h3": vals[2],
        "h4": vals[3],
        "h5": vals[4] - vals[3]
    })

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"Saved {len(output)} records to {OUTPUT_PATH}")