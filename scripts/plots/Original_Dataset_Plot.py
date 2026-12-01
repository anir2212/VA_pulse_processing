import json
import matplotlib.pyplot as plt

with open("Original_DataSet-2.json") as f:
    data = json.load(f)

signal = data[0]["signal"]

plt.figure(figsize=(15, 4))
plt.plot(signal, linewidth=0.5, color="teal")
plt.title("PPG Signal — 0016157")
plt.xlabel("Sample index")
plt.ylabel("Amplitude")
plt.tight_layout()
plt.savefig("waveform.png", dpi=150)  # or plt.show() if running locally
plt.show()