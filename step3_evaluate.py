"""Step 3: compare our heart-rate estimates with the reference (manual count).

Reads recordings.csv, runs estimate_heart_rate on every video,
prints the error of each method and saves results.csv.
"""
import pandas as pd
from heart_rate import estimate_heart_rate

recordings = pd.read_csv("recordings.csv")
rows = []
for _, rec in recordings.iterrows():
    result = estimate_heart_rate(rec["video"])
    rows.append({
        "video": rec["video"],
        "person": rec["person"],
        "condition": rec["condition"],
        "reference_bpm": rec["reference_bpm"],
        "bpm_peaks": round(result["bpm_peaks"], 1),
        "bpm_fft": round(result["bpm_fft"], 1),
    })

results = pd.DataFrame(rows)
results["error_peaks"] = (results["bpm_peaks"] - results["reference_bpm"]).abs()
results["error_fft"] = (results["bpm_fft"] - results["reference_bpm"]).abs()
results.to_csv("results.csv", index=False)

print(results.to_string(index=False))
print()
print(f"Mean absolute error, peak counting: {results['error_peaks'].mean():.1f} bpm")
print(f"Mean absolute error, FFT:           {results['error_fft'].mean():.1f} bpm")