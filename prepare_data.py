"""
Convert audio_metadata_shuffled.csv → training-ready mapped.csv
Maps: slice_file_name + fold → absolute path, class → 0/1 label
"""

import csv
from pathlib import Path

RAW_DIR = Path("data/raw").resolve()
INPUT_CSV = RAW_DIR / "audio_metadata_shuffled.csv"
OUTPUT_CSV = RAW_DIR / "mapped.csv"

rows_out = []
missing = 0

with open(INPUT_CSV) as f:
    for row in csv.DictReader(f):
        fold = row["fold"]
        filename = row["slice_file_name"]
        label = 1 if row["class"] == "Drone" else 0
        file_path = RAW_DIR.resolve() / f"fold{fold}" / filename

        if not file_path.exists():
            missing += 1
            continue

        rows_out.append({"file_path": str(file_path), "label": label})

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["file_path", "label"])
    writer.writeheader()
    writer.writerows(rows_out)

drone = sum(1 for r in rows_out if r["label"] == 1)
noise = sum(1 for r in rows_out if r["label"] == 0)
print(f"Written: {len(rows_out)} rows → {OUTPUT_CSV}")
print(f"Drone: {drone} | Noise: {noise} | Missing files: {missing}")