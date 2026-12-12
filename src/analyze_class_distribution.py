from pathlib import Path
from collections import Counter
import pandas as pd
import yaml

# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path("dataset/processed/taco_yolo_v1")

DATA_YAML = ROOT / "data.yaml"

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)

# =====================================
# 2. LOAD CLASS NAMES
# =====================================

with open(DATA_YAML, "r") as f:
    data = yaml.safe_load(f)

names = data["names"]

if isinstance(names, list):
    names = dict(enumerate(names))

# =====================================
# 3. COUNT OBJECTS
# =====================================

results = []

for class_id, class_name in names.items():

    row = {
        "Class_ID": class_id,
        "Class_Name": class_name
    }

    for split in ["train", "val", "test"]:

        label_dir = ROOT / "labels" / split

        counter = Counter()

        for file in label_dir.glob("*.txt"):

            for line in file.read_text().splitlines():

                values = line.split()

                if len(values) >= 5:

                    cid = int(values[0])

                    counter[cid] += 1

        row[split.capitalize()] = counter[class_id]

    row["Total"] = (
        row["Train"] +
        row["Val"] +
        row["Test"]
    )

    results.append(row)

# =====================================
# 4. CREATE DATAFRAME
# =====================================

df = pd.DataFrame(results)

# =====================================
# 5. IMBALANCE ANALYSIS
# =====================================

df["Train_Status"] = df["Train"].apply(
    lambda x:
        "Missing" if x == 0
        else "Very Low" if x < 10
        else "Low" if x < 30
        else "Moderate" if x < 100
        else "High"
)

df = df.sort_values(
    by="Train",
    ascending=True
)

# =====================================
# 6. PRINT RESULTS
# =====================================

print("\n========== CLASS DISTRIBUTION ==========\n")

print(df.to_string(index=False))

print("\n========== SUMMARY ==========")

print("Total classes:", len(df))

print("Classes without training samples:",
      (df["Train"] == 0).sum())

print("Classes with fewer than 10 samples:",
      (df["Train"] < 10).sum())

print("Classes with fewer than 30 samples:",
      (df["Train"] < 30).sum())

print("\n========== DATASET TOTALS ==========")

print("Train:", df["Train"].sum())
print("Validation:", df["Val"].sum())
print("Test:", df["Test"].sum())

# =====================================
# 7. SAVE REPORT
# =====================================

output_file = OUTPUT_DIR / "class_distribution_report.csv"

df.to_csv(output_file, index=False)

print("\nReport saved successfully:")
print(output_file)