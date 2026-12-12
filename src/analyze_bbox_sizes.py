from pathlib import Path
from collections import defaultdict
import pandas as pd
import yaml

# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path("dataset/processed/taco_yolo_v1")

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)

with open(ROOT / "data.yaml") as f:
    data = yaml.safe_load(f)

names = data["names"]

if isinstance(names, list):
    names = dict(enumerate(names))

# =====================================
# 2. ANALYZE BOUNDING BOXES
# =====================================

records = []

invalid_count = 0
total_boxes = 0

for split in ["train", "val", "test"]:

    label_dir = ROOT / "labels" / split

    for file in label_dir.glob("*.txt"):

        for line_number, line in enumerate(
            file.read_text().splitlines(), start=1
        ):

            values = line.split()

            if len(values) != 5:
                invalid_count += 1
                continue

            try:
                class_id = int(values[0])

                x, y, w, h = map(float, values[1:])

            except ValueError:
                invalid_count += 1
                continue

            if (
                class_id not in names
                or not all(map(lambda v: 0 <= v <= 1,
                               [x, y, w, h]))
                or w <= 0
                or h <= 0
            ):
                invalid_count += 1
                continue

            area = w * h

            total_boxes += 1

            records.append({

                "Split": split,
                "Class_ID": class_id,
                "Class_Name": names[class_id],
                "Width": w,
                "Height": h,
                "Area": area,

                "Tiny_001": area < 0.001,
                "Tiny_005": area < 0.005

            })

# =====================================
# 3. CREATE DATAFRAME
# =====================================

df = pd.DataFrame(records)

# =====================================
# 4. CLASS-WISE ANALYSIS
# =====================================

summary = df.groupby(
    ["Class_ID", "Class_Name"]
).agg(

    Instances=("Area", "count"),

    Mean_Area=("Area", "mean"),

    Median_Area=("Area", "median"),

    Tiny_Objects=("Tiny_001", "sum"),

    Very_Small_Objects=("Tiny_005", "sum")

).reset_index()

summary["Tiny_Percentage"] = (
    summary["Tiny_Objects"] /
    summary["Instances"] * 100
)

summary["Very_Small_Percentage"] = (
    summary["Very_Small_Objects"] /
    summary["Instances"] * 100
)

# =====================================
# 5. PRINT RESULTS
# =====================================

print("\n========== BBOX AUDIT ==========")

print("Total valid boxes:", total_boxes)

print("Invalid annotations:", invalid_count)

print("\n========== SMALLEST OBJECT CLASSES ==========")

print(

    summary.sort_values(
        "Median_Area"
    ).head(20).to_string(index=False)

)

print("\n========== MOST TINY OBJECTS ==========")

print(

    summary.sort_values(
        "Tiny_Percentage",
        ascending=False
    ).head(20).to_string(index=False)

)

print("\n========== SPLIT SUMMARY ==========")

print(

    df.groupby("Split").agg(

        Total_Objects=("Area", "count"),

        Tiny_Objects=("Tiny_001", "sum"),

        Very_Small=("Tiny_005", "sum"),

        Average_Area=("Area", "mean")

    )

)

# =====================================
# 6. SAVE REPORT
# =====================================

output_file = OUTPUT_DIR / "bbox_size_audit.csv"

summary.to_csv(output_file, index=False)

print("\nBBOX AUDIT COMPLETED!")

print("Report saved:", output_file)