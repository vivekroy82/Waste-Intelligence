import json
import random
import shutil
from pathlib import Path
from collections import defaultdict

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TACO_DATA = ROOT / "dataset/raw/TACO/data"
ANNOTATION_FILE = TACO_DATA / "annotations.json"

OUTPUT_DIR = ROOT / "dataset/processed/taco_yolo_v1"

# ==========================================
# 2. CONFIGURATION
# ==========================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ==========================================
# 3. LOAD COCO ANNOTATIONS
# ==========================================

print("\n========== LOADING TACO DATASET ==========")

if not ANNOTATION_FILE.exists():
    raise FileNotFoundError(
        f"Annotation file not found: {ANNOTATION_FILE}"
    )

with open(ANNOTATION_FILE, "r") as file:
    coco = json.load(file)

images = coco["images"]
annotations = coco["annotations"]
categories = coco["categories"]

print("Images:", len(images))
print("Annotations:", len(annotations))
print("Categories:", len(categories))

# ==========================================
# 4. CREATE CATEGORY MAPPING
# ==========================================

categories = sorted(categories, key=lambda x: x["id"])

category_mapping = {
    category["id"]: index
    for index, category in enumerate(categories)
}

class_names = [
    category["name"]
    for category in categories
]

print("\nTotal YOLO classes:", len(class_names))

# ==========================================
# 5. GROUP ANNOTATIONS BY IMAGE
# ==========================================

image_annotations = defaultdict(list)

for annotation in annotations:

    image_annotations[annotation["image_id"]].append(
        annotation
    )

# ==========================================
# 6. TRAIN / VALIDATION / TEST SPLIT
# ==========================================

random.shuffle(images)

total = len(images)

train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

splits = {
    "train": images[:train_end],
    "val": images[train_end:val_end],
    "test": images[val_end:]
}

print("\n========== DATASET SPLIT ==========")

for split, split_images in splits.items():
    print(f"{split}: {len(split_images)} images")

# Remove previous generated dataset
if OUTPUT_DIR.exists():
    shutil.rmtree(OUTPUT_DIR)

print("Previous YOLO dataset cleaned.")

# ==========================================
# 7. CREATE YOLO FOLDERS
# ==========================================

for split in splits:

    image_folder = OUTPUT_DIR / "images" / split
    label_folder = OUTPUT_DIR / "labels" / split

    image_folder.mkdir(parents=True, exist_ok=True)
    label_folder.mkdir(parents=True, exist_ok=True)

# ==========================================
# 8. CONVERT COCO TO YOLO
# ==========================================

print("\n========== CONVERTING ANNOTATIONS ==========")

converted_images = 0
converted_boxes = 0
missing_images = 0
invalid_boxes = 0

for split, split_images in splits.items():

    image_folder = OUTPUT_DIR / "images" / split
    label_folder = OUTPUT_DIR / "labels" / split

    for image_info in split_images:

        image_id = image_info["id"]
        file_name = image_info["file_name"]

        source_path = TACO_DATA / file_name

        # Check image existence
        if not source_path.exists():
            print("Missing:", source_path)
            missing_images += 1
            continue

        image_width = image_info["width"]
        image_height = image_info["height"]

        # Copy image
        # Preserve original batch information
        relative_path = Path(file_name)
        unique_stem = "__".join(
        relative_path.with_suffix("").parts
        )
        unique_filename = unique_stem + relative_path.suffix
        destination = image_folder / unique_filename
        shutil.copy2(source_path, destination)
        label_path = label_folder / f"{unique_stem}.txt"

        yolo_labels = []

        for annotation in image_annotations[image_id]:

            bbox = annotation["bbox"]

            x, y, w, h = bbox

            # Validate bounding box
            if (
                w <= 0 or h <= 0
                or image_width <= 0
                or image_height <= 0
                or x < 0 or y < 0
                or x + w > image_width + 1
                or y + h > image_height + 1
            ):
                invalid_boxes += 1
                continue

            class_id = category_mapping.get(
                annotation["category_id"]
            )

            if class_id is None:
                invalid_boxes += 1
                continue

            # COCO to YOLO conversion
            x_center = (x + w / 2) / image_width
            y_center = (y + h / 2) / image_height

            width = w / image_width
            height = h / image_height

            yolo_labels.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}"
            )

            converted_boxes += 1

        # Save YOLO labels
        with open(label_path, "w") as file:
            file.write("\n".join(yolo_labels))

        converted_images += 1

# ==========================================
# 9. GENERATE DATA.YAML
# ==========================================

yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: images/train
val: images/val
test: images/test

nc: {len(class_names)}

names:
"""

for index, name in enumerate(class_names):

    safe_name = name.replace("'", "''")

    yaml_content += f"  {index}: '{safe_name}'\n"

yaml_path = OUTPUT_DIR / "data.yaml"

with open(yaml_path, "w") as file:
    file.write(yaml_content)

# ==========================================
# 10. FINAL REPORT
# ==========================================

print("\n========== CONVERSION COMPLETED ==========")

print("Converted images:", converted_images)
print("Converted bounding boxes:", converted_boxes)
print("Missing images:", missing_images)
print("Invalid bounding boxes:", invalid_boxes)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nYOLO configuration:")
print(yaml_path)

print("\n========== ALL DONE ==========")