from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "dataset/processed/taco_yolo_v1"

SPLITS = ["train", "val", "test"]

valid_classes = 60

total_images = 0
total_labels = 0
empty_labels = 0
invalid_labels = 0

print("\n========== YOLO DATASET VALIDATION ==========")

for split in SPLITS:

    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    images = list(image_dir.glob("*"))
    labels = list(label_dir.glob("*.txt"))

    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    missing_labels = image_stems - label_stems
    missing_images = label_stems - image_stems

    print(f"\n--- {split.upper()} ---")

    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Missing images:", len(missing_images))

    total_images += len(images)

    for label_file in labels:

        lines = label_file.read_text().splitlines()

        if not lines:
            empty_labels += 1
            continue

        for line in lines:

            parts = line.split()

            if len(parts) != 5:
                invalid_labels += 1
                continue

            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])

                if (
                    class_id < 0
                    or class_id >= valid_classes
                    or not all(0 <= v <= 1 for v in [x, y, w, h])
                    or w <= 0
                    or h <= 0
                ):
                    invalid_labels += 1
                    continue

                total_labels += 1

            except ValueError:
                invalid_labels += 1

print("\n========== FINAL VALIDATION ==========")

print("Total images:", total_images)
print("Valid bounding boxes:", total_labels)
print("Empty label files:", empty_labels)
print("Invalid YOLO labels:", invalid_labels)

print("\nVALIDATION FINISHED!")