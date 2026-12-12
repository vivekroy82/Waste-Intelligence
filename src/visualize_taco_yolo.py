import cv2
import random
import yaml
from pathlib import Path
import matplotlib.pyplot as plt

# ==========================================
# 1. PATH CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "dataset" / "processed" / "taco_yolo_v1"
YAML_PATH = DATASET_DIR / "data.yaml"

OUTPUT_DIR = ROOT / "outputs" / "detection" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD YOLO CONFIGURATION
# ==========================================

with open(YAML_PATH, "r") as file:
    config = yaml.safe_load(file)

names = config["names"]

if isinstance(names, dict):
    class_names = names
else:
    class_names = {i: name for i, name in enumerate(names)}

print("YOLO CONFIGURATION LOADED")
print("Number of classes:", len(class_names))

# ==========================================
# 3. SELECT DATASET SPLIT
# ==========================================

# ==========================================
# 3. SELECT DATASET SPLIT
# ==========================================

split = "train"

IMAGE_DIR = DATASET_DIR / "images" / split
LABEL_DIR = DATASET_DIR / "labels" / split

# Support JPG, JPEG, PNG and uppercase extensions
images = [
    f for f in IMAGE_DIR.iterdir()
    if f.is_file() and f.suffix.lower() in [".jpg", ".jpeg", ".png"]
]

print("\nDataset split:", split)
print("Image directory:", IMAGE_DIR)
print("Label directory:", LABEL_DIR)
print("Total images:", len(images))

print("\nTotal images:", len(images))

# ==========================================
# 4. SELECT RANDOM IMAGES
# ==========================================

sample_size = min(12, len(images))

random.seed(42)

selected_images = random.sample(images, sample_size)

# ==========================================
# 5. VISUALIZE BOUNDING BOXES
# ==========================================

for index, image_path in enumerate(selected_images):

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    height, width, _ = image.shape

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if label_path.exists():

        with open(label_path, "r") as file:

            for line in file:

                values = line.strip().split()

                if len(values) != 5:
                    continue

                class_id = int(values[0])

                x_center, y_center, box_width, box_height = map(
                    float, values[1:]
                )

                x1 = int((x_center - box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)

                x2 = int((x_center + box_width / 2) * width)
                y2 = int((y_center + box_height / 2) * height)

                class_name = class_names.get(
                    class_id, str(class_id)
                )

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    image,
                    class_name,
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 0, 0),
                    1
                )

    # Save visualization

    output_path = OUTPUT_DIR / f"visualization_{index+1}.jpg"

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    )

    print("Saved:", output_path.name)

print("\nVISUALIZATION COMPLETED!")
print("Output directory:", OUTPUT_DIR)