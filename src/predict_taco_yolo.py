from pathlib import Path
from ultralytics import YOLO

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "runs/detect/taco_yolo11n/weights/best.pt"
)

DATASET_DIR = (
    PROJECT_ROOT
    / "dataset/processed/taco_yolo_v1"
)

TEST_IMAGES = DATASET_DIR / "images/test"

OUTPUT_DIR = PROJECT_ROOT / "outputs/detection"


# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

print("\n========== YOLO PREDICTION ==========\n")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not TEST_IMAGES.exists():
    raise FileNotFoundError(f"Test images not found: {TEST_IMAGES}")

image_count = len([
    p for p in TEST_IMAGES.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
])

print("Model:", MODEL_PATH)
print("Test images:", image_count)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = YOLO(str(MODEL_PATH))

print("\nYOLOv11 model loaded successfully!")
print("Number of classes:", len(model.names))


# ==========================================
# 4. RUN PREDICTIONS
# ==========================================

print("\n========== RUNNING PREDICTIONS ==========\n")

results = model.predict(
    source=str(TEST_IMAGES),
    conf=0.25,
    iou=0.50,
    imgsz=640,
    device="mps",
    save=True,
    save_txt=True,
    save_conf=True,
    project=str(OUTPUT_DIR),
    name="predictions",
    exist_ok=True,
    verbose=True
)


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

total_detections = sum(
    len(result.boxes) for result in results
)

print("\n========== PREDICTION COMPLETED ==========\n")

print("Total images processed:", len(results))
print("Total objects detected:", total_detections)

print("\nPrediction images saved in:")
print(OUTPUT_DIR / "predictions")

print("\nPrediction labels saved in:")
print(OUTPUT_DIR / "predictions/labels")

print("\nALL DONE!")