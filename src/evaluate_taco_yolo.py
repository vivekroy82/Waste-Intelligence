from pathlib import Path
import torch
from ultralytics import YOLO

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT /
    "runs/detect/taco_yolo11n_1280_expC/weights/best.pt"
)

DATA_YAML = (
    PROJECT_ROOT /
    "dataset/processed/taco_yolo_v1/data.yaml"
)

OUTPUT_DIR = PROJECT_ROOT / "runs/detect"

# ==========================================
# 2. CHECK FILES
# ==========================================

print("\n========== EXPERIMENT B EVALUATION ==========\n")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

print("Best model:", MODEL_PATH)
print("Dataset:", DATA_YAML)

# ==========================================
# 3. SELECT DEVICE
# ==========================================

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = 0
else:
    DEVICE = "cpu"

print("\nDevice:", DEVICE)

# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

model = YOLO(str(MODEL_PATH))

print("\nExperiment B model loaded successfully!")

# ==========================================
# 5. TEST DATASET EVALUATION
# ==========================================

print("\n========== TEST DATASET EVALUATION ==========\n")

results = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=1280,
    batch=2,
    device=DEVICE,
    project=str(OUTPUT_DIR),
    name="taco_yolo11n_1280_expC_test",
    plots=True,
    save_json=True,
    verbose=True
)

# ==========================================
# 6. PRINT FINAL METRICS
# ==========================================

print("\n========== EXPERIMENT B TEST RESULTS ==========\n")

print("Precision:", round(results.box.mp, 4))
print("Recall:", round(results.box.mr, 4))

print("mAP50:", round(results.box.map50, 4))
print("mAP50-95:", round(results.box.map, 4))

print("\n========== EVALUATION COMPLETED ==========")

print("\nResults saved in:")

print(
    OUTPUT_DIR /
    "taco_yolo11n_1024_test"
)