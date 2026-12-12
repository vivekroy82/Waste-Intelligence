from pathlib import Path
import torch
from ultralytics import YOLO

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = (
    PROJECT_ROOT /
    "dataset/processed/taco_yolo_v1/data.yaml"
)

MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"

OUTPUT_DIR = PROJECT_ROOT / "runs/detect"

# Experiment C configuration
EPOCHS = 100
IMAGE_SIZE = 1280
BATCH_SIZE = 1

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

print("\n========== EXPERIMENT C ==========\n")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

print("Dataset:", DATA_YAML)
print("Model:", MODEL_PATH)

# ==========================================
# 3. SELECT COMPUTING DEVICE
# ==========================================

if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = 0
else:
    DEVICE = "cpu"

print("\nComputing device:", DEVICE)

# ==========================================
# 4. LOAD YOLO11N
# ==========================================

print("\nLoading YOLO11n model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")

# ==========================================
# 5. TRAIN EXPERIMENT C
# ==========================================

print("\n========== STARTING EXPERIMENT C ==========\n")

results = model.train(

    data=str(DATA_YAML),

    epochs=EPOCHS,

    imgsz=IMAGE_SIZE,

    batch=BATCH_SIZE,

    device=DEVICE,

    project=str(OUTPUT_DIR),

    name="taco_yolo11n_1280_expC",

    patience=20,

    save=True,

    save_period=10,

    plots=True,

    verbose=True,

    workers=2,

    cache=False
)

# ==========================================
# 6. TRAINING COMPLETED
# ==========================================

print("\n========== EXPERIMENT C COMPLETED ==========\n")

print("Best model:")
print(
    OUTPUT_DIR /
    "taco_yolo11n_1280_expC/weights/best.pt"
)

print("\nLast model:")
print(
    OUTPUT_DIR /
    "taco_yolo11n_1280_expC/weights/last.pt"
)
print("\nTraining results saved successfully!")