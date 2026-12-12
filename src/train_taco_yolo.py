from pathlib import Path
import torch
from ultralytics import YOLO

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_YAML = PROJECT_ROOT / "dataset/processed/taco_yolo_v1/data.yaml"
MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"

OUTPUT_DIR = PROJECT_ROOT / "runs/detect"

EPOCHS = 100
IMAGE_SIZE = 1024
BATCH_SIZE = 2

# ==========================================
# 2. CHECK REQUIRED FILES
# ==========================================

print("\n========== YOLOv11 TRAINING ==========\n")

if not DATA_YAML.exists():
    raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"YOLO model not found: {MODEL_PATH}")

print("Dataset YAML:", DATA_YAML)
print("Pretrained model:", MODEL_PATH)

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
# 4. LOAD YOLOv11 MODEL
# ==========================================

print("\nLoading YOLOv11 Nano model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")

# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\n========== STARTING TRAINING ==========\n")

results = model.train(
    data=str(DATA_YAML),

    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    device=DEVICE,

    project=str(OUTPUT_DIR),
    name="taco_yolo11n_1024",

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

print("\n========== TRAINING COMPLETED ==========\n")

print("Best model:")
print(OUTPUT_DIR / "taco_yolo11n_1024/weights/best.pt")

print("\nLast model:")
print(OUTPUT_DIR / "taco_yolo11n_1024/weights/last.pt")

print("\nTraining results saved successfully!")

print("\n========== ALL DONE ==========")