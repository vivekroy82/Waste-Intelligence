import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import WeightedRandomSampler
from torch.utils.data import Subset
from sklearn.model_selection import train_test_split
from collections import Counter

from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V2_Weights

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# =====================================
# 1. CONFIGURATION
# =====================================

DATASET_PATH = "dataset/processed/trashnet/dataset-resized"

MODEL_PATH = "models/classification"

OUTPUT_PATH = "outputs/results"

GRAPH_PATH = "outputs/graphs"

BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.0001

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(GRAPH_PATH, exist_ok=True)

# =====================================
# 2. DEVICE CONFIGURATION
# =====================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)

# =====================================
# 3. IMAGE TRANSFORMATIONS
# =====================================

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(
        224,
        scale=(0.75, 1.0),
        ratio=(0.85, 1.15)
    ),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomVerticalFlip(p=0.2),

    transforms.RandomRotation(20),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# 4. LOAD DATASET
# =====================================

dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=train_transform
)

class_names = dataset.classes

print("\nClasses:", class_names)
print("Total images:", len(dataset))

# =====================================
# 5. TRAIN TEST VALIDATION SPLIT
# =====================================

# =====================================
# 5. STRATIFIED DATASET SPLIT
# =====================================

# Separate datasets ensure that each split
# uses its own image transformations.

train_base = datasets.ImageFolder(
    DATASET_PATH,
    transform=train_transform
)

eval_base = datasets.ImageFolder(
    DATASET_PATH,
    transform=eval_transform
)

class_names = train_base.classes

labels = np.array(train_base.targets)
indices = np.arange(len(labels))

# First split: 70% training, 30% temporary
train_idx, temp_idx = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

# Second split: 15% validation, 15% testing
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=labels[temp_idx]
)

train_dataset = Subset(train_base, train_idx)

val_dataset = Subset(eval_base, val_idx)

test_dataset = Subset(eval_base, test_idx)

# =====================================
# WEIGHTED RANDOM SAMPLING
# =====================================

train_labels = labels[train_idx]

class_counts = np.bincount(
    train_labels,
    minlength=len(class_names)
)

sample_weights = 1.0 / class_counts[train_labels]

sample_weights = torch.DoubleTensor(sample_weights)

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nWeighted sampling enabled!")
print("Original training distribution:", class_counts)

print("\nSTRATIFIED DATASET SPLIT")

print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

print("\nTraining class distribution:")

print(
    Counter(labels[train_idx])
)
# =====================================
# 6. LOAD MOBILENETV2
# =====================================

weights = MobileNet_V2_Weights.DEFAULT

model = models.mobilenet_v2(weights=weights)

# Freeze feature extraction layers
for param in model.features.parameters():
    param.requires_grad = False

# Replace classifier
model.classifier[1] = nn.Linear(
    model.last_channel,
    len(class_names)
)

model = model.to(device)

# Calculate class weights

class_counts = np.bincount(
    labels[train_idx],
    minlength=len(class_names)
)

class_weights = (
    len(train_idx) /
    (len(class_names) * class_counts)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)

criterion = nn.CrossEntropyLoss()

print("\nClass weights:", class_weights)

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=LEARNING_RATE
)

# =====================================
# 7. MODEL TRAINING
# =====================================

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": []
}

best_val_accuracy = 0.0

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total_samples += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_accuracy = correct / total_samples

    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_correct += (
                predictions == labels
            ).sum().item()

            val_total += labels.size(0)

    val_loss /= len(val_loader)
    val_accuracy = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names
            },
            os.path.join(
                MODEL_PATH,
                "mobilenetv2_augmented.pth"
            )
        )

print("\nTraining completed!")
print("Best validation accuracy:", best_val_accuracy)

# =====================================
# 8. SAVE TRAINING HISTORY
# =====================================

pd.DataFrame(history).to_csv(
    os.path.join(OUTPUT_PATH, "training_history.csv"),
    index=False
)

# =====================================
# 9. LOAD BEST MODEL
# =====================================

checkpoint = torch.load(
    os.path.join(MODEL_PATH, "mobilenetv2_augmented.pth"),
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

# =====================================
# 10. TEST EVALUATION
# =====================================

y_true = []
y_pred = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.cpu().numpy())

accuracy = accuracy_score(y_true, y_pred)

print("\nTEST ACCURACY:", accuracy)

print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print(report)

with open(
    os.path.join(OUTPUT_PATH, "classification_report.txt"),
    "w"
) as f:
    f.write(report)

# =====================================
# 11. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(9, 7))

plt.imshow(cm, interpolation="nearest")

plt.title("MobileNetV2 Confusion Matrix")

plt.colorbar()

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45
)

plt.yticks(
    range(len(class_names)),
    class_names
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_PATH, "confusion_matrix.png")
)

plt.show()

# =====================================
# 12. ACCURACY GRAPH
# =====================================

plt.figure(figsize=(9, 5))

plt.plot(
    history["train_accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")

plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_PATH, "training_accuracy.png")
)

plt.show()

print("\nALL RESULTS SAVED SUCCESSFULLY!")