import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from pathlib import Path


# =====================================
# 1. CONFIGURATION
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "classification"
    / "mobilenetv2_augmented.pth"
)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


# =====================================
# 2. IMAGE TRANSFORMATION
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

def load_model():

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)

    model.classifier[1] = nn.Linear(
        model.last_channel,
        len(class_names)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print("MobileNetV2 loaded successfully!")
    print("Device:", DEVICE)
    print("Classes:", class_names)

    return model, class_names


# =====================================
# 4. IMAGE PREDICTION
# =====================================

def predict_image(image_path, model, class_names):

    image = Image.open(image_path).convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    predicted_class = class_names[predicted.item()]

    confidence_score = confidence.item() * 100

    return {
    "class": predicted_class,
    "confidence": round(confidence_score, 2),
    "probabilities": {
        class_names[i]: round(probabilities[0][i].item() * 100, 2)
        for i in range(len(class_names))
    }
}


# =====================================
# 5. TEST MODEL
# =====================================

if __name__ == "__main__":

    model, class_names = load_model()

    image_path = input("\nEnter image path: ")

    result = predict_image(
        image_path,
        model,
        class_names
    )

    print("\n========== PREDICTION ==========")
    print("Predicted Waste:", result["class"])
    print("Confidence:", result["confidence"], "%")
    print("================================")