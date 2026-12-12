import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# Dataset path
dataset_path = "dataset/processed/trashnet/dataset-resized"

categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

image_data = []
corrupted_images = []

# Inspect images
for category in categories:

    folder = os.path.join(dataset_path, category)

    for filename in os.listdir(folder):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            image_path = os.path.join(folder, filename)

            image = cv2.imread(image_path)

            if image is None:
                corrupted_images.append(image_path)
                continue

            height, width = image.shape[:2]

            image_data.append({
                "Category": category,
                "Filename": filename,
                "Width": width,
                "Height": height,
                "Channels": image.shape[2]
            })

# Create DataFrame
df = pd.DataFrame(image_data)

print("\nIMAGE QUALITY ANALYSIS")
print("----------------------")

print("Total valid images:", len(df))
print("Corrupted images:", len(corrupted_images))

print("\nImage dimensions:")
print(df[["Width", "Height"]].describe())

print("\nCategory-wise image dimensions:")
print(df.groupby("Category")[["Width", "Height"]].mean())

# Save results
os.makedirs("outputs/results", exist_ok=True)

df.to_csv(
    "outputs/results/image_quality_analysis.csv",
    index=False
)

# Display sample images
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for i, category in enumerate(categories):

    folder = os.path.join(dataset_path, category)

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image_path = os.path.join(folder, images[0])

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    axes[i // 3, i % 3].imshow(image)
    axes[i // 3, i % 3].set_title(category.capitalize())
    axes[i // 3, i % 3].axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/graphs/sample_waste_images.png"
)

plt.show()