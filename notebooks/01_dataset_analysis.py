import os
from collections import Counter
import matplotlib.pyplot as plt
import pandas as pd

# Dataset paths
trashnet_path = "dataset/processed/trashnet/dataset-resized"

# Waste categories
categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

# Count images
image_counts = {}

for category in categories:
    folder = os.path.join(trashnet_path, category)

    if os.path.exists(folder):
        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        image_counts[category] = len(images)

# Display results
df = pd.DataFrame(
    list(image_counts.items()),
    columns=["Waste Category", "Image Count"]
)

print("\nTRASHNET DATASET ANALYSIS")
print(df)

print("\nTotal Images:", df["Image Count"].sum())

# Visualization
plt.figure(figsize=(10, 6))

plt.bar(
    df["Waste Category"],
    df["Image Count"]
)

plt.title("Waste Category Distribution")
plt.xlabel("Waste Category")
plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig(
    "outputs/graphs/waste_category_distribution.png"
)
plt.show()