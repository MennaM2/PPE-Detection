import shutil
import random
from pathlib import Path

DATASET = Path("dataset")
OUTPUT = Path("prepared_dataset")

random.seed(42)

# Find all images and labels anywhere inside dataset
image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = [
    p for p in DATASET.rglob("*")
    if p.is_file() and p.suffix.lower() in image_extensions
]

labels = {
    p.stem: p
    for p in DATASET.rglob("*.txt")
}

print(f"Images found: {len(images)}")
print(f"Labels found: {len(labels)}")

# Keep only images that have a matching label
pairs = []

for image in images:

    label = labels.get(image.stem)

    if label:
        pairs.append((image, label))

print(f"Matched image-label pairs: {len(pairs)}")

if len(pairs) == 0:
    raise Exception("No matching image-label pairs found!")

# Shuffle
random.shuffle(pairs)

# 80% train / 20% validation
split = int(len(pairs) * 0.8)

train_pairs = pairs[:split]
val_pairs = pairs[split:]

# Create folders
for folder in [
    OUTPUT / "images" / "train",
    OUTPUT / "images" / "val",
    OUTPUT / "labels" / "train",
    OUTPUT / "labels" / "val",
]:
    folder.mkdir(parents=True, exist_ok=True)


def copy_pairs(pairs, split_name):

    for image, label in pairs:

        shutil.copy2(
            image,
            OUTPUT / "images" / split_name / image.name
        )

        shutil.copy2(
            label,
            OUTPUT / "labels" / split_name / label.name
        )


copy_pairs(train_pairs, "train")
copy_pairs(val_pairs, "val")

print()
print(f"Train pairs: {len(train_pairs)}")
print(f"Validation pairs: {len(val_pairs)}")

print()
print("Dataset prepared successfully!")