import cv2
import glob
import os
from collections import Counter

IMAGE_EXTENSIONS = ["*.jpg", "*.jpeg", "*.png"]

image_files = []

for extension in IMAGE_EXTENSIONS:
    image_files.extend(
        glob.glob(
            os.path.join(
                "data",
                "raw",
                "wafer_defect",
                "train",
                "images",
                extension
            )
        )
    )

print("=" * 50)
print("SILICONVISION DATASET INSPECTION")
print("=" * 50)

print(f"\nTotal training images found: {len(image_files)}")

dimensions = Counter()
channels = Counter()
extensions = Counter()

for image_path in image_files:
    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        continue

    height, width = image.shape[:2]

    if len(image.shape) == 2:
        channel_count = 1
    else:
        channel_count = image.shape[2]

    dimensions[(width, height)] += 1
    channels[channel_count] += 1

    extension = os.path.splitext(image_path)[1].lower()
    extensions[extension] += 1

print("\nImage formats:")
for extension, count in extensions.items():
    print(f"  {extension}: {count}")

print("\nChannels:")
for channel_count, count in channels.items():
    print(f"  {channel_count} channels: {count}")

print("\nMost common image dimensions:")

for (width, height), count in dimensions.most_common(10):
    print(f"  {width} x {height}: {count} images")

print("\nUnique dimensions:")
print(f"  {len(dimensions)}")

print("\n" + "=" * 50)
print("Inspection complete.")
print("=" * 50)