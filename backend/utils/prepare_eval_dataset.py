import cv2
import os
import glob
import sys

sys.path.append(r"backend\utils")

from degradation import controlled_degradation


# ==================================================
# Configuration
# ==================================================

IMAGE_SIZE = 256


# ==================================================
# Resize while preserving aspect ratio
# ==================================================

def resize_and_pad(image, target_size=256):
    """
    Resize an image while preserving its aspect ratio,
    then pad it to a square image.
    """

    height, width = image.shape[:2]

    scale = min(
        target_size / width,
        target_size / height
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    canvas = cv2.copyMakeBorder(
        resized,
        0,
        target_size - new_height,
        0,
        target_size - new_width,
        cv2.BORDER_REFLECT
    )

    return canvas


# ==================================================
# Process one split
# ==================================================

def process_split(split, severity):
    """
    Create clean/degraded pairs for a dataset split.
    """

    input_dir = os.path.join(
        "data",
        "raw",
        "wafer_defect",
        split,
        "images"
    )

    clean_dir = os.path.join(
        "data",
        "processed",
        split,
        "clean"
    )

    degraded_dir = os.path.join(
        "data",
        "processed",
        split,
        "degraded"
    )

    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(degraded_dir, exist_ok=True)

    image_paths = glob.glob(
        os.path.join(input_dir, "*.jpg")
    )

    print()
    print("=" * 50)
    print(f"Processing {split.upper()} dataset")
    print("=" * 50)

    print(f"Images found: {len(image_paths)}")

    processed = 0

    for image_path in image_paths:

        image = cv2.imread(image_path)

        if image is None:
            print(
                f"Skipping unreadable image: {image_path}"
            )
            continue

        # Standardize image size
        clean = resize_and_pad(
            image,
            IMAGE_SIZE
        )

        # Generate degraded version
        degraded = controlled_degradation(
            clean,
            severity
        )

        # Create a simple filename
        filename = os.path.basename(
            image_path
        )

        clean_path = os.path.join(
            clean_dir,
            filename
        )

        degraded_path = os.path.join(
            degraded_dir,
            filename
        )

        # Save
        cv2.imwrite(
            clean_path,
            clean
        )

        cv2.imwrite(
            degraded_path,
            degraded
        )

        processed += 1

    print(f"Processed: {processed}")


# ==================================================
# Main
# ==================================================

if __name__ == "__main__":

    process_split(
        "valid",
        "moderate"
    )

    process_split(
        "test",
        "moderate"
    )

    print()
    print("=" * 50)
    print("EVALUATION DATASET PREPARATION COMPLETE")
    print("=" * 50)