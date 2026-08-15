import cv2
import os
import sys
sys.path.append(r"backend\utils")

from degradation import random_degradation


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

import glob

input_path = glob.glob(
    r"data\raw\wafer_defect\train\images\*.jpg"
)[0]

output_dir = r"data\samples"

os.makedirs(output_dir, exist_ok=True)


# --------------------------------------------------
# 2. Load original image
# --------------------------------------------------

image = cv2.imread(input_path)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {input_path}"
    )


# --------------------------------------------------
# 3. Generate degraded image
# --------------------------------------------------

degraded = random_degradation(image)


# --------------------------------------------------
# 4. Save images
# --------------------------------------------------

original_output = os.path.join(
    output_dir,
    "original_test.jpg"
)

degraded_output = os.path.join(
    output_dir,
    "degraded_test.jpg"
)

cv2.imwrite(
    original_output,
    image
)

cv2.imwrite(
    degraded_output,
    degraded
)


# --------------------------------------------------
# 5. Print results
# --------------------------------------------------

print("=" * 50)
print("SILICONVISION DEGRADATION TEST")
print("=" * 50)

print("Original image:")
print(f"  Shape: {image.shape}")

print("\nDegraded image:")
print(f"  Shape: {degraded.shape}")

print("\nSaved files:")

print(f"  Original : {original_output}")
print(f"  Degraded : {degraded_output}")

print("\nDegradation test completed successfully.")
print("=" * 50)