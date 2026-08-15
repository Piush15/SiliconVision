import cv2
import os
import sys
import glob

sys.path.append(r"backend\utils")

from degradation import controlled_degradation


# --------------------------------------------------
# Find an original wafer image
# --------------------------------------------------

input_path = glob.glob(
    r"data\raw\wafer_defect\train\images\*.jpg"
)[0]

image = cv2.imread(input_path)

if image is None:
    raise FileNotFoundError(
        f"Could not load image: {input_path}"
    )


# --------------------------------------------------
# Output directory
# --------------------------------------------------

output_dir = r"data\samples"

os.makedirs(
    output_dir,
    exist_ok=True
)


# --------------------------------------------------
# Generate three degradation levels
# --------------------------------------------------

for severity in [
    "mild",
    "moderate",
    "severe"
]:

    degraded = controlled_degradation(
        image,
        severity
    )

    output_path = os.path.join(
        output_dir,
        f"degraded_{severity}.jpg"
    )

    cv2.imwrite(
        output_path,
        degraded
    )

    print(
        f"Saved {severity}: {output_path}"
    )


print("\nSeverity test completed successfully.")