import cv2
import os
import numpy as np


OUTPUT_DIR = "outputs"

clean_path = os.path.join(
    OUTPUT_DIR,
    "preview_clean.png"
)

degraded_path = os.path.join(
    OUTPUT_DIR,
    "preview_degraded.png"
)

restored_path = os.path.join(
    OUTPUT_DIR,
    "preview_restored.png"
)


# Load images
clean = cv2.imread(clean_path)
degraded = cv2.imread(degraded_path)
restored = cv2.imread(restored_path)


if clean is None:
    raise ValueError("Could not load preview_clean.png")

if degraded is None:
    raise ValueError("Could not load preview_degraded.png")

if restored is None:
    raise ValueError("Could not load preview_restored.png")


# Make sure all images have the same size
height, width = clean.shape[:2]

degraded = cv2.resize(
    degraded,
    (width, height)
)

restored = cv2.resize(
    restored,
    (width, height)
)


# Add labels
def add_label(image, text):

    result = image.copy()

    cv2.rectangle(
        result,
        (0, 0),
        (width, 35),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        result,
        text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return result


clean = add_label(
    clean,
    "CLEAN / GROUND TRUTH"
)

degraded = add_label(
    degraded,
    "DEGRADED"
)

restored = add_label(
    restored,
    "RESTORED - 1 EPOCH"
)


# Combine horizontally
comparison = np.hstack(
    [clean, degraded, restored]
)


output_path = os.path.join(
    OUTPUT_DIR,
    "comparison_epoch1.png"
)

cv2.imwrite(
    output_path,
    comparison
)


print("Comparison image saved to:")
print(output_path)