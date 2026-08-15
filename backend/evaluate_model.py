import os
import cv2
import torch
import numpy as np

from backend.model.unet import SmallUNet
from backend.utils.dataset import RestorationDataset


# ============================================================
# Configuration
# ============================================================

CLEAN_DIR = r"data\processed\valid\clean"
DEGRADED_DIR = r"data\processed\valid\degraded"

CHECKPOINT_PATH = r"models\siliconvision_unet.pth"

OUTPUT_DIR = r"outputs"


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# Create output directory
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# Load validation dataset
# ============================================================

dataset = RestorationDataset(
    clean_dir=CLEAN_DIR,
    degraded_dir=DEGRADED_DIR
)


# ============================================================
# Load model
# ============================================================

model = SmallUNet().to(device)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Model checkpoint loaded.")


# ============================================================
# Select first validation image
# ============================================================

degraded, clean = dataset[0]

print("Image shape:", degraded.shape)


# Add batch dimension
degraded_batch = degraded.unsqueeze(0).to(device)


# ============================================================
# Run inference
# ============================================================

with torch.no_grad():

    restored = model(
        degraded_batch
    )


# Remove batch dimension
restored = restored.squeeze(0).cpu()


# ============================================================
# PSNR function
# ============================================================

def calculate_psnr(predicted, target):

    mse = torch.mean(
        (predicted - target) ** 2
    ).item()

    if mse == 0:
        return float("inf")

    return 10 * np.log10(
        1.0 / mse
    )


# ============================================================
# Calculate PSNR
# ============================================================

degraded_psnr = calculate_psnr(
    degraded,
    clean
)

restored_psnr = calculate_psnr(
    restored,
    clean
)


print()
print("========================================")
print("PSNR COMPARISON")
print("========================================")

print(
    f"Degraded PSNR: {degraded_psnr:.4f} dB"
)

print(
    f"Restored PSNR: {restored_psnr:.4f} dB"
)

print(
    f"PSNR improvement: "
    f"{restored_psnr - degraded_psnr:.4f} dB"
)


# ============================================================
# Convert tensors to images
# ============================================================

def tensor_to_image(tensor):

    image = (
        tensor
        .permute(1, 2, 0)
        .numpy()
    )

    image = np.clip(
        image * 255.0,
        0,
        255
    ).astype(np.uint8)

    return image


clean_image = tensor_to_image(clean)

degraded_image = tensor_to_image(degraded)

restored_image = tensor_to_image(restored)


# ============================================================
# Save images
# ============================================================

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "preview_clean.png"
    ),
    cv2.cvtColor(
        clean_image,
        cv2.COLOR_RGB2BGR
    )
)

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "preview_degraded.png"
    ),
    cv2.cvtColor(
        degraded_image,
        cv2.COLOR_RGB2BGR
    )
)

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "preview_restored.png"
    ),
    cv2.cvtColor(
        restored_image,
        cv2.COLOR_RGB2BGR
    )
)


print()
print("Preview images saved to:")
print(OUTPUT_DIR)

print()
print("Evaluation completed successfully!")