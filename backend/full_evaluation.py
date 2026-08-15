import os
import time
import cv2
import numpy as np
import torch
import lpips

from skimage.metrics import structural_similarity

from backend.model.unet import SmallUNet
from backend.utils.dataset import RestorationDataset


# ============================================================
# Configuration
# ============================================================

CLEAN_DIR = r"data\processed\valid\clean"
DEGRADED_DIR = r"data\processed\valid\degraded"

CHECKPOINT_PATH = r"models\siliconvision_best.pth"

OUTPUT_DIR = r"outputs\evaluation"

NUM_PREVIEW_IMAGES = 5


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("SiliconVision Full Evaluation")
print("=" * 70)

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
# Load dataset
# ============================================================

dataset = RestorationDataset(
    clean_dir=CLEAN_DIR,
    degraded_dir=DEGRADED_DIR
)

print("Validation images:", len(dataset))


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

print(
    "Best model loaded:",
    CHECKPOINT_PATH
)

print(
    "Checkpoint epoch:",
    checkpoint.get("epoch", "unknown")
)

print(
    "Checkpoint PSNR:",
    checkpoint.get(
        "validation_psnr",
        "unknown"
    )
)


# ============================================================
# Load LPIPS model
# ============================================================

print()
print("Loading LPIPS model...")

lpips_model = lpips.LPIPS(
    net="alex"
).to(device)

lpips_model.eval()

print("LPIPS model loaded.")


# ============================================================
# Metric storage
# ============================================================

psnr_values = []
ssim_values = []
lpips_values = []
inference_times = []


# ============================================================
# PSNR function
# ============================================================

def calculate_psnr(
    predicted,
    target
):

    # Make sure both tensors are on the same device
    predicted = predicted.detach().cpu()
    target = target.detach().cpu()

    mse = torch.mean(
        (predicted - target) ** 2
    ).item()

    if mse <= 1e-10:
        return float("inf")

    return 10 * np.log10(
        1.0 / mse
    )

# ============================================================
# Tensor → NumPy image
# ============================================================

def tensor_to_numpy(
    tensor
):

    image = (
        tensor
        .detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    return np.clip(
        image,
        0.0,
        1.0
    )


# ============================================================
# Warm-up GPU
# ============================================================

print()
print("Warming up GPU...")

if torch.cuda.is_available():

    dummy = torch.randn(
        1,
        3,
        256,
        256,
        device=device
    )

    with torch.no_grad():

        for _ in range(10):
            model(dummy)

    torch.cuda.synchronize()

print("GPU warm-up complete.")


# ============================================================
# Evaluate all validation images
# ============================================================

print()
print("Starting evaluation...")
print()


with torch.no_grad():

    for index in range(
        len(dataset)
    ):

        degraded, clean = dataset[index]

        degraded_batch = (
            degraded
            .unsqueeze(0)
            .to(device)
        )

        clean_batch = (
            clean
            .unsqueeze(0)
            .to(device)
        )


        # ----------------------------------------------------
        # Measure inference time
        # ----------------------------------------------------

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        restored_batch = model(
            degraded_batch
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end_time = time.perf_counter()


        inference_time = (
            end_time - start_time
        )

        inference_times.append(
            inference_time
        )


        # ----------------------------------------------------
        # Remove batch dimension
        # ----------------------------------------------------

        restored = (
            restored_batch
            .squeeze(0)
        )


        # ----------------------------------------------------
        # PSNR
        # ----------------------------------------------------

        psnr = calculate_psnr(
            restored,
            clean
        )

        psnr_values.append(
            psnr
        )


        # ----------------------------------------------------
        # SSIM
        # ----------------------------------------------------

        restored_np = tensor_to_numpy(
            restored
        )

        clean_np = tensor_to_numpy(
            clean
        )

        ssim = structural_similarity(
            clean_np,
            restored_np,
            channel_axis=2,
            data_range=1.0
        )

        ssim_values.append(
            ssim
        )


        # ----------------------------------------------------
        # LPIPS
        # ----------------------------------------------------

        lpips_input = (
            restored_batch * 2.0
        ) - 1.0

        lpips_target = (
            clean_batch * 2.0
        ) - 1.0

        lpips_score = lpips_model(
            lpips_input,
            lpips_target
        )

        lpips_score = (
            lpips_score
            .item()
        )

        lpips_values.append(
            lpips_score
        )


        # ----------------------------------------------------
        # Save preview images
        # ----------------------------------------------------

        if index < NUM_PREVIEW_IMAGES:

            degraded_np = tensor_to_numpy(
                degraded
            )

            # Convert RGB → BGR
            degraded_img = (
                degraded_np * 255
            ).astype(np.uint8)

            restored_img = (
                restored_np * 255
            ).astype(np.uint8)

            clean_img = (
                clean_np * 255
            ).astype(np.uint8)


            degraded_img = cv2.cvtColor(
                degraded_img,
                cv2.COLOR_RGB2BGR
            )

            restored_img = cv2.cvtColor(
                restored_img,
                cv2.COLOR_RGB2BGR
            )

            clean_img = cv2.cvtColor(
                clean_img,
                cv2.COLOR_RGB2BGR
            )


            cv2.imwrite(
                os.path.join(
                    OUTPUT_DIR,
                    f"{index:03d}_degraded.png"
                ),
                degraded_img
            )

            cv2.imwrite(
                os.path.join(
                    OUTPUT_DIR,
                    f"{index:03d}_restored.png"
                ),
                restored_img
            )

            cv2.imwrite(
                os.path.join(
                    OUTPUT_DIR,
                    f"{index:03d}_clean.png"
                ),
                clean_img
            )


        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            (index + 1) % 50 == 0
            or index == 0
        ):

            print(
                f"Processed "
                f"{index + 1}/"
                f"{len(dataset)}"
            )


# ============================================================
# Calculate final averages
# ============================================================

average_psnr = np.mean(
    psnr_values
)

average_ssim = np.mean(
    ssim_values
)

average_lpips = np.mean(
    lpips_values
)

average_inference_time = np.mean(
    inference_times
)

median_inference_time = np.median(
    inference_times
)

fps = 1.0 / average_inference_time


# ============================================================
# Display results
# ============================================================

print()
print("=" * 70)
print("FINAL SILICONVISION EVALUATION")
print("=" * 70)

print(
    f"Images evaluated: "
    f"{len(dataset)}"
)

print()

print(
    f"Average PSNR: "
    f"{average_psnr:.4f} dB"
)

print(
    f"Average SSIM: "
    f"{average_ssim:.6f}"
)

print(
    f"Average LPIPS: "
    f"{average_lpips:.6f}"
)

print()

print(
    f"Average inference time: "
    f"{average_inference_time * 1000:.2f} ms"
)

print(
    f"Median inference time: "
    f"{median_inference_time * 1000:.2f} ms"
)

print(
    f"Approximate throughput: "
    f"{fps:.2f} images/sec"
)

print()
print(
    "Preview images saved to:"
)

print(
    OUTPUT_DIR
)

print()
print("=" * 70)
print("Evaluation completed successfully!")
print("=" * 70)