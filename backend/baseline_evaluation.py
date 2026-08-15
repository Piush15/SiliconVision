import torch
import numpy as np
import lpips

from skimage.metrics import structural_similarity

from backend.utils.dataset import RestorationDataset


# ============================================================
# Configuration
# ============================================================

CLEAN_DIR = r"data\processed\valid\clean"
DEGRADED_DIR = r"data\processed\valid\degraded"


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("SiliconVision Baseline vs Restored Evaluation")
print("=" * 70)

print("Device:", device)


# ============================================================
# Dataset
# ============================================================

dataset = RestorationDataset(
    clean_dir=CLEAN_DIR,
    degraded_dir=DEGRADED_DIR
)

print(
    "Validation images:",
    len(dataset)
)


# ============================================================
# LPIPS
# ============================================================

print()
print("Loading LPIPS...")

lpips_model = lpips.LPIPS(
    net="alex"
).to(device)

lpips_model.eval()

print("LPIPS loaded.")


# ============================================================
# Metric functions
# ============================================================

def calculate_psnr(
    predicted,
    target
):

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
# Storage
# ============================================================

degraded_psnr_values = []
restored_psnr_values = []

degraded_ssim_values = []
restored_ssim_values = []

degraded_lpips_values = []
restored_lpips_values = []


# ============================================================
# Load trained model
# ============================================================

from backend.model.unet import SmallUNet

model = SmallUNet().to(device)

checkpoint = torch.load(
    r"models\siliconvision_best.pth",
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print()
print("Best restoration model loaded.")


# ============================================================
# Evaluation
# ============================================================

print()
print("Starting baseline comparison...")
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
        # Model inference
        # ----------------------------------------------------

        restored_batch = model(
            degraded_batch
        )

        restored = (
            restored_batch
            .squeeze(0)
        )


        # ----------------------------------------------------
        # PSNR
        # ----------------------------------------------------

        degraded_psnr = calculate_psnr(
            degraded,
            clean
        )

        restored_psnr = calculate_psnr(
            restored,
            clean
        )

        degraded_psnr_values.append(
            degraded_psnr
        )

        restored_psnr_values.append(
            restored_psnr
        )


        # ----------------------------------------------------
        # NumPy conversion
        # ----------------------------------------------------

        degraded_np = tensor_to_numpy(
            degraded
        )

        clean_np = tensor_to_numpy(
            clean
        )

        restored_np = tensor_to_numpy(
            restored
        )


        # ----------------------------------------------------
        # SSIM
        # ----------------------------------------------------

        degraded_ssim = structural_similarity(
            clean_np,
            degraded_np,
            channel_axis=2,
            data_range=1.0
        )

        restored_ssim = structural_similarity(
            clean_np,
            restored_np,
            channel_axis=2,
            data_range=1.0
        )


        degraded_ssim_values.append(
            degraded_ssim
        )

        restored_ssim_values.append(
            restored_ssim
        )


        # ----------------------------------------------------
        # LPIPS
        # ----------------------------------------------------

        degraded_lpips = lpips_model(
            (degraded_batch * 2.0) - 1.0,
            (clean_batch * 2.0) - 1.0
        ).item()

        restored_lpips = lpips_model(
            (restored_batch * 2.0) - 1.0,
            (clean_batch * 2.0) - 1.0
        ).item()


        degraded_lpips_values.append(
            degraded_lpips
        )

        restored_lpips_values.append(
            restored_lpips
        )


        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if (
            (index + 1) % 100 == 0
            or index == 0
        ):

            print(
                f"Processed "
                f"{index + 1}/"
                f"{len(dataset)}"
            )


# ============================================================
# Averages
# ============================================================

degraded_psnr = np.mean(
    degraded_psnr_values
)

restored_psnr = np.mean(
    restored_psnr_values
)


degraded_ssim = np.mean(
    degraded_ssim_values
)

restored_ssim = np.mean(
    restored_ssim_values
)


degraded_lpips = np.mean(
    degraded_lpips_values
)

restored_lpips = np.mean(
    restored_lpips_values
)


# ============================================================
# Improvements
# ============================================================

psnr_improvement = (
    restored_psnr -
    degraded_psnr
)

ssim_improvement = (
    restored_ssim -
    degraded_ssim
)

lpips_improvement = (
    restored_lpips -
    degraded_lpips
)


# ============================================================
# Results
# ============================================================

print()
print("=" * 70)
print("SILICONVISION BEFORE vs AFTER")
print("=" * 70)

print(
    f"Images evaluated: {len(dataset)}"
)

print()

print(
    f"{'Metric':<15}"
    f"{'Degraded':>15}"
    f"{'Restored':>15}"
    f"{'Change':>15}"
)

print("-" * 60)

print(
    f"{'PSNR (dB)':<15}"
    f"{degraded_psnr:>15.4f}"
    f"{restored_psnr:>15.4f}"
    f"{psnr_improvement:>+15.4f}"
)

print(
    f"{'SSIM':<15}"
    f"{degraded_ssim:>15.6f}"
    f"{restored_ssim:>15.6f}"
    f"{ssim_improvement:>+15.6f}"
)

print(
    f"{'LPIPS':<15}"
    f"{degraded_lpips:>15.6f}"
    f"{restored_lpips:>15.6f}"
    f"{lpips_improvement:>+15.6f}"
)

print()

print(
    "Interpretation:"
)

print(
    "PSNR: higher is better"
)

print(
    "SSIM: higher is better"
)

print(
    "LPIPS: lower is better"
)

print()

print(
    "Evaluation completed successfully!"
)