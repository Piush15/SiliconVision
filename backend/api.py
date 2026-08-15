import io
import time
import os
import base64

import cv2
import numpy as np
import torch
import lpips

from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from skimage.metrics import structural_similarity

from backend.model.unet import SmallUNet


# ============================================================
# FastAPI application
# ============================================================

app = FastAPI(
    title="SiliconVision API",
    description="AI-based restoration of degraded semiconductor inspection images.",
    version="1.0.0"
)
# ============================================================
# CORS configuration
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Inference-Time-ms"],
)


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("SiliconVision API")
print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# Load trained model
# ============================================================

MODEL_PATH = r"models\siliconvision_best.pth"

model = SmallUNet().to(device)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print(
    "Best model loaded successfully."
)

# ============================================================
# LPIPS model
# ============================================================

print("Loading LPIPS model...")

lpips_model = lpips.LPIPS(
    net="alex"
).to(device)

lpips_model.eval()

print("LPIPS model loaded successfully.")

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
# Image preprocessing
# ============================================================

def preprocess_image(
    image_bytes
):

    # Read image using PIL
    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    # Convert PIL → NumPy
    image = np.array(image)

    original_height, original_width = (
        image.shape[:2]
    )

    # --------------------------------------------------------
    # Resize while preserving aspect ratio
    # --------------------------------------------------------

    target_size = 256

    scale = min(
        target_size / original_width,
        target_size / original_height
    )

    new_width = max(
        1,
        int(original_width * scale)
    )

    new_height = max(
        1,
        int(original_height * scale)
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


    # --------------------------------------------------------
    # Create padded 256x256 image
    # --------------------------------------------------------

    padded = np.zeros(
        (target_size, target_size, 3),
        dtype=np.uint8
    )

    # Center the image
    x_offset = (
        target_size - new_width
    ) // 2

    y_offset = (
        target_size - new_height
    ) // 2

    padded[
        y_offset:
        y_offset + new_height,
        x_offset:
        x_offset + new_width
    ] = resized


    # --------------------------------------------------------
    # Convert to tensor
    # --------------------------------------------------------

    tensor = (
        torch.from_numpy(
            padded
        )
        .float()
        / 255.0
    )

    # HWC → CHW
    tensor = tensor.permute(
        2, 0, 1
    )

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    return (
        tensor,
        original_width,
        original_height
    )


# ============================================================
# Postprocessing
# ============================================================

def postprocess_image(
    tensor,
    original_width,
    original_height
):

    # Remove batch dimension
    image = tensor.squeeze(0)

    # Move GPU → CPU
    image = image.detach().cpu()

    # CHW → HWC
    image = image.permute(
        1, 2, 0
    ).numpy()

    # Clamp valid image range
    image = np.clip(
        image,
        0.0,
        1.0
    )

    # Convert to uint8
    image = (
        image * 255.0
    ).astype(np.uint8)


    # --------------------------------------------------------
    # Crop the padding
    # --------------------------------------------------------

    target_size = 256

    scale = min(
        target_size / original_width,
        target_size / original_height
    )

    new_width = max(
        1,
        int(original_width * scale)
    )

    new_height = max(
        1,
        int(original_height * scale)
    )

    x_offset = (
        target_size - new_width
    ) // 2

    y_offset = (
        target_size - new_height
    ) // 2

    image = image[
        y_offset:
        y_offset + new_height,
        x_offset:
        x_offset + new_width
    ]


    # --------------------------------------------------------
    # Restore original image dimensions
    # --------------------------------------------------------

    image = cv2.resize(
        image,
        (
            original_width,
            original_height
        ),
        interpolation=cv2.INTER_CUBIC
    )


    # RGB → BGR for OpenCV encoding
    image = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    return image


# ============================================================
# Health check
# ============================================================

@app.get("/")
def root():

    return {
        "project": "SiliconVision",
        "status": "running",
        "device": str(device)
    }


# ============================================================
# Model information
# ============================================================

@app.get("/info")
def info():

    return {
        "project": "SiliconVision",
        "model": "Small U-Net",
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "CPU"
        ),
        "checkpoint": MODEL_PATH,
        "checkpoint_epoch": checkpoint.get(
            "epoch",
            None
        ),
        "validation_psnr": checkpoint.get(
            "validation_psnr",
            None
        )
    }


# ============================================================
# Image restoration endpoint
# ============================================================

@app.post("/restore")
async def restore_image(
    file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # Read uploaded file
    # --------------------------------------------------------

    image_bytes = await file.read()

    if not image_bytes:

        return {
            "error": "Uploaded file is empty."
        }


    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    try:

        input_tensor, original_width, original_height = (
            preprocess_image(
                image_bytes
            )
        )

    except Exception as e:

        return {
            "error": f"Could not read image: {str(e)}"
        }


    input_tensor = input_tensor.to(
        device
    )


    # --------------------------------------------------------
    # Inference timing
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.synchronize()

    start_time = time.perf_counter()


    with torch.no_grad():

        restored_tensor = model(
            input_tensor
        )


    if torch.cuda.is_available():

        torch.cuda.synchronize()

    end_time = time.perf_counter()


    inference_time_ms = (
        end_time - start_time
    ) * 1000


    # --------------------------------------------------------
    # Postprocess
    # --------------------------------------------------------

    restored_image = postprocess_image(
        restored_tensor,
        original_width,
        original_height
    )


    # --------------------------------------------------------
    # Encode PNG
    # --------------------------------------------------------

    success, encoded_image = cv2.imencode(
        ".png",
        restored_image
    )

    if not success:

        return {
            "error": "Could not encode restored image."
        }


    # --------------------------------------------------------
    # Return restored image
    # --------------------------------------------------------

    return Response(
        content=encoded_image.tobytes(),
        media_type="image/png",
        headers={
            "X-Inference-Time-ms":
                f"{inference_time_ms:.2f}"
        }
    )
# ============================================================
# Evaluation metric functions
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

    return float(
        10 * np.log10(1.0 / mse)
    )


def calculate_ssim(
    predicted,
    target
):

    predicted_np = (
        predicted
        .detach()
        .cpu()
        .squeeze(0)
        .permute(1, 2, 0)
        .numpy()
    )

    target_np = (
        target
        .detach()
        .cpu()
        .squeeze(0)
        .permute(1, 2, 0)
        .numpy()
    )

    predicted_np = np.clip(
        predicted_np,
        0.0,
        1.0
    )

    target_np = np.clip(
        target_np,
        0.0,
        1.0
    )

    return float(
        structural_similarity(
            target_np,
            predicted_np,
            channel_axis=2,
            data_range=1.0
        )
    )


def calculate_lpips(
    predicted,
    target
):

    # LPIPS expects values in [-1, 1]
    predicted_lpips = (
        predicted * 2.0
    ) - 1.0

    target_lpips = (
        target * 2.0
    ) - 1.0

    score = lpips_model(
        predicted_lpips,
        target_lpips
    )

    return float(
        score.item()
    )
# ============================================================
# Evaluation endpoint
# ============================================================

@app.post("/evaluate")
async def evaluate_images(
    degraded_file: UploadFile = File(...),
    clean_file: UploadFile = File(...)
):

    # --------------------------------------------------------
    # Read uploaded files
    # --------------------------------------------------------

    degraded_bytes = await degraded_file.read()
    clean_bytes = await clean_file.read()

    if not degraded_bytes:
        raise HTTPException(
            status_code=400,
            detail="Degraded image is empty."
        )

    if not clean_bytes:
        raise HTTPException(
            status_code=400,
            detail="Clean/reference image is empty."
        )


    # --------------------------------------------------------
    # Preprocess degraded image
    # --------------------------------------------------------

    try:

        degraded_tensor, degraded_width, degraded_height = (
            preprocess_image(
                degraded_bytes
            )
        )

        clean_tensor, clean_width, clean_height = (
            preprocess_image(
                clean_bytes
            )
        )

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=f"Could not read images: {str(e)}"
        )


    # --------------------------------------------------------
    # Make sure reference dimensions match
    # --------------------------------------------------------

    if (
        degraded_width != clean_width
        or
        degraded_height != clean_height
    ):

        raise HTTPException(
            status_code=400,
            detail=(
                "Degraded and clean images must "
                "have the same dimensions."
            )
        )


    # --------------------------------------------------------
    # Move tensors to GPU
    # --------------------------------------------------------

    degraded_tensor = (
        degraded_tensor.to(device)
    )

    clean_tensor = (
        clean_tensor.to(device)
    )


    # --------------------------------------------------------
    # Model inference
    # --------------------------------------------------------

    if torch.cuda.is_available():

        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():

        restored_tensor = model(
            degraded_tensor
        )

    if torch.cuda.is_available():

        torch.cuda.synchronize()

    end_time = time.perf_counter()

    inference_time_ms = (
        end_time - start_time
    ) * 1000


    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    restored_psnr = calculate_psnr(
        restored_tensor,
        clean_tensor
    )

    restored_ssim = calculate_ssim(
        restored_tensor,
        clean_tensor
    )

    restored_lpips = calculate_lpips(
        restored_tensor,
        clean_tensor
    )


    # --------------------------------------------------------
    # Calculate degraded baseline metrics
    # --------------------------------------------------------

    degraded_psnr = calculate_psnr(
        degraded_tensor,
        clean_tensor
    )

    degraded_ssim = calculate_ssim(
        degraded_tensor,
        clean_tensor
    )

    degraded_lpips = calculate_lpips(
        degraded_tensor,
        clean_tensor
    )


    # --------------------------------------------------------
    # Create restored image
    # --------------------------------------------------------

    restored_image = postprocess_image(
        restored_tensor,
        degraded_width,
        degraded_height
    )


    # --------------------------------------------------------
    # Encode restored image as PNG
    # --------------------------------------------------------

    success, encoded_image = cv2.imencode(
        ".png",
        restored_image
    )

    if not success:

        raise HTTPException(
            status_code=500,
            detail="Could not encode restored image."
        )


    # --------------------------------------------------------
    # Convert image to Base64
    # --------------------------------------------------------

    restored_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")


    # --------------------------------------------------------
    # Return complete evaluation result
    # --------------------------------------------------------

    return {
        "project": "SiliconVision",

        "image_width": degraded_width,
        "image_height": degraded_height,

        "inference_time_ms": round(
            inference_time_ms,
            2
        ),

        "degraded": {
            "psnr": round(
                degraded_psnr,
                4
            ),
            "ssim": round(
                degraded_ssim,
                6
            ),
            "lpips": round(
                degraded_lpips,
                6
            )
        },

        "restored": {
            "psnr": round(
                restored_psnr,
                4
            ),
            "ssim": round(
                restored_ssim,
                6
            ),
            "lpips": round(
                restored_lpips,
                6
            )
        },

        "improvement": {
            "psnr": round(
                restored_psnr - degraded_psnr,
                4
            ),
            "ssim": round(
                restored_ssim - degraded_ssim,
                6
            ),
            "lpips": round(
                restored_lpips - degraded_lpips,
                6
            )
        },

        "restored_image_base64":
            restored_base64
    }