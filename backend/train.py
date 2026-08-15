import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from backend.model.unet import SmallUNet
from backend.utils.train_dataset import TrainingRestorationDataset
from backend.utils.dataset import RestorationDataset


# ============================================================
# Configuration
# ============================================================

BATCH_SIZE = 8
LEARNING_RATE = 1e-4

# We will first run ONE epoch as a training smoke test.
EPOCHS = 1

NUM_WORKERS = 0

CHECKPOINT_DIR = "models"
CHECKPOINT_PATH = os.path.join(
    CHECKPOINT_DIR,
    "siliconvision_unet.pth"
)


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("SiliconVision Restoration Training")
print("=" * 60)

print("Device:", device)

if torch.cuda.is_available():
    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


# ============================================================
# Training Dataset
# ============================================================

train_image_dir = (
    r"data\raw\wafer_defect\train\images"
)

train_dataset = TrainingRestorationDataset(
    image_dir=train_image_dir
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

print("Training images:", len(train_dataset))
print("Training batches:", len(train_loader))


# ============================================================
# Validation Dataset
# ============================================================

valid_clean_dir = (
    r"data\processed\valid\clean"
)

valid_degraded_dir = (
    r"data\processed\valid\degraded"
)

valid_dataset = RestorationDataset(
    clean_dir=valid_clean_dir,
    degraded_dir=valid_degraded_dir
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

print("Validation images:", len(valid_dataset))
print("Validation batches:", len(valid_loader))


# ============================================================
# Model
# ============================================================

model = SmallUNet().to(device)

print("Model created.")


# ============================================================
# Loss Function
# ============================================================

criterion = nn.L1Loss()


# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# Training Loop
# ============================================================

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0

    print()
    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch_index, (degraded, clean) in enumerate(
        train_loader
    ):

        # Move data to GPU
        degraded = degraded.to(
            device,
            non_blocking=True
        )

        clean = clean.to(
            device,
            non_blocking=True
        )

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        restored = model(degraded)

        # Calculate loss
        loss = criterion(
            restored,
            clean
        )

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        running_loss += loss.item()

        # Print progress every 50 batches
        if (batch_index + 1) % 50 == 0:

            average_loss = (
                running_loss /
                (batch_index + 1)
            )

            print(
                f"Batch "
                f"{batch_index + 1}/"
                f"{len(train_loader)} "
                f"- Loss: "
                f"{average_loss:.6f}"
            )

    epoch_loss = (
        running_loss /
        len(train_loader)
    )

    print(
        f"Training Loss: {epoch_loss:.6f}"
    )


# ============================================================
# Validation
# ============================================================

print()
print("Running validation...")

model.eval()

total_mse = 0.0
total_images = 0

with torch.no_grad():

    for degraded, clean in valid_loader:

        degraded = degraded.to(
            device,
            non_blocking=True
        )

        clean = clean.to(
            device,
            non_blocking=True
        )

        restored = model(degraded)

        # MSE for PSNR calculation
        mse = torch.mean(
            (restored - clean) ** 2,
            dim=(1, 2, 3)
        )

        total_mse += mse.sum().item()

        total_images += degraded.size(0)


average_mse = (
    total_mse /
    total_images
)

# Avoid log(0)
average_mse = max(
    average_mse,
    1e-10
)

psnr = 10 * torch.log10(
    torch.tensor(
        1.0 / average_mse
    )
).item()

print(
    f"Validation MSE: {average_mse:.8f}"
)

print(
    f"Validation PSNR: {psnr:.4f} dB"
)


# ============================================================
# Save Model
# ============================================================

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": EPOCHS,
        "validation_psnr": psnr,
    },
    CHECKPOINT_PATH
)

print()
print(
    f"Model checkpoint saved to:"
)
print(
    CHECKPOINT_PATH
)

print()
print("Training completed successfully!")