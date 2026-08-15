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

START_EPOCH = 1
TOTAL_EPOCHS = 10

NUM_WORKERS = 0

CHECKPOINT_DIR = "models"

LAST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "siliconvision_latest.pth"
)

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "siliconvision_best.pth"
)


# ============================================================
# Device
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("SiliconVision Full Restoration Training")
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
# Loss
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
# Resume from the existing 1-epoch checkpoint
# ============================================================

old_checkpoint = os.path.join(
    CHECKPOINT_DIR,
    "siliconvision_unet.pth"
)

start_epoch = START_EPOCH
best_psnr = 0.0


if os.path.exists(old_checkpoint):

    print()
    print("Existing checkpoint found.")
    print("Loading:", old_checkpoint)

    checkpoint = torch.load(
        old_checkpoint,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    previous_epoch = checkpoint.get(
        "epoch",
        1
    )

    previous_psnr = checkpoint.get(
        "validation_psnr",
        0.0
    )

    start_epoch = previous_epoch + 1

    best_psnr = previous_psnr

    print(
        "Resuming from epoch:",
        start_epoch
    )

    print(
        "Previous validation PSNR:",
        f"{previous_psnr:.4f} dB"
    )

else:

    print()
    print(
        "No previous checkpoint found."
    )

    print(
        "Training will start from scratch."
    )


# ============================================================
# Validation function
# ============================================================

def validate():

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

            restored = model(
                degraded
            )

            mse = torch.mean(
                (restored - clean) ** 2,
                dim=(1, 2, 3)
            )

            total_mse += mse.sum().item()

            total_images += (
                degraded.size(0)
            )

    average_mse = (
        total_mse /
        total_images
    )

    average_mse = max(
        average_mse,
        1e-10
    )

    psnr = 10 * torch.log10(
        torch.tensor(
            1.0 / average_mse
        )
    ).item()

    return average_mse, psnr


# ============================================================
# Training
# ============================================================

os.makedirs(
    CHECKPOINT_DIR,
    exist_ok=True
)


if start_epoch > TOTAL_EPOCHS:

    print()
    print(
        "Training is already complete."
    )

else:

    for epoch in range(
        start_epoch,
        TOTAL_EPOCHS + 1
    ):

        model.train()

        running_loss = 0.0

        print()
        print("=" * 60)
        print(
            f"Epoch {epoch}/{TOTAL_EPOCHS}"
        )
        print("=" * 60)

        for batch_index, (
            degraded,
            clean
        ) in enumerate(train_loader):

            degraded = degraded.to(
                device,
                non_blocking=True
            )

            clean = clean.to(
                device,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            restored = model(
                degraded
            )

            loss = criterion(
                restored,
                clean
            )

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            if (
                batch_index + 1
            ) % 50 == 0:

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

        print()
        print(
            f"Epoch training loss: "
            f"{epoch_loss:.6f}"
        )


        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        print(
            "Running validation..."
        )

        validation_mse, validation_psnr = (
            validate()
        )

        print(
            f"Validation MSE: "
            f"{validation_mse:.8f}"
        )

        print(
            f"Validation PSNR: "
            f"{validation_psnr:.4f} dB"
        )


        # ----------------------------------------------------
        # Save latest checkpoint
        # ----------------------------------------------------

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),

                "epoch":
                    epoch,

                "training_loss":
                    epoch_loss,

                "validation_psnr":
                    validation_psnr,
            },
            LAST_CHECKPOINT
        )


        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if validation_psnr > best_psnr:

            best_psnr = validation_psnr

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "epoch":
                        epoch,

                    "training_loss":
                        epoch_loss,

                    "validation_psnr":
                        validation_psnr,
                },
                BEST_CHECKPOINT
            )

            print()
            print(
                "NEW BEST MODEL!"
            )

            print(
                f"Best PSNR: "
                f"{best_psnr:.4f} dB"
            )


# ============================================================
# Finished
# ============================================================

print()
print("=" * 60)
print("Training finished.")
print("=" * 60)

print(
    f"Best validation PSNR: "
    f"{best_psnr:.4f} dB"
)

print()
print(
    "Latest checkpoint:"
)

print(
    LAST_CHECKPOINT
)

print()
print(
    "Best checkpoint:"
)

print(
    BEST_CHECKPOINT
)