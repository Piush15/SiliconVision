import torch
from torch.utils.data import DataLoader

from backend.model.unet import SmallUNet
from backend.utils.dataset import RestorationDataset


# --------------------------------------------------
# 1. Select device
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# --------------------------------------------------
# 2. Load validation dataset
# --------------------------------------------------

clean_dir = r"data\processed\valid\clean"
degraded_dir = r"data\processed\valid\degraded"

dataset = RestorationDataset(
    clean_dir=clean_dir,
    degraded_dir=degraded_dir
)


# --------------------------------------------------
# 3. Create DataLoader
# --------------------------------------------------

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)


# --------------------------------------------------
# 4. Get one batch
# --------------------------------------------------

degraded, clean = next(iter(dataloader))

print("Input shape:", degraded.shape)
print("Target shape:", clean.shape)


# --------------------------------------------------
# 5. Move images to GPU
# --------------------------------------------------

degraded = degraded.to(device)
clean = clean.to(device)


# --------------------------------------------------
# 6. Create model
# --------------------------------------------------

model = SmallUNet().to(device)

print("Model created successfully.")


# --------------------------------------------------
# 7. Run one forward pass
# --------------------------------------------------

with torch.no_grad():
    restored = model(degraded)


# --------------------------------------------------
# 8. Display output information
# --------------------------------------------------

print("Output shape:", restored.shape)
print("Output dtype:", restored.dtype)

print("Output min:", restored.min().item())
print("Output max:", restored.max().item())


# --------------------------------------------------
# 9. Check output shape
# --------------------------------------------------

assert restored.shape == degraded.shape

print("Output shape check: PASSED")


# --------------------------------------------------
# 10. Check output range
# --------------------------------------------------

assert restored.min().item() >= 0.0
assert restored.max().item() <= 1.0

print("Output range check: PASSED")


# --------------------------------------------------
# 11. GPU memory information
# --------------------------------------------------

if torch.cuda.is_available():

    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    reserved = torch.cuda.memory_reserved() / (1024 ** 2)

    print(f"GPU memory allocated: {allocated:.2f} MB")
    print(f"GPU memory reserved: {reserved:.2f} MB")


print("Model test completed successfully!")