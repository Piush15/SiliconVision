import torch

from backend.utils.train_dataset import TrainingRestorationDataset


# Training images
image_dir = r"data\raw\wafer_defect\train\images"


# Create dataset
dataset = TrainingRestorationDataset(
    image_dir=image_dir
)


print("Dataset size:", len(dataset))


# Get one degraded/clean pair
degraded, clean = dataset[0]


print("Degraded shape:", degraded.shape)
print("Clean shape:", clean.shape)

print("Degraded dtype:", degraded.dtype)
print("Clean dtype:", clean.dtype)

print("Degraded min:", degraded.min().item())
print("Degraded max:", degraded.max().item())

print("Clean min:", clean.min().item())
print("Clean max:", clean.max().item())


# Verify shape
assert degraded.shape == (3, 256, 256)
assert clean.shape == (3, 256, 256)

print("Shape check: PASSED")


# Verify range
assert degraded.min().item() >= 0.0
assert degraded.max().item() <= 1.0

assert clean.min().item() >= 0.0
assert clean.max().item() <= 1.0

print("Range check: PASSED")

print("Training dataset test completed successfully!")