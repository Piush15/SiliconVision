import torch
from torch.utils.data import DataLoader

from dataset import RestorationDataset


# Paths to our fixed validation dataset
clean_dir = r"data\processed\valid\clean"
degraded_dir = r"data\processed\valid\degraded"


# Create dataset
dataset = RestorationDataset(
    clean_dir=clean_dir,
    degraded_dir=degraded_dir
)


# Create DataLoader
dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=True
)


# Get one batch
degraded, clean = next(iter(dataloader))


# Display information
print("Dataset size:", len(dataset))
print("Batch size:", degraded.shape[0])
print("Degraded shape:", degraded.shape)
print("Clean shape:", clean.shape)
print("dtype:", degraded.dtype)

print("Degraded min:", degraded.min().item())
print("Degraded max:", degraded.max().item())

print("Clean min:", clean.min().item())
print("Clean max:", clean.max().item())