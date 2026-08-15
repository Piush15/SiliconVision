import os
import cv2
import torch
from torch.utils.data import Dataset


class RestorationDataset(Dataset):
    def __init__(self, clean_dir, degraded_dir):
        self.clean_dir = clean_dir
        self.degraded_dir = degraded_dir

        # Get all JPG files
        self.clean_images = sorted(
            [
                f for f in os.listdir(clean_dir)
                if f.lower().endswith(".jpg")
            ]
        )

        self.degraded_images = sorted(
            [
                f for f in os.listdir(degraded_dir)
                if f.lower().endswith(".jpg")
            ]
        )

        # Make sure both folders contain the same number of images
        if len(self.clean_images) != len(self.degraded_images):
            raise ValueError(
                f"Number of clean images ({len(self.clean_images)}) "
                f"does not match number of degraded images "
                f"({len(self.degraded_images)})"
            )

    def __len__(self):
        return len(self.clean_images)

    def __getitem__(self, index):
        # Get filenames
        clean_name = self.clean_images[index]
        degraded_name = self.degraded_images[index]

        # Build complete paths
        clean_path = os.path.join(self.clean_dir, clean_name)
        degraded_path = os.path.join(self.degraded_dir, degraded_name)

        # Read images using OpenCV
        clean = cv2.imread(clean_path)
        degraded = cv2.imread(degraded_path)

        # Check that images were successfully loaded
        if clean is None:
            raise ValueError(f"Could not read clean image: {clean_path}")

        if degraded is None:
            raise ValueError(
                f"Could not read degraded image: {degraded_path}"
            )

        # Convert BGR → RGB
        clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
        degraded = cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB)

        # Convert uint8 [0, 255] → float32 [0, 1]
        clean = clean.astype("float32") / 255.0
        degraded = degraded.astype("float32") / 255.0

        # Convert HWC → CHW
        clean = torch.from_numpy(clean).permute(2, 0, 1)
        degraded = torch.from_numpy(degraded).permute(2, 0, 1)

        return degraded, clean