import os
import cv2
import torch
from torch.utils.data import Dataset

from backend.utils.degradation import random_degradation


class TrainingRestorationDataset(Dataset):
    """
    Dataset for restoration training.

    Loads clean semiconductor images and creates
    degraded versions on-the-fly.
    """

    def __init__(self, image_dir):
        self.image_dir = image_dir

        # Find all JPG images
        self.images = sorted(
            [
                f for f in os.listdir(image_dir)
                if f.lower().endswith(".jpg")
            ]
        )

        if len(self.images) == 0:
            raise ValueError(
                f"No JPG images found in: {image_dir}"
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        # --------------------------------------------------
        # 1. Get image path
        # --------------------------------------------------

        image_name = self.images[index]

        image_path = os.path.join(
            self.image_dir,
            image_name
        )

        # --------------------------------------------------
        # 2. Read clean image
        # --------------------------------------------------

        clean = cv2.imread(image_path)

        if clean is None:
            raise ValueError(
                f"Could not read image: {image_path}"
            )

        # --------------------------------------------------
        # 3. Convert BGR → RGB
        # --------------------------------------------------

        clean = cv2.cvtColor(
            clean,
            cv2.COLOR_BGR2RGB
        )

        # --------------------------------------------------
        # 4. Resize while preserving aspect ratio
        # --------------------------------------------------

        height, width = clean.shape[:2]

        target_size = 256

        scale = min(
            target_size / width,
            target_size / height
        )

        new_width = max(
            1,
            int(width * scale)
        )

        new_height = max(
            1,
            int(height * scale)
        )

        clean = cv2.resize(
            clean,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        # --------------------------------------------------
        # 5. Pad image to 256 × 256
        # --------------------------------------------------

        padded = torch.zeros(
            (target_size, target_size, 3),
            dtype=torch.uint8
        )

        h, w = clean.shape[:2]

        y_offset = (target_size - h) // 2
        x_offset = (target_size - w) // 2

        clean_tensor_hwc = torch.from_numpy(clean)

        padded[
            y_offset:y_offset + h,
            x_offset:x_offset + w
        ] = clean_tensor_hwc

        # --------------------------------------------------
        # 6. Convert padded tensor back to NumPy
        # --------------------------------------------------

        clean_numpy = padded.numpy()

        # --------------------------------------------------
        # 7. Create degraded image using existing
        #    NumPy/OpenCV degradation pipeline
        # --------------------------------------------------

        degraded_numpy = random_degradation(
            clean_numpy
        )

        # --------------------------------------------------
        # 8. Convert clean image to float tensor
        # --------------------------------------------------

        clean_float = (
            clean_numpy.astype("float32") / 255.0
        )

        clean_tensor = torch.from_numpy(
            clean_float
        ).permute(2, 0, 1)

        # --------------------------------------------------
        # 9. Convert degraded image to float tensor
        # --------------------------------------------------

        degraded_float = (
            degraded_numpy.astype("float32") / 255.0
        )

        degraded_tensor = torch.from_numpy(
            degraded_float
        ).permute(2, 0, 1)

        # --------------------------------------------------
        # 10. Make sure values stay within [0, 1]
        # --------------------------------------------------

        clean_tensor = torch.clamp(
            clean_tensor,
            0.0,
            1.0
        )

        degraded_tensor = torch.clamp(
            degraded_tensor,
            0.0,
            1.0
        )

        return degraded_tensor, clean_tensor