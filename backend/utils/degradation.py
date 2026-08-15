import cv2
import numpy as np
import random


def add_gaussian_noise(image, sigma=15):
    """
    Add Gaussian noise to an image.

    sigma controls the noise strength.
    Higher sigma = more noise.
    """

    noise = np.random.normal(
        0,
        sigma,
        image.shape
    ).astype(np.float32)

    noisy = image.astype(np.float32) + noise

    noisy = np.clip(noisy, 0, 255)

    return noisy.astype(np.uint8)


def add_blur(image, kernel_size=5):
    """
    Apply Gaussian blur.

    kernel_size must be an odd number.
    """

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )


def reduce_resolution(image, scale=2):
    """
    Reduce image resolution and then resize it back.

    This simulates resolution loss.
    """

    height, width = image.shape[:2]

    small_width = max(1, width // scale)
    small_height = max(1, height // scale)

    small = cv2.resize(
        image,
        (small_width, small_height),
        interpolation=cv2.INTER_AREA
    )

    restored = cv2.resize(
        small,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    return restored


def add_jpeg_compression(image, quality=50):
    """
    Simulate JPEG compression artifacts.

    Lower quality = stronger compression.
    """

    encode_parameters = [
        cv2.IMWRITE_JPEG_QUALITY,
        quality
    ]

    success, encoded = cv2.imencode(
        ".jpg",
        image,
        encode_parameters
    )

    if not success:
        return image

    return cv2.imdecode(
        encoded,
        cv2.IMREAD_COLOR
    )


def random_degradation(image):
    """
    Apply a random combination of realistic
    image acquisition degradations.
    """

    degraded = image.copy()

    # Randomly select degradation type
    degradation_type = random.choice([
        "noise",
        "blur",
        "resolution",
        "compression",
        "noise_blur",
        "noise_resolution"
    ])

    if degradation_type == "noise":

        sigma = random.uniform(8, 25)

        degraded = add_gaussian_noise(
            degraded,
            sigma
        )

    elif degradation_type == "blur":

        kernel_size = random.choice([
            3,
            5,
            7
        ])

        degraded = add_blur(
            degraded,
            kernel_size
        )

    elif degradation_type == "resolution":

        scale = random.choice([
            2,
            3,
            4
        ])

        degraded = reduce_resolution(
            degraded,
            scale
        )

    elif degradation_type == "compression":

        quality = random.randint(
            30,
            70
        )

        degraded = add_jpeg_compression(
            degraded,
            quality
        )

    elif degradation_type == "noise_blur":

        sigma = random.uniform(
            8,
            20
        )

        degraded = add_gaussian_noise(
            degraded,
            sigma
        )

        kernel_size = random.choice([
            3,
            5
        ])

        degraded = add_blur(
            degraded,
            kernel_size
        )

    elif degradation_type == "noise_resolution":

        sigma = random.uniform(
            8,
            20
        )

        degraded = add_gaussian_noise(
            degraded,
            sigma
        )

        scale = random.choice([
            2,
            3
        ])

        degraded = reduce_resolution(
            degraded,
            scale
        )

    return degraded
def controlled_degradation(image, severity="moderate"):
    """
    Apply controlled image degradation.

    severity:
        mild
        moderate
        severe
    """

    if severity not in ["mild", "moderate", "severe"]:
        raise ValueError(
            "Severity must be: mild, moderate, or severe"
        )

    degraded = image.copy()

    # --------------------------------------------------
    # MILD
    # --------------------------------------------------

    if severity == "mild":

        degraded = add_gaussian_noise(
            degraded,
            sigma=8
        )

        degraded = add_blur(
            degraded,
            kernel_size=3
        )

        degraded = add_jpeg_compression(
            degraded,
            quality=75
        )

    # --------------------------------------------------
    # MODERATE
    # --------------------------------------------------

    elif severity == "moderate":

        degraded = add_gaussian_noise(
            degraded,
            sigma=15
        )

        degraded = add_blur(
            degraded,
            kernel_size=5
        )

        degraded = reduce_resolution(
            degraded,
            scale=2
        )

        degraded = add_jpeg_compression(
            degraded,
            quality=55
        )

    # --------------------------------------------------
    # SEVERE
    # --------------------------------------------------

    elif severity == "severe":

        degraded = add_gaussian_noise(
            degraded,
            sigma=25
        )

        degraded = add_blur(
            degraded,
            kernel_size=7
        )

        degraded = reduce_resolution(
            degraded,
            scale=3
        )

        degraded = add_jpeg_compression(
            degraded,
            quality=35
        )

    return degraded