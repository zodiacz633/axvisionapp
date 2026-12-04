from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.feature import hog

from vision_inspector.config import MAX_IMAGE_PIXELS, PREPROCESSING

_SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_grayscale(source: Path | bytes) -> np.ndarray:
    try:
        if isinstance(source, bytes):
            image_context = Image.open(BytesIO(source))
        else:
            image_context = Image.open(source)
        with image_context as image:
            if image.format not in _SUPPORTED_IMAGE_FORMATS:
                raise ValueError("Unsupported image format; use JPEG, PNG, or WebP")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the supported pixel limit")
            image.load()
            with ImageOps.exif_transpose(image) as oriented:
                grayscale = oriented.convert("L")
            target_width = PREPROCESSING["resize"]["width"]
            target_height = PREPROCESSING["resize"]["height"]
            scale = min(target_width / grayscale.width, target_height / grayscale.height)
            resized_size = (
                max(1, round(grayscale.width * scale)),
                max(1, round(grayscale.height * scale)),
            )
            resized = grayscale.resize(resized_size, Image.Resampling.BILINEAR)
            background = int(np.asarray(grayscale, dtype=np.uint8).mean())
            canvas = Image.new("L", (target_width, target_height), color=background)
            offset = (
                (target_width - resized.width) // 2,
                (target_height - resized.height) // 2,
            )
            canvas.paste(resized, offset)
            return np.asarray(canvas, dtype=np.float32) / 255.0
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError) as exc:
        raise ValueError("The uploaded image is invalid or cannot be decoded") from exc


def extract_features(source: Path | bytes) -> np.ndarray:
    grayscale = decode_grayscale(source)
    hog_features = hog(
        grayscale,
        orientations=PREPROCESSING["hog"]["orientations"],
        pixels_per_cell=tuple(PREPROCESSING["hog"]["pixels_per_cell"]),
        cells_per_block=tuple(PREPROCESSING["hog"]["cells_per_block"]),
        block_norm=PREPROCESSING["hog"]["block_norm"],
        transform_sqrt=PREPROCESSING["hog"]["transform_sqrt"],
        feature_vector=True,
    )
    brightness = np.asarray(
        [
            grayscale.mean(),
            grayscale.std(),
            *np.percentile(grayscale, [10, 50, 90]),
        ],
        dtype=np.float64,
    )
    return np.concatenate((hog_features.astype(np.float64), brightness))
