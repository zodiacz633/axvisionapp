from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "KolektorSDD"
LABELS_PATH = PROJECT_ROOT / "labels.csv"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

RANDOM_SEED = 42
TRAIN_GROUP_FRACTION = 0.70
VALIDATION_GROUP_FRACTION = 0.14
TEST_GROUP_FRACTION = 0.16

PREPROCESSING = {
    "version": 1,
    "grayscale": "Pillow convert('L')",
    "orientation": "apply EXIF orientation before grayscale conversion",
    "resize": {
        "width": 64,
        "height": 160,
        "method": "aspect-preserving bilinear resize with centered mean-gray padding",
    },
    "hog": {
        "orientations": 9,
        "pixels_per_cell": [8, 8],
        "cells_per_block": [2, 2],
        "block_norm": "L2-Hys",
        "transform_sqrt": False,
    },
    "brightness_statistics": [
        "mean",
        "standard_deviation",
        "percentile_10",
        "percentile_50",
        "percentile_90",
    ],
}

TEST_SAMPLES_PER_CLASS = 4
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
