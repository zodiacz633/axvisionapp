import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from vision_inspector.config import DATA_ROOT, LABELS_PATH, PROJECT_ROOT

CSV_COLUMNS = ("image_path", "mask_path", "label", "group")
GROUP_PATTERN = re.compile(r"^kos\d{2}$")
IMAGE_PATTERN = re.compile(r"^Part(\d+)\.jpg$", re.IGNORECASE)


def _read_pair(image_path: Path, mask_path: Path) -> int:
    try:
        with Image.open(image_path) as image:
            if image.format != "JPEG":
                raise ValueError(f"Expected JPEG image: {image_path}")
            image.load()
            image_size = image.size

        with Image.open(mask_path) as mask:
            if mask.format != "BMP":
                raise ValueError(f"Expected BMP mask: {mask_path}")
            mask.load()
            if mask.size != image_size:
                raise ValueError(
                    f"Image and mask dimensions differ: {image_path} {image_size}, "
                    f"{mask_path} {mask.size}"
                )
            pixels = np.asarray(mask.convert("L"))
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Cannot decode image/mask pair: {image_path}, {mask_path}") from exc

    return int(bool(np.any(pixels > 0)))


def collect_labels(data_root: Path = DATA_ROOT, project_root: Path = PROJECT_ROOT) -> list[dict[str, Any]]:
    data_root = data_root.resolve()
    project_root = project_root.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_root}")

    groups = sorted(
        (path for path in data_root.iterdir() if path.is_dir() and GROUP_PATTERN.fullmatch(path.name)),
        key=lambda path: path.name,
    )
    if not groups:
        raise ValueError(f"No kosXX group folders found under {data_root}")

    rows: list[dict[str, Any]] = []
    for group_dir in groups:
        jpg_files = [
            path
            for path in group_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".jpg"
        ]
        unexpected_images = [
            path for path in jpg_files if not IMAGE_PATTERN.fullmatch(path.name)
        ]
        if unexpected_images:
            raise ValueError(
                f"Unexpected JPG naming in {group_dir}: "
                f"{', '.join(path.name for path in unexpected_images)}"
            )
        images = [
            path
            for path in jpg_files
            if IMAGE_PATTERN.fullmatch(path.name)
        ]
        images.sort(key=lambda path: int(IMAGE_PATTERN.fullmatch(path.name).group(1)))
        masks = {path.name for path in group_dir.glob("*_label.bmp") if path.is_file()}

        for image_path in images:
            mask_path = image_path.with_name(f"{image_path.stem}_label.bmp")
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing mask for {image_path}: expected {mask_path.name}")
            label = _read_pair(image_path, mask_path)
            rows.append(
                {
                    "image_path": image_path.resolve().relative_to(project_root).as_posix(),
                    "mask_path": mask_path.resolve().relative_to(project_root).as_posix(),
                    "label": label,
                    "group": group_dir.name,
                }
            )
            masks.discard(mask_path.name)

        if masks:
            raise ValueError(f"Orphan masks in {group_dir}: {', '.join(sorted(masks))}")
        if not images:
            raise ValueError(f"No PartN.jpg images found in {group_dir}")

    if len({row["image_path"] for row in rows}) != len(rows):
        raise ValueError("Duplicate image paths found while building labels")
    return rows


def write_labels_csv(
    output_path: Path = LABELS_PATH,
    data_root: Path = DATA_ROOT,
    project_root: Path = PROJECT_ROOT,
) -> list[dict[str, Any]]:
    rows = collect_labels(data_root=data_root, project_root=project_root)
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f"{output_path.name}.tmp")
    try:
        with temporary_path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return rows


def read_labels_csv(path: Path = LABELS_PATH) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != CSV_COLUMNS:
            raise ValueError(f"labels.csv must have columns: {', '.join(CSV_COLUMNS)}")
        rows = []
        for row in reader:
            if row["label"] not in {"0", "1"}:
                raise ValueError(f"Invalid label in labels.csv: {row['label']}")
            image_path = Path(row["image_path"])
            mask_path = Path(row["mask_path"])
            if image_path.is_absolute() or mask_path.is_absolute():
                raise ValueError("labels.csv paths must be relative")
            rows.append(
                {
                    "image_path": image_path.as_posix(),
                    "mask_path": mask_path.as_posix(),
                    "label": int(row["label"]),
                    "group": row["group"],
                }
            )
    if not rows:
        raise ValueError("labels.csv contains no records")
    return rows


def main() -> None:
    rows = write_labels_csv()
    normal = sum(row["label"] == 0 for row in rows)
    defect = sum(row["label"] == 1 for row in rows)
    print(f"Wrote {LABELS_PATH.relative_to(PROJECT_ROOT)}: {len(rows)} samples")
    print(f"Normal: {normal}; defect: {defect}")


if __name__ == "__main__":
    main()
