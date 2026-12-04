import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_inspector.dataset import collect_labels, read_labels_csv, write_labels_csv
from vision_inspector.splitting import (
    build_split_manifest,
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)


def _create_pair(group_dir: Path, part: int, defect: bool = False) -> None:
    group_dir.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.full((16, 8), 180, dtype=np.uint8), mode="L")
    image.save(group_dir / f"Part{part}.jpg", format="JPEG")
    pixels = np.zeros((16, 8), dtype=np.uint8)
    if defect:
        pixels[4, 3] = 1
    Image.fromarray(pixels, mode="L").save(group_dir / f"Part{part}_label.bmp", format="BMP")


def test_collect_labels_uses_any_positive_mask_pixel_and_relative_paths(tmp_path: Path) -> None:
    group = tmp_path / "data" / "KolektorSDD" / "kos01"
    _create_pair(group, 0)
    _create_pair(group, 1, defect=True)

    rows = collect_labels(group.parent, tmp_path)

    assert [row["label"] for row in rows] == [0, 1]
    assert rows[0]["image_path"] == "data/KolektorSDD/kos01/Part0.jpg"
    assert rows[0]["mask_path"] == "data/KolektorSDD/kos01/Part0_label.bmp"
    assert all(not Path(row["image_path"]).is_absolute() for row in rows)


def test_collect_labels_fails_on_missing_or_mismatched_mask(tmp_path: Path) -> None:
    group = tmp_path / "data" / "KolektorSDD" / "kos01"
    _create_pair(group, 0)
    (group / "Part0_label.bmp").unlink()
    with pytest.raises(FileNotFoundError, match="Missing mask"):
        collect_labels(group.parent, tmp_path)

    _create_pair(group, 0)
    _create_pair(group, 1)
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8), mode="L").save(
        group / "Part1_label.bmp", format="BMP"
    )
    with pytest.raises(ValueError, match="dimensions differ"):
        collect_labels(group.parent, tmp_path)


def test_labels_csv_round_trip_is_deterministic(tmp_path: Path) -> None:
    group = tmp_path / "data" / "KolektorSDD" / "kos01"
    _create_pair(group, 1, defect=True)
    _create_pair(group, 0)
    output = tmp_path / "labels.csv"

    first = write_labels_csv(output, group.parent, tmp_path)
    content = output.read_bytes()
    second = write_labels_csv(output, group.parent, tmp_path)

    assert first == second
    assert output.read_bytes() == content
    assert read_labels_csv(output) == first
    with output.open("r", encoding="utf-8-sig", newline="") as file:
        assert next(csv.reader(file)) == ["image_path", "mask_path", "label", "group"]


def _balanced_rows(group_count: int = 50) -> list[dict[str, object]]:
    rows = []
    for group_index in range(1, group_count + 1):
        group = f"kos{group_index:02d}"
        rows.extend(
            [
                {"group": group, "image_path": f"{group}/normal.jpg", "label": 0},
                {"group": group, "image_path": f"{group}/defect.jpg", "label": 1},
            ]
        )
    return rows


def test_group_splits_are_disjoint_complete_and_seed_reproducible() -> None:
    rows = _balanced_rows()
    first = build_split_manifest(rows, seed=17)
    second = build_split_manifest(rows, seed=17)

    assert first == second
    assert first["group_counts"] == {"train": 35, "validation": 7, "test": 8}
    validate_split_manifest(first, rows)

    groups = [set(first["splits"][name]["groups"]) for name in ("train", "validation", "test")]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert set.union(*groups) == {row["group"] for row in rows}


def test_saved_split_reader_rejects_group_overlap(tmp_path: Path) -> None:
    manifest = build_split_manifest(_balanced_rows(), seed=17)
    manifest["splits"]["test"]["groups"].append(manifest["splits"]["train"]["groups"][0])
    manifest["group_counts"]["test"] += 1
    path = tmp_path / "splits.json"
    write_split_manifest(manifest, path)

    with pytest.raises(ValueError, match="Group overlap"):
        read_split_manifest(path)
