import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from vision_inspector.config import (
    ARTIFACT_DIR,
    LABELS_PATH,
    RANDOM_SEED,
    TEST_GROUP_FRACTION,
    TRAIN_GROUP_FRACTION,
    VALIDATION_GROUP_FRACTION,
)
from vision_inspector.dataset import read_labels_csv


def build_split_manifest(rows: list[dict[str, Any]], seed: int = RANDOM_SEED) -> dict[str, Any]:
    groups = sorted({row["group"] for row in rows})
    if len(groups) < 3:
        raise ValueError("At least three groups are required for train/validation/test")

    train_count = int(len(groups) * TRAIN_GROUP_FRACTION)
    validation_count = int(len(groups) * VALIDATION_GROUP_FRACTION)
    test_count = len(groups) - train_count - validation_count
    if min(train_count, validation_count, test_count) < 1:
        raise ValueError("The dataset is too small for the configured group split")

    shuffled_groups = groups.copy()
    random.Random(seed).shuffle(shuffled_groups)
    assignments = {
        "test": sorted(shuffled_groups[:test_count]),
        "validation": sorted(shuffled_groups[test_count : test_count + validation_count]),
        "train": sorted(shuffled_groups[test_count + validation_count :]),
    }

    split_data: dict[str, Any] = {}
    seen: set[str] = set()
    for split_name in ("train", "validation", "test"):
        split_groups = assignments[split_name]
        if seen.intersection(split_groups):
            raise AssertionError("Group leakage detected between dataset splits")
        seen.update(split_groups)
        split_rows = [row for row in rows if row["group"] in split_groups]
        class_support = Counter(row["label"] for row in split_rows)
        if set(class_support) != {0, 1}:
            raise ValueError(f"{split_name} split must contain both classes")
        split_data[split_name] = {
            "groups": split_groups,
            "image_paths": [row["image_path"] for row in split_rows],
            "class_support": {
                "normal": class_support[0],
                "defect": class_support[1],
            },
        }

    if seen != set(groups):
        raise AssertionError("Some groups were omitted from the split manifest")
    return {
        "schema_version": 1,
        "seed": seed,
        "group_counts": {name: len(assignments[name]) for name in ("train", "validation", "test")},
        "splits": split_data,
    }


def write_split_manifest(
    manifest: dict[str, Any],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def read_split_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    splits = manifest.get("splits", {})
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Saved split manifest must contain train, validation, and test")
    group_sets = [set(splits[name]["groups"]) for name in ("train", "validation", "test")]
    if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]:
        raise ValueError("Group overlap found in saved split manifest")
    group_counts = manifest.get("group_counts", {})
    for name in ("train", "validation", "test"):
        if group_counts.get(name) != len(splits[name]["groups"]):
            raise ValueError(f"Incorrect group count in saved {name} split")
    image_sets = [set(splits[name]["image_paths"]) for name in ("train", "validation", "test")]
    if image_sets[0] & image_sets[1] or image_sets[0] & image_sets[2] or image_sets[1] & image_sets[2]:
        raise ValueError("Image overlap found in saved split manifest")
    return manifest


def validate_split_manifest(
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    all_paths = {row["image_path"] for row in rows}
    path_to_row = {row["image_path"]: row for row in rows}
    all_groups = {row["group"] for row in rows}
    if len(all_paths) != len(rows):
        raise ValueError("Duplicate image paths found in labels.csv")

    group_sets = [
        set(manifest["splits"][name]["groups"])
        for name in ("train", "validation", "test")
    ]
    if group_sets[0] & group_sets[1] or group_sets[0] & group_sets[2] or group_sets[1] & group_sets[2]:
        raise ValueError("Group overlap found in split manifest")
    if set.union(*group_sets) != all_groups:
        raise ValueError("Saved splits do not partition all labels.csv groups")

    split_paths: list[str] = []
    for name in ("train", "validation", "test"):
        split = manifest["splits"][name]
        paths = split["image_paths"]
        if len(paths) != len(set(paths)):
            raise ValueError(f"Duplicate image paths in {name} split")
        split_paths.extend(paths)
        if any(path not in path_to_row for path in paths):
            raise ValueError(f"{name} split contains images not present in labels.csv")
        if any(path_to_row[path]["group"] not in split["groups"] for path in paths):
            raise ValueError(f"{name} split contains an image assigned to another group")
        support = Counter(path_to_row[path]["label"] for path in paths)
        if set(support) != {0, 1}:
            raise ValueError(f"{name} split must contain both classes")
        expected_support = {
            "normal": support[0],
            "defect": support[1],
        }
        if split["class_support"] != expected_support:
            raise ValueError(f"Incorrect class support recorded in {name} split")
    if set(split_paths) != all_paths or len(split_paths) != len(all_paths):
        raise ValueError("Saved splits do not partition all labels.csv images exactly once")


def main() -> None:
    if (ARTIFACT_DIR / "final_evaluation.json").exists():
        raise FileExistsError(
            "Final test evaluation is locked. Refusing to replace its split manifest."
        )
    rows = read_labels_csv(LABELS_PATH)
    manifest = build_split_manifest(rows)
    path = ARTIFACT_DIR / "splits.json"
    write_split_manifest(manifest, path)
    validate_split_manifest(manifest, rows)
    groups = [set(manifest["splits"][name]["groups"]) for name in ("train", "validation", "test")]
    assert not (groups[0] & groups[1])
    assert not (groups[0] & groups[2])
    assert not (groups[1] & groups[2])
    print(f"Saved deterministic split manifest: {path}")
    print(f"Group counts: {manifest['group_counts']}")
    for name in ("train", "validation", "test"):
        split = manifest["splits"][name]
        print(
            f"{name}: {len(split['image_paths'])} images, "
            f"{split['class_support']} class support, "
            f"{len(split['groups'])} groups"
        )
    print("Group intersections: train/validation=0, train/test=0, validation/test=0")


if __name__ == "__main__":
    main()
