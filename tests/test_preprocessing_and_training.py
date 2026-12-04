import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler

from vision_inspector.evaluation import evaluate_test_once
from vision_inspector.preprocessing import decode_grayscale, extract_features
from vision_inspector.splitting import build_split_manifest
from vision_inspector.training import train_model


class RecordingScaler(StandardScaler):
    instances = []

    def __init__(self, copy=True, with_mean=True, with_std=True):
        super().__init__(copy=copy, with_mean=with_mean, with_std=with_std)
        self.fit_rows = []
        self.transform_rows = []
        type(self).instances.append(self)

    def fit_transform(self, values, y=None, **fit_params):
        return super().fit_transform(values, y=y, **fit_params)

    def fit(self, values, y=None, sample_weight=None):
        self.fit_rows.append(len(values))
        return super().fit(values, y=y, sample_weight=sample_weight)

    def transform(self, values, copy=None):
        self.transform_rows.append(len(values))
        return super().transform(values, copy=copy)


def _write_training_images(root: Path, groups: int = 30) -> list[dict[str, object]]:
    rows = []
    for group_index in range(1, groups + 1):
        group = f"kos{group_index:02d}"
        group_dir = root / group
        group_dir.mkdir(parents=True, exist_ok=True)
        for label, part in ((0, 0), (1, 1)):
            pixels = np.full((80, 32), 205 if label == 0 else 75, dtype=np.uint8)
            if label:
                pixels[20:40, 10:14] = 245
            image_path = group_dir / f"Part{part}.jpg"
            Image.fromarray(pixels, mode="L").save(image_path, format="JPEG")
            rows.append(
                {
                    "image_path": image_path.relative_to(root.parent).as_posix(),
                    "mask_path": f"{group}/Part{part}_label.bmp",
                    "label": label,
                    "group": group,
                }
            )
    return rows


def test_training_and_inference_feature_extraction_match(tmp_path: Path) -> None:
    image_path = tmp_path / "photo.jpg"
    Image.fromarray(np.arange(32 * 16, dtype=np.uint8).reshape((32, 16))).save(image_path)

    path_features = extract_features(image_path)
    byte_features = extract_features(image_path.read_bytes())
    grayscale = decode_grayscale(image_path)

    assert grayscale.shape == (160, 64)
    assert path_features.shape == byte_features.shape
    assert np.allclose(path_features, byte_features)
    assert np.isfinite(path_features).all()


def test_training_fits_scaler_only_on_training_features(tmp_path: Path, monkeypatch) -> None:
    import vision_inspector.training as training

    rows = _write_training_images(tmp_path / "data" / "KolektorSDD")
    split = build_split_manifest(rows, seed=42)
    RecordingScaler.instances.clear()
    monkeypatch.setattr(training, "StandardScaler", RecordingScaler)
    result = train_model(
        rows=rows,
        artifact_dir=tmp_path / "artifacts",
        project_root=tmp_path / "data",
        split_manifest=split,
    )

    scaler = RecordingScaler.instances[-1]
    train_count = len(split["splits"]["train"]["image_paths"])
    validation_count = len(split["splits"]["validation"]["image_paths"])
    assert scaler.fit_rows == [train_count]
    assert scaler.transform_rows == [train_count, validation_count]
    assert result["train_samples"] == 42
    assert (tmp_path / "artifacts" / "model.joblib").is_file()
    assert (tmp_path / "artifacts" / "preprocessing.py").is_file()
    assert (tmp_path / "artifacts" / "preprocessing.json").is_file()
    samples = json.loads(
        (tmp_path / "artifacts" / "test_samples.json").read_text(encoding="utf-8")
    )
    assert [sample["label"] for sample in samples] == [0, 1, 0, 1, 0, 1, 0, 1]
    assert all(sample["image_path"].startswith("test_samples/") for sample in samples)
    assert all("mask_path" not in sample for sample in samples)
    labels_path = tmp_path / "data" / "labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("image_path", "mask_path", "label", "group"),
        )
        writer.writeheader()
        writer.writerows(rows)

    evaluation = evaluate_test_once(
        artifact_dir=tmp_path / "artifacts",
        project_root=tmp_path / "data",
    )

    assert evaluation["evaluation"] == "final_held_out_test"
    assert evaluation["test_samples"] == 10
    assert evaluation["confusion_matrix_labels"] == ["normal", "defect"]
    assert evaluation["misclassified_count"] == len(evaluation["misclassified_examples"])
    assert (tmp_path / "artifacts" / "final_evaluation.json").is_file()
    try:
        evaluate_test_once(
            artifact_dir=tmp_path / "artifacts",
            project_root=tmp_path / "data",
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("A saved final test evaluation must not be rerun")


def test_training_refuses_to_overwrite_a_final_test_evaluation(tmp_path: Path) -> None:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "final_evaluation.json").write_text("{}", encoding="utf-8")

    try:
        train_model(rows=[], artifact_dir=artifacts, project_root=tmp_path)
    except FileExistsError as exc:
        assert "Refusing to overwrite" in str(exc)
    else:
        raise AssertionError("Training must not replace a locked final evaluation")
