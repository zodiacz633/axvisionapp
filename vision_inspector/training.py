import hashlib
import json
import os
import platform
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from vision_inspector.config import (
    ARTIFACT_DIR,
    LABELS_PATH,
    PREPROCESSING,
    PROJECT_ROOT,
    RANDOM_SEED,
    TEST_SAMPLES_PER_CLASS,
)
from vision_inspector.dataset import read_labels_csv, write_labels_csv
from vision_inspector.preprocessing import extract_features
from vision_inspector.splitting import (
    read_split_manifest,
    validate_split_manifest,
    write_split_manifest,
)

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
SPLITS_PATH = ARTIFACT_DIR / "splits.json"
PREPROCESSING_PATH = ARTIFACT_DIR / "preprocessing.json"
THRESHOLD_PATH = ARTIFACT_DIR / "threshold.json"
TRAINING_PATH = ARTIFACT_DIR / "training.json"
TEST_SAMPLES_PATH = ARTIFACT_DIR / "test_samples.json"
FINAL_EVALUATION_PATH = ARTIFACT_DIR / "final_evaluation.json"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f"{path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _features_for(paths: list[str], project_root: Path) -> np.ndarray:
    return np.vstack([extract_features(project_root / path) for path in paths])


def _threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (scores >= threshold).astype(int)
    return {
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
    }


def choose_validation_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, float]]:
    candidates = sorted({0.0, 1.0, *(float(score) for score in scores)})
    evaluated = [
        (threshold, _threshold_metrics(labels, scores, threshold))
        for threshold in candidates
    ]
    threshold, metrics = max(
        evaluated,
        key=lambda item: (item[1]["f1"], item[1]["precision"], item[0]),
    )
    return threshold, metrics


def _make_test_samples(
    rows: list[dict[str, Any]],
    test_paths: set[str],
    project_root: Path,
    artifact_dir: Path,
) -> list[dict[str, Any]]:
    selected: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in sorted(rows, key=lambda item: item["image_path"]):
        if row["image_path"] in test_paths and len(selected[row["label"]]) < 4:
            selected[row["label"]].append(row)
    if any(len(selected[label]) < TEST_SAMPLES_PER_CLASS for label in (0, 1)):
        raise ValueError(
            f"The held-out test split needs at least {TEST_SAMPLES_PER_CLASS} samples per class"
        )

    by_label = {label: iter(selected[label]) for label in (0, 1)}
    sample_dir = artifact_dir / "test_samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index in range(TEST_SAMPLES_PER_CLASS * 2):
        label = index % 2
        row = next(by_label[label])
        sample_id = f"sample-{index + 1:02d}"
        sample_path = sample_dir / f"{sample_id}.jpg"
        shutil.copyfile(project_root / row["image_path"], sample_path)
        manifest.append(
            {
                "sample_id": sample_id,
                "image_path": sample_path.relative_to(artifact_dir).as_posix(),
                "label": label,
                "display_name": Path(row["image_path"]).name,
            }
        )
    return manifest


def train_model(
    rows: list[dict[str, Any]] | None = None,
    artifact_dir: Path = ARTIFACT_DIR,
    project_root: Path = PROJECT_ROOT,
    seed: int = RANDOM_SEED,
    split_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    final_evaluation_path = artifact_dir / FINAL_EVALUATION_PATH.name
    if final_evaluation_path.exists():
        raise FileExistsError(
            "Final test evaluation already exists. Refusing to overwrite the locked model artifacts."
        )
    if rows is None:
        if not LABELS_PATH.exists():
            rows = write_labels_csv()
        else:
            rows = read_labels_csv(LABELS_PATH)

    if split_manifest is None:
        split_path = artifact_dir / SPLITS_PATH.name
        if not split_path.is_file():
            raise FileNotFoundError(
                "Split manifest is missing. Run `python -m vision_inspector.splitting` "
                "and inspect group overlap before training."
            )
        split_manifest = read_split_manifest(split_path)
    validate_split_manifest(split_manifest, rows)
    if split_manifest["seed"] != seed:
        raise ValueError("Training seed must match the saved split manifest seed")
    training = split_manifest["splits"]["train"]
    validation = split_manifest["splits"]["validation"]
    train_rows = {row["image_path"]: row for row in rows}

    train_features = _features_for(training["image_paths"], project_root)
    train_labels = np.asarray([train_rows[path]["label"] for path in training["image_paths"]])
    validation_features = _features_for(validation["image_paths"], project_root)
    validation_labels = np.asarray([train_rows[path]["label"] for path in validation["image_paths"]])

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    validation_scaled = scaler.transform(validation_features)
    model = LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=seed,
        solver="liblinear",
    )
    model.fit(train_scaled, train_labels)
    defect_index = int(np.flatnonzero(model.classes_ == 1)[0])
    validation_scores = model.predict_proba(validation_scaled)[:, defect_index]
    threshold, threshold_metrics = choose_validation_threshold(
        validation_labels,
        validation_scores,
    )

    artifact_dir.mkdir(parents=True, exist_ok=True)
    write_split_manifest(split_manifest, artifact_dir / SPLITS_PATH.name)
    _atomic_json(artifact_dir / PREPROCESSING_PATH.name, PREPROCESSING)
    _atomic_json(
        artifact_dir / THRESHOLD_PATH.name,
        {
            "selected_on": "validation",
            "selection_objective": "maximize F1; ties use higher precision, then higher threshold",
            "threshold": threshold,
            "validation_metrics": threshold_metrics,
        },
    )
    preprocessing_source = Path(__file__).with_name("preprocessing.py")
    config_source = Path(__file__).with_name("config.py")
    shutil.copy2(preprocessing_source, artifact_dir / "preprocessing.py")
    shutil.copy2(config_source, artifact_dir / "config.py")
    preprocessing_hash = hashlib.sha256(preprocessing_source.read_bytes()).hexdigest()
    config_hash = hashlib.sha256(config_source.read_bytes()).hexdigest()
    _atomic_json(
        artifact_dir / TRAINING_PATH.name,
        {
            "seed": seed,
            "model": "LogisticRegression",
            "class_weight": "balanced",
            "scaler_fit_split": "train",
            "train_samples": len(training["image_paths"]),
            "validation_samples": len(validation["image_paths"]),
            "train_class_support": training["class_support"],
            "validation_class_support": validation["class_support"],
            "preprocessing_sha256": preprocessing_hash,
            "config_sha256": config_hash,
            "python_version": platform.python_version(),
            "package_versions": {
                package: version(package)
                for package in ("numpy", "Pillow", "scikit-image", "scikit-learn")
            },
        },
    )
    with tempfile.NamedTemporaryFile(
        dir=artifact_dir,
        prefix="model.",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_model_path = Path(temporary_file.name)
    try:
        joblib.dump(
            {
                "scaler": scaler,
                "model": model,
                "threshold": threshold,
                "preprocessing": PREPROCESSING,
            },
            temporary_model_path,
        )
        os.replace(temporary_model_path, artifact_dir / MODEL_PATH.name)
    finally:
        if temporary_model_path.exists():
            temporary_model_path.unlink()

    test_path_set = set(split_manifest["splits"]["test"]["image_paths"])
    test_samples = _make_test_samples(
        rows,
        test_path_set,
        project_root=project_root,
        artifact_dir=artifact_dir,
    )
    _atomic_json(artifact_dir / TEST_SAMPLES_PATH.name, test_samples)
    return {
        "train_samples": len(training["image_paths"]),
        "validation_samples": len(validation["image_paths"]),
        "threshold": threshold,
        "validation_metrics": threshold_metrics,
        "artifact_dir": str(artifact_dir),
    }


def main() -> None:
    if not LABELS_PATH.is_file():
        raise FileNotFoundError("Run `python -m vision_inspector.dataset` before training.")
    rows = read_labels_csv(LABELS_PATH)
    split_manifest = read_split_manifest(ARTIFACT_DIR / SPLITS_PATH.name)
    group_sets = [
        set(split_manifest["splits"][name]["groups"])
        for name in ("train", "validation", "test")
    ]
    assert not (group_sets[0] & group_sets[1])
    assert not (group_sets[0] & group_sets[2])
    assert not (group_sets[1] & group_sets[2])
    print("Verified group intersections: train/validation=0, train/test=0, validation/test=0")
    result = train_model(rows=rows, split_manifest=split_manifest)
    print(
        f"Training complete: {result['train_samples']} train, "
        f"{result['validation_samples']} validation samples"
    )
    print(f"Validation threshold: {result['threshold']:.6f}")
    print(f"Validation metrics: {result['validation_metrics']}")
    print(f"Artifacts: {Path(result['artifact_dir']).resolve()}")


if __name__ == "__main__":
    main()
