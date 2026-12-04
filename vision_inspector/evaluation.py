import json
import hashlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

from vision_inspector.config import ARTIFACT_DIR, PROJECT_ROOT
from vision_inspector.dataset import read_labels_csv
from vision_inspector.preprocessing import extract_features
from vision_inspector.splitting import read_split_manifest
from vision_inspector.training import MODEL_PATH, SPLITS_PATH


def evaluate_test_once(
    artifact_dir: Path = ARTIFACT_DIR,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    result_path = artifact_dir / "final_evaluation.json"
    if result_path.exists():
        raise FileExistsError(
            "Final test evaluation already exists; refusing to re-run it."
        )

    labels_path = project_root / "labels.csv"
    rows = read_labels_csv(labels_path)
    row_by_path = {row["image_path"]: row for row in rows}
    splits = read_split_manifest(artifact_dir / SPLITS_PATH.name)
    test_paths = splits["splits"]["test"]["image_paths"]
    test_rows = [row_by_path[path] for path in test_paths]
    features = np.vstack(
        [extract_features(project_root / path) for path in test_paths]
    )
    bundle = joblib.load(artifact_dir / MODEL_PATH.name)
    test_labels = np.asarray([row["label"] for row in test_rows])
    test_scaled = bundle["scaler"].transform(features)
    defect_index = int(np.flatnonzero(bundle["model"].classes_ == 1)[0])
    scores = bundle["model"].predict_proba(test_scaled)[:, defect_index]
    predictions = (scores >= bundle["threshold"]).astype(int)

    matrix = confusion_matrix(test_labels, predictions, labels=[0, 1])
    misclassified = [
        {
            "image_path": path,
            "true_label": "defect" if true_label == 1 else "normal",
            "predicted_label": "defect" if prediction == 1 else "normal",
            "decision_score": float(score),
        }
        for path, true_label, prediction, score in zip(
            test_paths,
            test_labels,
            predictions,
            scores,
            strict=True,
        )
        if true_label != prediction
    ]
    result = {
        "evaluation": "final_held_out_test",
        "threshold": float(bundle["threshold"]),
        "test_samples": len(test_paths),
        "class_support": {
            "normal": int(np.sum(test_labels == 0)),
            "defect": int(np.sum(test_labels == 1)),
        },
        "accuracy": float(accuracy_score(test_labels, predictions)),
        "defect_precision": float(precision_score(test_labels, predictions, zero_division=0)),
        "defect_recall": float(recall_score(test_labels, predictions, zero_division=0)),
        "confusion_matrix_labels": ["normal", "defect"],
        "confusion_matrix": matrix.tolist(),
        "misclassified_count": len(misclassified),
        "misclassified_examples": misclassified,
        "split_seed": splits["seed"],
        "model_sha256": hashlib.sha256(
            (artifact_dir / MODEL_PATH.name).read_bytes()
        ).hexdigest(),
    }
    temporary_path = result_path.with_name(f"{result_path.name}.tmp")
    try:
        temporary_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(result_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return result


def main() -> None:
    result = evaluate_test_once()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
