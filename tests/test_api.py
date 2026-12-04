import io
import json
from pathlib import Path

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image

import vision_inspector.api as api


def _jpeg_bytes() -> bytes:
    image = Image.fromarray(np.full((80, 32), 160, dtype=np.uint8), mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


class FakeModel:
    classes_ = np.asarray([0, 1])

    def predict_proba(self, features):
        return np.asarray([[0.2, 0.8]])


class FakeScaler:
    def transform(self, features):
        return features


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        api,
        "load_model_bundle",
        lambda: {
            "model": FakeModel(),
            "scaler": FakeScaler(),
            "threshold": 0.65,
            "preprocessing": {},
        },
    )
    return TestClient(api.app)


def test_uploaded_photo_returns_decision_score_not_probability(client) -> None:
    response = client.post(
        "/api/predict",
        files={"file": ("sample.jpg", _jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "outcome": "defect",
        "decision_score": 0.8,
        "threshold": 0.65,
    }
    assert "probability" not in body


def test_upload_rejects_undecodable_image(client) -> None:
    response = client.post(
        "/api/predict",
        files={"file": ("bad.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 400
    assert "cannot be decoded" in response.json()["detail"]


def test_test_sample_list_does_not_reveal_truth_before_inference(
    tmp_path: Path,
    monkeypatch,
) -> None:
    artifact_dir = tmp_path / "artifacts"
    image = artifact_dir / "test_samples" / "sample.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(_jpeg_bytes())
    (artifact_dir / "test_samples.json").write_text(
        json.dumps(
            [
                {
                    "sample_id": "sample-01",
                    "image_path": "test_samples/sample.jpg",
                    "display_name": "sample.jpg",
                    "label": 1,
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "ARTIFACT_DIR", artifact_dir)
    monkeypatch.setattr(
        api,
        "load_model_bundle",
        lambda: {
            "model": FakeModel(),
            "scaler": FakeScaler(),
            "threshold": 0.65,
            "preprocessing": {},
        },
    )
    client = TestClient(api.app)

    sample_list = client.get("/api/samples")
    prediction = client.post(
        "/api/predict/sample",
        json={"sample_id": "sample-01"},
    )

    assert sample_list.status_code == 200
    assert "label" not in sample_list.json()[0]
    assert prediction.status_code == 200
    assert prediction.json()["ground_truth"] == "defect"


def test_gemini_key_requires_both_consent_checks_and_is_not_echoed(client) -> None:
    secret = "test-key-not-for-logging"
    response = client.post(
        "/api/report/draft",
        headers={"X-Gemini-Api-Key": secret},
        json={
            "outcome": "defect",
            "decision_score": 0.8,
            "threshold": 0.65,
            "company_approved": False,
            "data_policy_acknowledged": False,
        },
    )

    assert response.status_code == 400
    assert secret not in response.text


def test_local_practice_draft_is_not_labeled_as_gemini(client) -> None:
    response = client.post(
        "/api/report/draft",
        json={
            "outcome": "normal",
            "decision_score": 0.1,
            "threshold": 0.5,
            "product_name": "Test part",
            "memo": "Local note",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "local_practice"
    assert "AI가 생성한 내용이 아닙니다" in body["text"]
    assert "Test part" in body["text"]


def test_gemini_draft_success_is_distinct_from_local_practice(
    client,
    monkeypatch,
) -> None:
    secret = "header-only-test-key"
    captured = {}

    def fake_gemini_draft(api_key, payload):
        captured["key"] = api_key
        captured["product_name"] = payload.product_name
        captured["memo"] = payload.memo
        return "Actual generated draft"

    monkeypatch.setattr(api, "_gemini_draft", fake_gemini_draft)
    response = client.post(
        "/api/report/draft",
        headers={"X-Gemini-Api-Key": secret},
        json={
            "outcome": "defect",
            "decision_score": 0.8,
            "threshold": 0.65,
            "product_name": "Part A",
            "memo": "Review note",
            "company_approved": True,
            "data_policy_acknowledged": True,
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "source": "gemini_generated",
        "text": "Actual generated draft",
    }
    assert captured == {
        "key": secret,
        "product_name": "Part A",
        "memo": "Review note",
    }


def test_gemini_failure_does_not_fall_back_to_local_success(client, monkeypatch) -> None:
    def fail_gemini(api_key, payload):
        raise api.HTTPException(status_code=502, detail="Gemini unavailable")

    monkeypatch.setattr(api, "_gemini_draft", fail_gemini)
    response = client.post(
        "/api/report/draft",
        headers={"X-Gemini-Api-Key": "header-only-test-key"},
        json={
            "outcome": "normal",
            "decision_score": 0.1,
            "threshold": 0.5,
            "company_approved": True,
            "data_policy_acknowledged": True,
        },
    )

    assert response.status_code == 502
    assert response.json()["detail"] == "Gemini unavailable"


def test_gemini_request_contains_only_text_fields_and_key_header(
    monkeypatch,
) -> None:
    captured = {}
    secret = "sensitive-test-key"

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, traceback):
            return False

        def read(self, size):
            return json.dumps(
                {"candidates": [{"content": {"parts": [{"text": "Draft text"}]}}]}
            ).encode()

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(api.urllib.request, "urlopen", fake_urlopen)
    payload = api.DraftRequest(
        outcome="defect",
        decision_score=0.8,
        threshold=0.65,
        product_name="Part A",
        memo="Surface note",
    )

    text = api._gemini_draft(secret, payload)

    request = captured["request"]
    body = json.loads(request.data)
    prompt = body["contents"][0]["parts"][0]["text"]
    assert text == "Draft text"
    assert request.get_header("X-goog-api-key") == secret
    assert captured["timeout"] == 30
    assert "Part A" in prompt and "Surface note" in prompt
    assert "image" not in prompt.lower()
    assert "mask" not in prompt.lower()
    assert "local" not in prompt.lower()


def test_gemini_provider_error_does_not_include_key(
    monkeypatch,
) -> None:
    secret = "sensitive-test-key"

    def fail_request(request, timeout):
        raise api.urllib.error.HTTPError(
            request.full_url,
            429,
            "quota",
            {},
            io.BytesIO(b"provider error"),
        )

    monkeypatch.setattr(api.urllib.request, "urlopen", fail_request)
    payload = api.DraftRequest(
        outcome="normal",
        decision_score=0.1,
        threshold=0.5,
    )

    with pytest.raises(api.HTTPException) as error:
        api._gemini_draft(secret, payload)

    assert error.value.status_code == 502
    assert secret not in str(error.value.detail)
    assert "429" in error.value.detail


def test_word_report_contains_reviewed_text_and_no_api_key_field(client) -> None:
    response = client.post(
        "/api/reports/docx",
        json={
            "outcome": "defect",
            "draft_source": "local_practice",
            "decision_score": 0.8,
            "threshold": 0.65,
            "product_name": "Test part",
            "memo": "Checked manually",
            "reviewed_text": "Reviewed and approved report text.",
        },
    )

    assert response.status_code == 200
    document = Document(io.BytesIO(response.content))
    paragraphs = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "임의 제품의 품질을 보증하지 않습니다" in paragraphs
    assert "Reviewed and approved report text." in paragraphs
    assert "Test part" in paragraphs

    rejected = client.post(
        "/api/reports/docx",
        json={
            "outcome": "defect",
            "decision_score": 0.8,
            "threshold": 0.65,
            "reviewed_text": "Reviewed",
            "api_key": "must-not-be-exported",
        },
    )
    assert rejected.status_code == 400
    assert "must-not-be-exported" not in rejected.text
