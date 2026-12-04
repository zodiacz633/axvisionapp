import json
import urllib.error
import urllib.request
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, TypeVar

import joblib
from docx import Document
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from vision_inspector.config import ARTIFACT_DIR, MAX_UPLOAD_BYTES
from vision_inspector.preprocessing import extract_features
from vision_inspector.training import MODEL_PATH, TEST_SAMPLES_PATH

WEB_DIR = Path(__file__).with_name("web")
GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)
ModelT = TypeVar("ModelT", bound=BaseModel)


class SamplePredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1, max_length=32, pattern=r"^sample-\d{2}$")


class DraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["normal", "defect"]
    decision_score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    product_name: str = Field(default="", max_length=120)
    memo: str = Field(default="", max_length=1500)
    company_approved: bool = False
    data_policy_acknowledged: bool = False


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["normal", "defect"]
    draft_source: Literal["local_practice", "gemini_generated"]
    decision_score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    product_name: str = Field(default="", max_length=120)
    memo: str = Field(default="", max_length=1500)
    reviewed_text: str = Field(min_length=1, max_length=10000)


@lru_cache(maxsize=1)
def load_model_bundle() -> dict[str, Any]:
    if not (ARTIFACT_DIR / MODEL_PATH.name).is_file():
        raise FileNotFoundError(
            "Trained model is missing. Run `python -m vision_inspector.training` first."
        )
    bundle = joblib.load(ARTIFACT_DIR / MODEL_PATH.name)
    required = {"model", "scaler", "threshold", "preprocessing"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Saved model artifact is incomplete")
    return bundle


def _prediction(source: bytes | Path) -> dict[str, Any]:
    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    try:
        features = extract_features(source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    scaled = bundle["scaler"].transform([features])
    model = bundle["model"]
    defect_index = int(next(index for index, value in enumerate(model.classes_) if value == 1))
    score = float(model.predict_proba(scaled)[0, defect_index])
    threshold = float(bundle["threshold"])
    return {
        "outcome": "defect" if score >= threshold else "normal",
        "decision_score": score,
        "threshold": threshold,
    }


def _load_test_samples() -> list[dict[str, Any]]:
    path = ARTIFACT_DIR / TEST_SAMPLES_PATH.name
    if not path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Fixed test samples are missing. Train the model first.",
        )
    try:
        samples = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Test sample manifest is invalid") from exc
    if not isinstance(samples, list):
        raise HTTPException(status_code=500, detail="Test sample manifest is invalid")
    return samples


def _find_sample(sample_id: str) -> dict[str, Any]:
    sample = next(
        (item for item in _load_test_samples() if item.get("sample_id") == sample_id),
        None,
    )
    if sample is None:
        raise HTTPException(status_code=404, detail="Unknown test sample")
    image_path = (ARTIFACT_DIR / sample["image_path"]).resolve()
    try:
        image_path.relative_to(ARTIFACT_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="Invalid test sample path") from exc
    if not image_path.is_file():
        raise HTTPException(status_code=500, detail="Test sample image is unavailable")
    return {**sample, "resolved_image_path": image_path}


async def _validated_request_body(
    request: Request,
    model_type: type[ModelT],
) -> ModelT:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.") from None
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="Request body must be a JSON object.")
    if "api_key" in body:
        raise HTTPException(
            status_code=400,
            detail="API keys are accepted only in the transient request header, never in the body.",
        )
    try:
        return model_type.model_validate(body)
    except ValidationError:
        raise HTTPException(
            status_code=422,
            detail="Invalid request fields. Sensitive input values are not included in this error.",
        ) from None


def _local_practice_draft(payload: DraftRequest) -> str:
    outcome = "불량" if payload.outcome == "defect" else "정상"
    product = payload.product_name.strip() or "미기재"
    memo = payload.memo.strip() or "추가 메모 없음"
    return (
        "연습용 보고 초안 (AI가 생성한 내용이 아닙니다)\n\n"
        f"제품명: {product}\n"
        f"검사 결과: {outcome}\n"
        f"모델 점수: {payload.decision_score:.4f} (판정 임계값: {payload.threshold:.4f})\n"
        f"사용자 메모: {memo}\n\n"
        "이 모델은 금속 표면 데이터용 교육 모델이며 임의 제품의 품질을 보증하지 않습니다. "
        "사용 전 결과와 내용을 직접 확인하고 수정해 주세요."
    )


def _gemini_draft(api_key: str, payload: DraftRequest) -> str:
    prompt = (
        "한국어 검사 보고서 초안을 작성하라. 결과는 참고용이며 품질 보증으로 표현하지 말고, "
        "사용자 제공 정보 외 사실을 만들어내지 말라.\n"
        f"검사 결과: {'불량' if payload.outcome == 'defect' else '정상'}\n"
        f"모델 점수: {payload.decision_score:.6f}\n"
        f"제품명: {payload.product_name.strip() or '미기재'}\n"
        f"사용자 메모: {payload.memo.strip() or '없음'}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        GEMINI_ENDPOINT,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response_body = response.read(64 * 1024 + 1)
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini 요청에 실패했습니다 (HTTP {exc.code}). 키와 요청 내용은 기록하지 않았습니다.",
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise HTTPException(
            status_code=502,
            detail="Gemini 연결에 실패했습니다. 네트워크와 API 상태를 확인해 주세요.",
        ) from None

    if len(response_body) > 64 * 1024:
        raise HTTPException(status_code=502, detail="Gemini 응답이 허용 크기를 초과했습니다.")
    try:
        decoded = json.loads(response_body)
        parts = decoded["candidates"][0]["content"]["parts"]
        text = "\n".join(part["text"] for part in parts if isinstance(part.get("text"), str))
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        raise HTTPException(
            status_code=502,
            detail="Gemini가 유효한 텍스트 초안을 반환하지 않았습니다.",
        ) from None
    if not text.strip():
        raise HTTPException(
            status_code=502,
            detail="Gemini가 빈 초안을 반환했습니다. 성공 결과로 처리하지 않았습니다.",
        )
    return text.strip()


def _create_report(payload: ReportRequest) -> bytes:
    document = Document()
    document.add_heading("금속 표면 검사 보고서", level=1)
    document.add_paragraph(
        "교육용 모델 결과이며 임의 제품의 품질을 보증하지 않습니다."
    )
    document.add_paragraph(f"제품명: {payload.product_name.strip() or '미기재'}")
    document.add_paragraph(
        f"검사 판정: {'불량' if payload.outcome == 'defect' else '정상'}"
    )
    document.add_paragraph(
        "초안 작성 방식: "
        + ("Gemini 실제 생성" if payload.draft_source == "gemini_generated" else "로컬 연습 초안")
    )
    document.add_paragraph(
        f"모델 점수: {payload.decision_score:.4f} (판정 임계값: {payload.threshold:.4f})"
    )
    document.add_heading("사용자 메모", level=2)
    document.add_paragraph(payload.memo.strip() or "없음")
    document.add_heading("검토 후 확정한 내용", level=2)
    document.add_paragraph(payload.reviewed_text.strip())
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


app = FastAPI(title="KolektorSDD Surface Inspection Education App")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/")
def home() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, bool]:
    return {
        "model_available": (ARTIFACT_DIR / MODEL_PATH.name).is_file(),
    }


@app.post("/api/predict")
async def predict_upload(file: UploadFile = File(...)) -> dict[str, Any]:
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not content:
        raise HTTPException(status_code=400, detail="이미지 파일이 비어 있습니다.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="업로드 크기는 10 MB 이하만 허용됩니다.")
    return _prediction(content)


@app.get("/api/samples")
def list_test_samples() -> list[dict[str, str]]:
    samples = _load_test_samples()
    return [
        {
            "sample_id": sample["sample_id"],
            "display_name": sample["display_name"],
        }
        for sample in samples
    ]


@app.get("/api/samples/{sample_id}/image")
def get_test_sample_image(sample_id: str) -> FileResponse:
    sample = _find_sample(sample_id)
    return FileResponse(sample["resolved_image_path"], media_type="image/jpeg")


@app.post("/api/predict/sample")
def predict_test_sample(payload: SamplePredictionRequest) -> dict[str, Any]:
    sample = _find_sample(payload.sample_id)
    result = _prediction(sample["resolved_image_path"])
    result["ground_truth"] = "defect" if sample["label"] == 1 else "normal"
    return result


@app.post("/api/report/draft")
async def create_draft(request: Request) -> dict[str, str]:
    payload = await _validated_request_body(request, DraftRequest)
    api_key = request.headers.get("x-gemini-api-key", "").strip()
    if len(api_key) > 512:
        raise HTTPException(status_code=400, detail="Gemini API key exceeds the supported length.")
    if not api_key:
        return {
            "source": "local_practice",
            "text": _local_practice_draft(payload),
        }
    if not (payload.company_approved and payload.data_policy_acknowledged):
        api_key = ""
        raise HTTPException(
            status_code=400,
            detail="Gemini requires company approval and data-policy acknowledgement.",
        )
    try:
        text = _gemini_draft(api_key, payload)
    finally:
        api_key = ""
    return {"source": "gemini_generated", "text": text}


@app.post("/api/reports/docx")
async def download_report(request: Request) -> StreamingResponse:
    payload = await _validated_request_body(request, ReportRequest)
    content = _create_report(payload)
    return StreamingResponse(
        BytesIO(content),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": 'attachment; filename="inspection-report.docx"'},
    )
