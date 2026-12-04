"use strict";

const imageFile = document.querySelector("#imageFile");
const testSample = document.querySelector("#testSample");
const imagePreview = document.querySelector("#imagePreview");
const previewPlaceholder = document.querySelector("#previewPlaceholder");
const fileName = document.querySelector("#fileName");
const cameraVideo = document.querySelector("#cameraVideo");
const captureCanvas = document.querySelector("#captureCanvas");
const openCameraButton = document.querySelector("#openCamera");
const capturePhotoButton = document.querySelector("#capturePhoto");
const closeCameraButton = document.querySelector("#closeCamera");
const inspectButton = document.querySelector("#inspectButton");
const inspectionMessage = document.querySelector("#inspectionMessage");
const resultPanel = document.querySelector("#resultPanel");
const outcome = document.querySelector("#outcome");
const decisionScore = document.querySelector("#decisionScore");
const decisionThreshold = document.querySelector("#decisionThreshold");
const groundTruth = document.querySelector("#groundTruth");
const modelStatus = document.querySelector("#modelStatus");
const draftButton = document.querySelector("#draftButton");
const draftMessage = document.querySelector("#draftMessage");
const draftSource = document.querySelector("#draftSource");
const reviewedText = document.querySelector("#reviewedText");
const reviewAcknowledged = document.querySelector("#reviewAcknowledged");
const downloadReportButton = document.querySelector("#downloadReport");
const apiKeyInput = document.querySelector("#apiKey");
const clearKeyButton = document.querySelector("#clearKey");

const state = {
  stream: null,
  upload: null,
  sampleId: null,
  result: null,
  draftSource: null,
  previewUrl: null,
};

function setMessage(element, message, isError = false) {
  element.textContent = message;
  element.classList.toggle("error", isError);
}

function stopCamera() {
  if (state.stream) {
    for (const track of state.stream.getTracks()) {
      track.stop();
    }
    state.stream = null;
  }
  cameraVideo.srcObject = null;
  cameraVideo.hidden = true;
  openCameraButton.disabled = false;
  capturePhotoButton.disabled = true;
  closeCameraButton.disabled = true;
}

function clearPreviewUrl() {
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }
}

function showPreview(blob, name) {
  clearPreviewUrl();
  state.previewUrl = URL.createObjectURL(blob);
  imagePreview.src = state.previewUrl;
  imagePreview.hidden = false;
  cameraVideo.hidden = true;
  previewPlaceholder.hidden = true;
  fileName.textContent = name;
}

function resetResult() {
  state.result = null;
  state.draftSource = null;
  resultPanel.hidden = true;
  groundTruth.hidden = true;
  draftButton.disabled = true;
  downloadReportButton.disabled = true;
  draftSource.textContent = "초안 없음";
  reviewedText.value = "";
  reviewAcknowledged.checked = false;
  setMessage(draftMessage, "");
}

function reportInspection() {
  return {
    outcome: state.result.outcome,
    decision_score: state.result.decision_score,
    threshold: state.result.threshold,
  };
}

async function readError(response) {
  try {
    const body = await response.json();
    return typeof body.detail === "string" ? body.detail : "요청을 처리하지 못했습니다.";
  } catch {
    return "요청을 처리하지 못했습니다.";
  }
}

async function loadSamples() {
  try {
    const response = await fetch("/api/samples");
    if (!response.ok) {
      throw new Error(await readError(response));
    }
    const samples = await response.json();
    for (const sample of samples) {
      const option = document.createElement("option");
      option.value = sample.sample_id;
      option.textContent = `${sample.sample_id} · ${sample.display_name}`;
      testSample.append(option);
    }
  } catch (error) {
    setMessage(inspectionMessage, error.message, true);
  }
}

async function checkModel() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    modelStatus.textContent = health.model_available ? "모델 준비됨" : "학습 모델 없음";
    modelStatus.classList.toggle("ready", health.model_available);
  } catch {
    modelStatus.textContent = "서버 확인 실패";
  }
}

imageFile.addEventListener("change", () => {
  stopCamera();
  testSample.value = "";
  state.sampleId = null;
  state.upload = imageFile.files?.[0] ?? null;
  resetResult();
  if (state.upload) {
    showPreview(state.upload, state.upload.name);
  } else {
    imagePreview.hidden = true;
    previewPlaceholder.hidden = false;
    fileName.textContent = "선택된 사진 없음";
    clearPreviewUrl();
  }
});

testSample.addEventListener("change", async () => {
  stopCamera();
  state.upload = null;
  imageFile.value = "";
  state.sampleId = testSample.value || null;
  resetResult();
  if (!state.sampleId) {
    imagePreview.hidden = true;
    previewPlaceholder.hidden = false;
    fileName.textContent = "선택된 사진 없음";
    clearPreviewUrl();
    return;
  }
  try {
    const response = await fetch(`/api/samples/${encodeURIComponent(state.sampleId)}/image`);
    if (!response.ok) {
      throw new Error(await readError(response));
    }
    const blob = await response.blob();
    showPreview(blob, testSample.selectedOptions[0].textContent);
  } catch (error) {
    setMessage(inspectionMessage, error.message, true);
  }
});

openCameraButton.addEventListener("click", async () => {
  setMessage(inspectionMessage, "");
  state.upload = null;
  state.sampleId = null;
  testSample.value = "";
  imageFile.value = "";
  resetResult();
  if (!navigator.mediaDevices?.getUserMedia) {
    setMessage(
      inspectionMessage,
      "이 환경에서는 카메라를 사용할 수 없습니다. HTTPS 또는 localhost에서 여세요.",
      true,
    );
    return;
  }
  try {
    stopCamera();
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: "environment" } },
      audio: false,
    });
    cameraVideo.srcObject = state.stream;
    imagePreview.hidden = true;
    previewPlaceholder.hidden = true;
    cameraVideo.hidden = false;
    openCameraButton.disabled = true;
    capturePhotoButton.disabled = false;
    closeCameraButton.disabled = false;
    fileName.textContent = "카메라 화면";
  } catch {
    stopCamera();
    setMessage(
      inspectionMessage,
      "카메라를 열지 못했습니다. 권한과 HTTPS/localhost 요건을 확인하세요.",
      true,
    );
  }
});

capturePhotoButton.addEventListener("click", () => {
  if (!state.stream || cameraVideo.videoWidth === 0) {
    setMessage(inspectionMessage, "카메라가 준비될 때까지 기다려 주세요.", true);
    return;
  }
  captureCanvas.width = cameraVideo.videoWidth;
  captureCanvas.height = cameraVideo.videoHeight;
  captureCanvas.getContext("2d").drawImage(cameraVideo, 0, 0);
  captureCanvas.toBlob((blob) => {
    stopCamera();
    if (!blob) {
      setMessage(inspectionMessage, "사진을 만들지 못했습니다. 다시 촬영해 주세요.", true);
      return;
    }
    state.upload = new File([blob], "camera-capture.jpg", { type: "image/jpeg" });
    state.sampleId = null;
    testSample.value = "";
    imageFile.value = "";
    resetResult();
    showPreview(state.upload, "카메라 촬영 사진");
    setMessage(inspectionMessage, "촬영했습니다. 모델 검사를 실행하세요.");
  }, "image/jpeg", 0.92);
});

closeCameraButton.addEventListener("click", () => {
  stopCamera();
  setMessage(inspectionMessage, "카메라를 닫았습니다.");
});

inspectButton.addEventListener("click", async () => {
  if (!state.upload && !state.sampleId) {
    setMessage(inspectionMessage, "사진을 업로드하거나 시험 샘플을 선택하세요.", true);
    return;
  }
  inspectButton.disabled = true;
  resetResult();
  setMessage(inspectionMessage, "모델 추론 중...");
  try {
    let response;
    if (state.sampleId) {
      response = await fetch("/api/predict/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: state.sampleId }),
      });
    } else {
      const form = new FormData();
      form.append("file", state.upload);
      response = await fetch("/api/predict", { method: "POST", body: form });
    }
    if (!response.ok) {
      throw new Error(await readError(response));
    }
    const prediction = await response.json();
    state.result = prediction;
    const isDefect = prediction.outcome === "defect";
    outcome.textContent = isDefect ? "불량 판정" : "정상 판정";
    outcome.classList.toggle("defect", isDefect);
    decisionScore.textContent = Number(prediction.decision_score).toFixed(4);
    decisionThreshold.textContent = Number(prediction.threshold).toFixed(4);
    resultPanel.hidden = false;
    draftButton.disabled = false;
    if (prediction.ground_truth) {
      groundTruth.textContent = `시험 샘플 정답: ${prediction.ground_truth === "defect" ? "불량" : "정상"}`;
      groundTruth.hidden = false;
    }
    setMessage(inspectionMessage, "실제 학습 모델로 추론했습니다.");
  } catch (error) {
    setMessage(inspectionMessage, error.message, true);
  } finally {
    inspectButton.disabled = false;
  }
});

draftButton.addEventListener("click", async () => {
  if (!state.result) {
    setMessage(draftMessage, "먼저 모델 검사를 실행하세요.", true);
    return;
  }
  const apiKey = apiKeyInput.value;
  apiKeyInput.value = "";
  clearKeyButton.disabled = true;
  if (apiKey && (!document.querySelector("#companyApproved").checked
    || !document.querySelector("#dataPolicyAcknowledged").checked)) {
    clearKeyButton.disabled = false;
    setMessage(draftMessage, "Gemini 전송 전 회사 승인과 데이터 정책 확인이 필요합니다.", true);
    return;
  }

  draftButton.disabled = true;
  setMessage(draftMessage, apiKey ? "Gemini 요청 중..." : "연습 초안 작성 중...");
  try {
    const headers = { "Content-Type": "application/json" };
    if (apiKey) {
      headers["X-Gemini-Api-Key"] = apiKey;
    }
    const response = await fetch("/api/report/draft", {
      method: "POST",
      headers,
      body: JSON.stringify({
        ...reportInspection(),
        product_name: document.querySelector("#productName").value,
        memo: document.querySelector("#memo").value,
        company_approved: document.querySelector("#companyApproved").checked,
        data_policy_acknowledged: document.querySelector("#dataPolicyAcknowledged").checked,
      }),
    });
    if (!response.ok) {
      throw new Error(await readError(response));
    }
    const draft = await response.json();
    reviewedText.value = draft.text;
    reviewAcknowledged.checked = false;
    state.draftSource = draft.source;
    const isGemini = draft.source === "gemini_generated";
    draftSource.textContent = isGemini ? "Gemini 실제 생성" : "로컬 연습 초안 · AI 아님";
    setMessage(
      draftMessage,
      isGemini ? "Gemini가 반환한 초안입니다. 내용을 검토하세요." : "로컬 연습 초안입니다. AI 생성 결과가 아닙니다.",
    );
    downloadReportButton.disabled = true;
  } catch (error) {
    setMessage(draftMessage, error.message, true);
    draftSource.textContent = "초안 생성 실패";
    downloadReportButton.disabled = true;
  } finally {
    draftButton.disabled = false;
    clearKeyButton.disabled = false;
  }
});

clearKeyButton.addEventListener("click", () => {
  apiKeyInput.value = "";
  setMessage(draftMessage, "키 입력란을 비웠습니다.");
});

function updateDownloadAvailability() {
  downloadReportButton.disabled = !(
    state.result && reviewedText.value.trim() && reviewAcknowledged.checked
  );
}

reviewedText.addEventListener("input", () => {
  reviewAcknowledged.checked = false;
  updateDownloadAvailability();
});
reviewAcknowledged.addEventListener("change", updateDownloadAvailability);

downloadReportButton.addEventListener("click", async () => {
  if (!state.result || !reviewedText.value.trim() || !reviewAcknowledged.checked) {
    setMessage(draftMessage, "초안을 직접 검토한 뒤 확인 항목을 선택하세요.", true);
    return;
  }
  downloadReportButton.disabled = true;
  try {
    const response = await fetch("/api/reports/docx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...reportInspection(),
        draft_source: state.draftSource,
        product_name: document.querySelector("#productName").value,
        memo: document.querySelector("#memo").value,
        reviewed_text: reviewedText.value,
      }),
    });
    if (!response.ok) {
      throw new Error(await readError(response));
    }
    const reportBlob = await response.blob();
    const objectUrl = URL.createObjectURL(reportBlob);
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = "inspection-report.docx";
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    setMessage(draftMessage, "검토한 Word 보고서를 다운로드했습니다.");
  } catch (error) {
    setMessage(draftMessage, error.message, true);
  } finally {
    updateDownloadAvailability();
  }
});

document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    stopCamera();
  }
});
window.addEventListener("pagehide", stopCamera);
window.addEventListener("beforeunload", () => {
  stopCamera();
  clearPreviewUrl();
});

loadSamples();
checkModel();
