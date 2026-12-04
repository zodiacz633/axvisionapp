# Surface Lab — KolektorSDD 교육용 검사 앱

금속 표면 데이터용 학습·추론 예제입니다. 임의 제품의 품질을 보증하거나 생산/안전/출하 판정에 사용할 수 없습니다. 모델 점수는 보정된 실제 불량 확률이 아닙니다.

## 환경 설치 (Windows 11 / PowerShell)

프로젝트 루트에서:

```powershell
py -3.13 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

테스트를 실행할 개발 환경에는 추가로 설치합니다.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

학습 당시 설치된 버전을 정확히 재현하려면 위의 두 설치 대신 전체 잠금 파일을 사용합니다.

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

PowerShell 실행 정책으로 activate가 차단되지 않도록, 아래 명령은 가상환경 Python 실행 파일을 직접 사용합니다.

## 데이터 준비 및 모델 학습

각 명령은 프로젝트 루트에서 순서대로 별도 실행합니다. 학습 원본은 `data/KolektorSDD/`에 로컬로 유지합니다.

### 1. 데이터 검사 및 `labels.csv` 생성

```powershell
& .\.venv\Scripts\python.exe -m vision_inspector.dataset
```

프로그램은 JPG/BMP 쌍, 디코딩, 크기 일치와 마스크 라벨 규칙을 검사합니다. `labels.csv`에는 `image_path`, `mask_path`, `label`, `group` 열을 기록하며 경로는 저장소 루트 상대 경로입니다. 데이터가 누락되거나 손상되면 오류로 종료합니다.

### 2. 부품 그룹 분할 확인

```powershell
& .\.venv\Scripts\python.exe -m vision_inspector.splitting
```

기본 seed 42로 `kosXX` 그룹을 train/validation/test에 35/7/8개씩 분리하고 `artifacts/splits.json`에 목록을 저장합니다. 현재 제공 데이터에서는 집합별 이미지 수가 279/56/64이며, 세 쌍의 그룹 교집합이 0인지 출력합니다. 각 집합은 정상과 불량을 모두 포함해야 합니다.

### 3. CPU 모델 학습 및 validation 임계값 선택

```powershell
& .\.venv\Scripts\python.exe -m vision_inspector.training
```

고정된 전처리로 grayscale HOG와 밝기 통계를 추출합니다. `StandardScaler.fit`은 train 특징에만 적용하고 validation은 `transform`만 합니다. `LogisticRegression(class_weight="balanced")`를 CPU로 학습합니다. 임계값은 validation F1 기준으로 고릅니다. 이 단계에서는 test 이미지 특징을 계산하거나 test 지표를 선택에 쓰지 않습니다.

### 4. 한 번의 최종 held-out test 평가

```powershell
& .\.venv\Scripts\python.exe -m vision_inspector.evaluation
```

`artifacts/final_evaluation.json`에 정확도, 불량 정밀도/재현율, `[정상, 불량]` 혼동행렬, 클래스별 표본 수, 실제 오분류 이미지 경로·정답·예측·모델 점수를 기록합니다. 평가 파일이 이미 있으면 재평가하지 않도록 명령이 중단됩니다. 결과를 본 뒤 threshold, 전처리, 모델 또는 분할을 바꾸지 마세요.

현재 학습 산출물(seed 42, validation에서 정한 threshold `0.510678`)의 최종 시험 결과:

| 시험 표본 | 정확도 | 불량 정밀도 | 불량 재현율 | 오분류 |
|---:|---:|---:|---:|---:|
| 64 | 0.7500 | 0.2500 | 0.5000 | 16 |

혼동행렬은 `[정상, 불량]` 순서로 `[[44, 12], [4, 4]]`입니다. 정상 오판 12건, 불량 누락 4건입니다. 오분류 이미지별 상대 경로, 정답/예측, 모델 점수는 `artifacts/final_evaluation.json`에 보관했습니다. 불량 표본은 8개뿐이므로 지표는 불안정할 수 있으며, 이 모델을 실제 품질 판정에 사용하면 안 됩니다.

### 저장 결과

- `artifacts/model.joblib`: 학습된 scaler, logistic regression, validation threshold, 전처리 설정
- `artifacts/preprocessing.json`, `artifacts/preprocessing.py`, `artifacts/config.py`: 전처리 규격과 학습 당시 소스 코드 사본
- `artifacts/splits.json`, `artifacts/threshold.json`, `artifacts/training.json`
- `artifacts/final_evaluation.json`: 시험 결과와 오분류 사례
- `artifacts/test_samples/` 및 `artifacts/test_samples.json`: 미리 고정한 시험 샘플 8장(라벨별 4장)만 복사한 웹앱 샘플

시험 샘플은 실제 시험 집합에서 라벨별 경로순으로 선정하고 정답을 추론 전에 화면에 공개하지 않습니다. 맞힌 사례만 선별하지 않습니다. 앱의 샘플 예측 응답에서 추론한 뒤 시험 정답을 확인할 수 있습니다.

## 웹앱 실행 (PowerShell)

학습이 끝난 뒤 별도의 PowerShell 터미널에서 프로젝트 루트에 위치해 실행합니다.

```powershell
& .\.venv\Scripts\python.exe -m uvicorn vision_inspector.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

브라우저에서 `http://127.0.0.1:8000`을 엽니다. 업로드 이미지 최대 크기는 10 MB이며 JPEG/PNG/WebP를 지원합니다. 화면은 원본 표시, 모델 추론, 점수·임계값 표시, 고정 시험 샘플, PC 웹캠 촬영, 보고 초안 및 Word 다운로드를 제공합니다.

앱의 `불량 판정 점수`는 Logistic Regression 출력 점수입니다. 보정된 실제 불량 확률이나 제품 품질의 확률로 해석하면 안 됩니다.

## 보고서 및 Gemini

- 키를 입력하지 않으면 “로컬 연습 초안 · AI 아님”을 생성합니다.
- Gemini 키를 입력하면, 키를 요청 처리 동안 `X-Gemini-Api-Key` 헤더로만 전달하고 입력란은 요청 직전에 비웁니다. 키를 파일/브라우저 저장소/URL/로그/오류/보고서에 기록하지 않습니다.
- 외부 Gemini 요청 전 회사 정책·승인과 Google 무료 티어 데이터 정책을 모두 확인해야 합니다. 무료 티어 입력은 Google 제품 개선에 사용될 수 있습니다.
- Gemini로 보내는 사용자 데이터는 검사 결과·모델 점수·제품명·메모뿐이며 이미지, 썸네일, 마스크, 파일명, 로컬 경로는 보내지 않습니다. 외부 전송 승인이 없거나 불분명하면 Gemini 키를 사용하지 마세요.
- 현재 기본 후보는 `gemini-3.5-flash-lite`, 요청 형식은 공식 `POST /v1beta/models/{model}:generateContent`입니다. 공식 문서는 구현일 기준 Stable 모델과 Standard Free Tier의 입력/출력 무료 이용을 표시하지만, 접근·쿼터는 제한/변경될 수 있고 무료 입력은 Google 제품 개선에 사용될 수 있습니다. 유료 티어의 입력은 제품 개선에 사용되지 않는다고 가격 페이지가 안내합니다.
- 공식 참고: [모델 상세](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [가격 및 무료 티어](https://ai.google.dev/gemini-api/docs/pricing), [GenerateContent API](https://ai.google.dev/api/generate-content), [API 키 보안](https://ai.google.dev/gemini-api/docs/api-key).
- 실제 API 키를 이용한 외부 Gemini 호출은 아직 실행/검증하지 않았습니다. 연결 실패는 오류로 표시하며 로컬 초안으로 성공 처리하지 않습니다.
- Word 다운로드는 사람이 초안을 수정한 뒤 검토 확인란을 선택해야 합니다. 문서에는 결과, 제품명·메모와 검토 완료 텍스트를 넣으며 API 키는 받지 않습니다.

## 카메라와 외부 배포 상태

`getUserMedia` 카메라는 HTTPS 또는 localhost에서 브라우저 권한이 있어야 합니다. 촬영, 닫기, 페이지 이탈 및 오류 경로에서 video track을 중지하도록 구현했습니다. 실제 PC 웹캠 및 스마트폰 카메라 하드웨어 테스트는 아직 하지 않았습니다. 스마트폰은 보안 컨텍스트(HTTPS)가 필요하며 현재 배포하지 않았습니다.

현재 승인은 로컬 구현/검증에 한정되어 GitHub 및 Vercel에 배포하지 않았습니다. 전체 학습 데이터는 `.gitignore`에 포함해 저장소에서 제외하고 모델/샘플 artifact도 기본적으로 무시합니다. 외부 배포 전 회사의 공개 권한, 모델/샘플 반출 허가, Vercel 런타임/패키지 한도를 별도로 확인해야 합니다.

## 테스트

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
```

테스트는 데이터 쌍/라벨, 결정적 그룹 분할, scaler 학습 경계, 전처리 일치, 업로드/API 오류, Gemini 요청 데이터·키 비노출, Word 콘텐츠를 검사합니다. Gemini 실 API 호출과 실제 카메라 장치 테스트를 대체하지 않습니다.
