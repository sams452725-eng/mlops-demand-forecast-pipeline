<div align="center">

# 🚲 Demand Forecast MLOps Pipeline

**따릉이 / Bike Sharing 수요예측 End-to-End MLOps 파이프라인**

데이터 검증 → 전처리(Feature Store) → 학습·튜닝 → 모델 레지스트리 → 서빙 → 모니터링 → 재학습까지
ML 모델의 전체 수명주기를 코드로 자동화한 프로젝트입니다.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost%20%7C%20LightGBM%20%7C%20CatBoost-2E8B57)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Prefect](https://img.shields.io/badge/Prefect-024DFD?logo=prefect&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326CE5?logo=kubernetes&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white)

</div>

---

## 1. 프로젝트 개요

Dacon **「따릉이 대여량 예측」** 과 Kaggle **「Bike Sharing Demand」** 를 공부하며 작성했던 단일 스크립트
(`train_test_split → Dense 모델 → submission.csv`)를 **운영 가능한 ML 시스템**으로 재설계했습니다.

| 기존 학습 코드의 한계 | 이 프로젝트에서의 해결 |
|---|---|
| 결측치 `dropna()` / `fillna(mean)` 을 학습·추론에서 따로 처리 | 전처리를 sklearn `Pipeline` 하나로 묶어 **학습/서빙 일관성(Training-Serving Skew 제거)** |
| 실험 결과를 `print()` 로만 확인 | **MLflow Tracking** 으로 파라미터·지표·아티팩트 기록, Optuna trial은 nested run |
| 어떤 모델이 최종인지 파일명으로 관리 | **MLflow Model Registry** + `champion / challenger` alias + **메트릭 게이트 자동 승격** |
| 데이터 버전 관리 없음 | **DVC** 로 원천/가공 데이터와 파이프라인 단계 버저닝 (`dvc repro`) |
| 로컬에서만 실행 | **FastAPI + Docker + K8s(HPA)** 서빙, **Prometheus/Grafana** 관측 |
| 데이터가 바뀌어도 모름 | **Evidently** 드리프트 리포트 → `retrain.flag` → **GitHub Actions 주기적 재학습** |

## 2. 아키텍처

```mermaid
flowchart LR
    subgraph Data
      RAW[(raw csv<br/>DVC tracked)] --> VAL[pandera<br/>Schema Validation]
      VAL --> FE[Preprocess Pipeline<br/>KNN/Iterative Imputer · IQR Clip · Time Features]
      FE --> FS[(Feature Store<br/>parquet + meta.json)]
    end

    subgraph Train["Training (Prefect Flow)"]
      FS --> OPT[Optuna + K-Fold CV<br/>XGB · LGBM · CatBoost · Keras DNN]
      OPT --> STK[Stacking Ensemble<br/>meta = RidgeCV]
      STK --> MLF[(MLflow Tracking<br/>Postgres + MinIO)]
    end

    subgraph Registry
      MLF --> REG{Metric Gate<br/>RMSE 2%↑ 개선?}
      REG -- yes --> CH[alias: champion]
      REG -- no --> CL[alias: challenger]
      REG --> CARD[Model Card]
    end

    subgraph Serving
      CH --> API[FastAPI<br/>/predict /health /metrics]
      API --> K8S[K8s Deployment + HPA]
    end

    subgraph Monitoring
      API --> PROM[Prometheus] --> GRAF[Grafana]
      API -. input logs .-> DRIFT[Evidently Drift Job]
      DRIFT -- drift ≥ 30% --> GHA[GitHub Actions<br/>retrain.yml]
      GHA --> Train
    end
```

## 3. 디렉터리 구조

```
mlops-demand-forecast-pipeline/
├── src/demand_forecast/
│   ├── config.py                # params.yaml → dataclass 설정
│   ├── data/schema.py           # pandera 스키마 (따릉이 / Bike)
│   ├── data/validate.py         # 검증 리포트(json) + 실패 시 중단
│   ├── features/preprocess.py   # TimeFeatureAdder, IQRClipper, Imputer 선택
│   ├── features/store.py        # parquet feature store + 해시 메타데이터
│   ├── training/models.py       # 모델 팩토리 + Keras DNN sklearn 래퍼
│   ├── training/tune.py         # Optuna(TPE + MedianPruner) × KFold
│   ├── training/train.py        # 학습/스태킹/MLflow log_model
│   ├── training/evaluate.py     # RMSE · RMSLE · MAE · R2
│   └── registry/                # 레지스트리 등록·승격 게이트·모델카드
├── pipelines/prefect_flow.py    # validate → preprocess → train → register → deploy
├── serving/                     # FastAPI 앱, pydantic 스키마, MLflow alias 로더
├── monitoring/                  # Evidently drift job, Prometheus, Grafana 대시보드
├── infra/                       # Dockerfile, docker-compose, k8s(Deployment/Service/HPA)
├── .github/workflows/           # ci.yml · cd.yml(GHCR) · retrain.yml(cron)
├── tests/                       # 스키마 · 전처리 · API 테스트
├── dvc.yaml / params.yaml       # 재현 가능한 파이프라인 정의
└── Makefile
```

## 4. 파이프라인 단계 상세

### ① 데이터 검증 — `data/validate.py`
- pandera `DataFrameSchema` 로 컬럼 타입·범위(예: `hour ∈ [0,23]`, `humidity ∈ [0,100]`)를 선언적으로 검증
- 컬럼별 결측 비율, 중복 행 수를 `reports/validation.json` 으로 남기고, 실패 시 이후 단계 실행을 차단

### ② 전처리 & Feature Store — `features/`
- **시간 파생변수**: `hour_sin/cos`(주기성 인코딩), 출퇴근 시간 플래그, (Bike) 요일·월
- **결측치 보간**: `KNNImputer` / `IterativeImputer` / `SimpleImputer(median)` 를 `params.yaml` 로 교체 실험
- **이상치**: 행을 지우지 않고 학습 데이터 IQR 경계로 클리핑하는 `IQRClipper` (경계값을 fit 시점에 저장)
- 결과를 parquet + `feature_meta.json`(원천 데이터 해시, 피처 목록)으로 저장 → DVC가 버전 추적

### ③ 학습 & 튜닝 — `training/`
- XGBoost · LightGBM · CatBoost 는 **Optuna(TPE Sampler, Median Pruner) × 5-Fold CV** 로 튜닝
- Keras DNN(Dense–BatchNorm–Dropout, EarlyStopping + ReduceLROnPlateau)을 sklearn 래퍼로 감싸 동일 인터페이스로 비교
- 상위 3개 모델로 `StackingRegressor(final_estimator=RidgeCV)` 구성, 단일 모델보다 좋을 때만 채택
- 타깃(count)의 right-skew 를 `TransformedTargetRegressor(log1p / expm1)` 로 처리
- 전처리기 + 모델을 하나의 Pipeline 으로 `mlflow.sklearn.log_model` (signature, input_example 포함)

### ④ 레지스트리 & 승격 게이트 — `registry/`
- 새 버전을 `challenger` 로 등록 → 기존 `champion` 대비 **RMSE 2% 이상 개선 시에만 자동 승격**
- 버전 태그 `gate_passed`, 데이터/성능/한계를 담은 **Model Card** 자동 생성

### ⑤ 서빙 — `serving/`
- `models:/bike-demand-forecaster@champion` 을 로딩하는 FastAPI 서버
- pydantic v2 입력 검증(범위 위반 시 422), `/reload` 로 무중단 모델 교체
- Prometheus 지표: 요청 수/상태코드, 지연시간 히스토그램, **예측값 분포(출력 드리프트 감시)**

### ⑥ 모니터링 & 재학습 — `monitoring/`, `.github/workflows/retrain.yml`
- Evidently `DataDriftPreset` 으로 학습 기준 데이터 vs 운영 입력 비교, HTML 리포트 생성
- 드리프트 컬럼 비율 ≥ 30% 이면 `retrain.flag` 생성 → 주간 cron 워크플로우가 Prefect flow 재실행

## 5. 실행 방법

```bash
# 0) 환경
cp .env.example .env
make install

# 1) 인프라 (MLflow + Postgres + MinIO + API + Prometheus + Grafana)
make up
#   MLflow  : http://localhost:5000
#   MinIO   : http://localhost:9001
#   API docs: http://localhost:8000/docs
#   Grafana : http://localhost:3000

# 2) 데이터 배치 (Dacon 따릉이 train.csv 를 data/raw/ 에 저장)
#    https://dacon.io/competitions/open/235576/data

# 3) 파이프라인 실행 (둘 중 하나)
make pipeline      # Prefect flow
make dvc-repro     # DVC stages

# 4) 추론
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"instances":[{"hour":8,"hour_bef_temperature":12.3,"hour_bef_humidity":55,"hour_bef_pm2.5":20}]}'

# 5) 테스트 / 린트
make test && make lint
```

Kubernetes 배포:
```bash
kubectl apply -f infra/k8s/
kubectl rollout restart deploy/demand-api   # champion 승격 후 모델 재로딩
```

## 6. 실험 결과

> 아래 표는 **직접 실행 후 기록**합니다. (`reports/metrics.json`, MLflow UI에서 확인)

| Dataset | Model | Imputer | CV RMSE | Valid RMSE | Valid RMSLE |
|---|---|---|---|---|---|
| 따릉이 | XGBoost (Optuna) | KNN | 직접 실행 후 기록 | | |
| 따릉이 | LightGBM (Optuna) | KNN | 직접 실행 후 기록 | | |
| 따릉이 | CatBoost (Optuna) | KNN | 직접 실행 후 기록 | | |
| 따릉이 | Keras DNN | KNN | 직접 실행 후 기록 | | |
| 따릉이 | Stacking (RidgeCV) | KNN | 직접 실행 후 기록 | | |
| Bike Sharing | Best | Iterative | 직접 실행 후 기록 | | |

## 7. 대회 / 데이터셋

| 대회 | 데이터 | 문제 | 평가지표 | 이 레포에서의 활용 |
|---|---|---|---|---|
| [Dacon 따릉이 대여량 예측](https://dacon.io/competitions/open/235576/overview/description) | 서울시 시간대별 기상(기온·강수·풍속·습도·시정·오존·미세먼지) | 1시간 단위 대여 수 회귀 | RMSE | 기본 데이터셋 (`dataset: ddarung`) |
| [Kaggle Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand) | 워싱턴 D.C. 시간대별 날씨·계절·휴일 | 시간대별 대여 수 회귀 | RMSLE | 확장 데이터셋 (`dataset: bike`) |

## 8. MLOps 성숙도 체크리스트

- [x] 데이터 스키마 검증 자동화 (pandera)
- [x] 데이터·파이프라인 버전 관리 (DVC)
- [x] 실험 추적 및 재현성 (MLflow, 고정 seed, params.yaml)
- [x] 하이퍼파라미터 자동 탐색 (Optuna + K-Fold)
- [x] 모델 레지스트리 + 메트릭 게이트 기반 승격
- [x] 학습/서빙 동일 전처리 (단일 sklearn Pipeline 직렬화)
- [x] 컨테이너화 · 오케스트레이션 (Docker Compose, K8s HPA)
- [x] CI(ruff, pytest) / CD(GHCR 이미지 빌드)
- [x] 서비스 관측성 (Prometheus, Grafana)
- [x] 데이터 드리프트 감지 → 자동 재학습 트리거
- [ ] Feature Store 고도화 (Feast)
- [ ] Shadow / Canary 배포 (Argo Rollouts)

---

📚 이 프로젝트의 기반이 된 학습 기록: [ai-engineering-study-log](https://github.com/sams452725-eng/ai-engineering-study-log)
