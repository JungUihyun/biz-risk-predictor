# Biz Risk Predictor

**서울시 상권 폐업 위험도 예측 및 SHAP 원인 진단 웹 서비스**

> "이 동네에서 이 업종, 다음 분기에 위험할까? 그리고 **왜?**"
> 서울시 상권분석서비스 공공데이터로 행정동 × 업종별 **다음 분기 폐업 위험도**를 예측하고, 그 이유를 **SHAP(설명 가능한 AI)** 으로 보여줍니다.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/XAI-SHAP-ff0055)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs)
![Tailwind](https://img.shields.io/badge/Tailwind_CSS-4-06B6D4?logo=tailwindcss&logoColor=white)

> 📌 **진행 상태 (2026-12 · 최종 발표 단계)**: 실데이터(약 116만 행) → 분석 데이터 44만 행 → 피처 37개 → 모델 4종 비교 → 웹 서비스 연동까지 완료했습니다.
> 서울 425개 행정동 × 100개 업종, 2021Q1~2026Q2. 레이블은 "다음 분기 폐업률 5% 초과". 미래 4개 분기 테스트에서 Random Forest **AUC 0.701**, LightGBM 0.704, XGBoost 0.703 (단순 규칙 0.528). 위험 점수 상위 10%의 실제 고위험 비율은 36.8%로 평균의 2.2배입니다.
> 최종 제출 노트북: [`ml/notebooks/final_project.ipynb`](ml/notebooks/final_project.ipynb) (원본 CSV → 전처리 → 학습 → 평가 → 해석, 출력 포함)

| 대시보드 | 진단 결과 | 맞춤형 리포트 |
| --- | --- | --- |
| ![home](docs/images/screen_home.jpg) | ![diagnosis](docs/images/screen_diagnosis.jpg) | ![report](docs/images/screen_report.jpg) |

---

## ✨ 주요 기능

- **위험도 예측**: 자치구 → 행정동, 업종을 선택하면 다음 분기 폐업 위험 확률과 등급(안정/보통/위험)을 보여줍니다.
- **원인 설명**: SHAP 폭포형 그래프로 위험을 **높인 요인(빨강)** 과 **낮춘 요인(파랑)** 을 수치와 함께 표시합니다. `예측값 = 기준값 + ΣSHAP`
- **맞춤형 진단**: 위험을 높인 상위 3개 요인을 진단 문장과 대응 가이드로 바꿔 줍니다.
- **고위험 동 랭킹**: 선택한 업종에서 위험도가 높은 행정동 Top 10을 보여줍니다.

## 🧠 핵심 설계 포인트

| | 내용 |
| --- | --- |
| **데이터 누수 차단** | 같은 분기 폐업률로 레이블과 피처를 함께 만들지 않고, **t분기 피처로 t+1분기 위험을 예측** |
| **시간 기준 분할** | 무작위 분할 대신 마지막 4개 분기를 테스트셋으로 사용해 실제 사용 상황과 일치 |
| **단일 레이블 기준** | 모든 업종에 "다음 분기 폐업률 5% 초과"(학습 구간 80분위수)를 적용해 점포 수 편향 완화 |
| **EDA 기반 보정** | 37개 업종은 추정매출이 아예 없음을 발견 → 중앙값으로 채우기 전에 `has_sales` 피처 추가 |
| **비교 실험으로 피처 결정** | 증감률 18개(+0.004), 업종 서울 전체 폐업률 2개(+0.009, LightGBM 기준)는 채택하고, 거시경제 지표와 행정동 전체 폐업률은 효과가 없어 제외 |
| **설명 가능성 검증** | TreeSHAP 가법성(`base + ΣSHAP == predict_proba`)을 코드에서 `assert`로 확인 |
| **목업 모드** | ML 서버가 없어도 Next.js가 목업 응답으로 동작해 프론트엔드를 따로 개발할 수 있음 |

## 🏗 아키텍처

```mermaid
flowchart LR
    A[서울 열린데이터광장<br/>Open API] -->|collect| B[(raw CSV)]
    B -->|preprocess| C[(parquet)]
    C -->|train · explain| D[(model · meta · SHAP)]
    D --> E[FastAPI<br/>RandomForest + TreeSHAP]
    F[Next.js 16 · Vercel] -->|/api/* proxy| E
    U((User)) --> F
```

| 영역 | 기술 |
| --- | --- |
| Data / ML | pandas, NumPy, scikit-learn (DecisionTree, RandomForest, GridSearchCV), LightGBM, XGBoost, SHAP, matplotlib |
| API | FastAPI, Uvicorn |
| Web | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4, Recharts 3 |
| Deploy (예정) | Vercel · Heroku/Azure (GitHub Student Pack) · Namecheap `.me` — **운영비 $0** |

## 📊 데이터

| 데이터셋 | ID | 단위 |
| --- | --- | --- |
| 서울시 상권분석서비스(점포-행정동) | [OA-22172](https://data.seoul.go.kr/dataList/OA-22172/S/1/datasetView.do) | 분기 × 행정동 × 업종 |
| 서울시 상권분석서비스(추정매출-행정동) | [OA-22175](https://data.seoul.go.kr/dataList/OA-22175/S/1/datasetView.do) | 분기 × 행정동 × 업종 |
| 서울시 상권분석서비스(길단위인구-행정동) | [OA-22178](https://data.seoul.go.kr/dataList/OA-22178/S/1/datasetView.do) | 분기 × 행정동 |

## 🚀 실행 방법

```bash
# 0) Python 환경 (iCloud 동기화 폴더라면 .nosync로 만들어 동기화에서 제외 — 아래 '주의' 참고)
python3 -m venv .venv.nosync && ln -s .venv.nosync .venv && source .venv/bin/activate
pip install -r ml/requirements.txt -r api/requirements.txt
python -m ipykernel install --user --name biz-risk-predictor   # 노트북 커널 등록

# 1) 데이터 → 모델
cd ml
cp .env.example .env              # SEOUL_API_KEY 입력 (키 없이 시험하려면 python -m pipeline.make_mock)
python -m pipeline.collect
python -m pipeline.collect_macro   # 한국은행 ECOS 거시지표, 비교 실험용 (키 없으면 공개 sample 키 사용)
python -m pipeline.preprocess
python -m pipeline.train
python -m pipeline.explain
cd ..

# 1-1) 제출용 노트북 (data/raw 원본 CSV만 있으면 혼자 실행됨, 15~20분)
jupyter nbconvert --to notebook --execute --inplace ml/notebooks/final_project.ipynb

# 2) API 서버  → http://localhost:8000/docs
cd api && uvicorn app.main:app --reload --port 8000

# 3) 웹 (새 터미널)  → http://localhost:3000
cd web && npm install
echo "ML_API_URL=http://localhost:8000" > .env.local   # 비워두면 목업 모드
npm run dev
```

> ⚠️ **iCloud(데스크탑 및 문서 폴더 동기화) 안에서 개발할 때**
> "Mac 저장 공간 최적화"가 켜져 있으면 `.venv`, `node_modules`의 파일이 클라우드로 내려가고 로컬에서 비워집니다(dataless). 그러면 import나 빌드가 멈춥니다.
> - Python 가상환경: `.venv.nosync` 폴더(이름이 `.nosync`로 끝나면 iCloud가 동기화하지 않음)에 만들고 `.venv` 심볼릭 링크를 둡니다.
> - `node_modules`는 심볼릭 링크로 바꾸면 Turbopack이 모듈을 찾지 못합니다. 대신 동기화 제외 속성을 붙입니다.
>   `xattr -w 'com.apple.fileprovider.ignore#P' 1 web/node_modules` (`web/.next`, `data/raw`, `data/processed`, `ml/artifacts`, `.git`에도 적용)

## 📁 문서

| 문서 | 내용 |
| --- | --- |
| [01 기획서 v2](docs/01_proposal.md) | 문제 정의, 강의 연계, 데이터, 일정, v1 대비 변경 이력 |
| [02 데이터셋 확보 가이드](docs/02_dataset_guide.md) | 인증키 발급 단계별 안내, 컬럼 명세, 수집·임시 데이터 |
| [03 GitHub Student Pack 가이드](docs/03_github_student_pack.md) | 신청 방법, 배포 옵션 비교, 도메인 연결 |
| [04 아키텍처 & API 명세](docs/04_architecture.md) | 구조도, 디렉터리, 엔드포인트, 환경변수 |
| [05 모델링 리포트](docs/05_modeling.md) | 레이블 설계, 피처 37개, 튜닝, 평가, 비교 실험, 오류 분석, 변수 해석 |
| [06 중간 발표 자료](docs/06_presentation.md) | 슬라이드 구성안 · [1차 PPT](docs/presentation/biz-risk-predictor_mid_public.pptx) (데이터 확보·형식·계획) · [2차 PPT](docs/presentation/biz-risk-predictor_mid2_public.pptx) (피처·레이블·중간 결과) · [최종 PPT](docs/presentation/biz-risk-predictor_final_public.pptx) (발표 겸 보고서 20장) |
| [07 개발 일지](docs/07_devlog.md) | 날짜별 작업, 의사결정 기록, 트러블슈팅 |

## 🗺 로드맵

- [x] 기획 확정 및 데이터 확보 경로 검증
- [x] 수집·전처리·학습·SHAP 파이프라인 (임시 데이터로 먼저 검증 후 실데이터 적용)
- [x] FastAPI + Next.js 프로토타입
- [x] 인증키 발급 및 실데이터 수집 (점포 77.5만 · 매출 37.6만 · 유동인구 9,350행)
- [x] 실데이터 1차 모델 (RF Test AUC 0.734) 및 SHAP 해석
- [x] 거시경제 지표 5개(ECOS) 넣은 모델과 안 넣은 모델 비교 → 안 넣은 쪽이 나아 **최종 모델에서 제외** ([05 모델링 §5.1](docs/05_modeling.md))
- [x] 레이블 재설계: 모든 업종에 "다음 분기 폐업률 5% 초과" 단일 기준 적용, LightGBM과 XGBoost 추가 비교 ([05 모델링](docs/05_modeling.md))
- [x] 증감률 피처 18개 추가 (전분기, 전년 동기, 최근 4개 분기), 피처 35개로 재학습
- [x] 업종 정보 세분화: 업종 서울 전체 폐업률 2개 추가, 피처 37개로 재학습 (RF AUC 0.691 → 0.701)
- [x] 최종 제출 노트북 (원본 CSV부터 평가, 해석까지 한 파일에서 재현)
- [ ] 확률 보정, 레이블 20곳 경계 효과 보완
- [ ] 배포: Vercel + Heroku + 커스텀 도메인 (14주차)
- [ ] 확장: 행정동 지도 시각화, 상권변화지표·상주/직장인구 피처

---

<sub>건국대학교 「데이터사이언스활용」 개별 프로젝트 · 데이터 출처: 서울 열린데이터광장 · 서울신용보증재단 상권분석서비스</sub>
