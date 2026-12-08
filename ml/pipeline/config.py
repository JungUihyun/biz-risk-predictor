"""프로젝트 전역 설정: 경로, API 서비스명, 피처/레이블 정의."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"

# 서울 열린데이터광장 OpenAPI (행정동 단위 상권분석서비스)
SEOUL_API_BASE = "http://openapi.seoul.go.kr:8088"
SEOUL_SERVICES = {
    "stores": "VwsmAdstrdStorW",   # 점포-행정동 (점포수, 개업률, 폐업률)
    "sales": "VwsmAdstrdSelngW",   # 추정매출-행정동
    "flpop": "VwsmAdstrdFlpopW",   # 길단위인구-행정동 (업종 구분 없음)
}
PAGE_SIZE = 1000  # 서울 OpenAPI 1회 최대 호출 건수

# 공통 키
KEY_COLS = ["quarter", "dong_code", "industry_code"]

# 노이즈 제거: 점포 수가 너무 적으면 폐업률이 0% / 50% / 100%처럼 튀므로 제외
MIN_STORES = 5

# 레이블: "다음 분기" 폐업률이 5%를 넘으면 고위험(1). 모든 업종에 같은 숫자 기준을 쓴다.
# - 5%는 학습 구간(2021Q1~2025Q1) 전체 상권의 다음 분기 폐업률 80분위수(= 상위 20% 경계)
# - 2차 중간 발표 피드백 반영: 업종 대분류별 상위 30%(외식 6%, 서비스·소매 1%) 대신 명확한 단일 기준.
#   서비스·소매 1% 기준은 사실상 "1곳이라도 폐업"이라 점포가 많을수록 고위험이 되는 편향이 있었다.
# ※ 같은 분기 폐업률을 피처와 레이블에 동시에 쓰면 데이터 누수(leakage)가 발생하므로
#    t분기 피처 → t+1분기 폐업 위험을 예측하는 구조로 설계한다.
RISK_CLOSE_RATE = 5.0

# 시간 기반 분할: 마지막 N개 분기를 테스트셋으로 사용 (미래 데이터로 학습하는 것을 방지)
TEST_QUARTERS = 4

# 위험도 3단계 표시용 확률 구간 (UI: 안정/보통/위험)
RISK_BANDS = [(0.0, 0.35, "안정"), (0.35, 0.6, "보통"), (0.6, 1.01, "위험")]

# 업종 대분류 (서비스업종코드 앞 3자리)
INDUSTRY_GROUPS = {"CS1": "외식업", "CS2": "서비스업", "CS3": "소매업"}

# 모델 입력 피처와 한국어 라벨 (SHAP 시각화/리포트에 사용)
# 1) 기본 피처 17개 (2차 중간 발표까지 사용)
BASE_FEATURES = {
    "store_count": "점포 수",
    "similar_store_count": "유사업종 점포 수",
    "franchise_ratio": "프랜차이즈 비율",
    "open_rate": "개업률",
    "close_rate": "현재 분기 폐업률",
    "store_count_qoq": "점포 수 증감률(전분기 대비)",
    "sales_amount": "추정 매출액",
    "sales_per_store": "점포당 매출액",
    "sales_qoq": "매출 증감률(전분기 대비)",
    "weekend_sales_ratio": "주말 매출 비중",
    "has_sales": "매출 데이터 제공 여부",
    "floating_pop": "유동인구",
    "pop_per_store": "점포당 유동인구",
    "weekend_pop_ratio": "주말 유동인구 비중",
    "grp_CS1": "업종: 외식업",
    "grp_CS2": "업종: 서비스업",
    "grp_CS3": "업종: 소매업",
}
# 2) 증감률 피처 18개 (2차 중간 발표 피드백 "증감률 데이터를 적극적으로 추가" 반영, ablation_change.py로 효과 비교)
#    개수/금액은 증감률((현재-과거)/과거), 비율(%)은 차이(현재-과거, %p)로 계산한다.
#    과거 분기 데이터가 없으면(2021년 초, 새로 생긴 조합) 결측 → 같은 분기·업종 중앙값으로 대체
CHANGE_FEATURE_GROUPS = {
    "전분기 대비": {
        "similar_store_count_qoq": "유사업종 점포 수 증감률(전분기 대비)",
        "sales_per_store_qoq": "점포당 매출 증감률(전분기 대비)",
        "floating_pop_qoq": "유동인구 증감률(전분기 대비)",
        "pop_per_store_qoq": "점포당 유동인구 증감률(전분기 대비)",
        "open_rate_diff": "개업률 변화(전분기 대비, %p)",
        "close_rate_diff": "폐업률 변화(전분기 대비, %p)",
        "franchise_ratio_diff": "프랜차이즈 비율 변화(전분기 대비)",
        "weekend_sales_ratio_diff": "주말 매출 비중 변화(전분기 대비)",
    },
    "전년 동기 대비": {
        "store_count_yoy": "점포 수 증감률(전년 동기 대비)",
        "sales_yoy": "매출 증감률(전년 동기 대비)",
        "sales_per_store_yoy": "점포당 매출 증감률(전년 동기 대비)",
        "floating_pop_yoy": "유동인구 증감률(전년 동기 대비)",
        "close_rate_yoy_diff": "폐업률 변화(전년 동기 대비, %p)",
    },
    "최근 추세": {
        "close_rate_prev": "직전 분기 폐업률",
        "open_rate_prev": "직전 분기 개업률",
        "close_rate_4q_mean": "최근 4개 분기 평균 폐업률",
        "open_rate_4q_mean": "최근 4개 분기 평균 개업률",
        "store_count_2q": "점포 수 증감률(2분기 전 대비)",
    },
}
CHANGE_FEATURES = {k: v for group in CHANGE_FEATURE_GROUPS.values() for k, v in group.items()}
# 3) 업종 수준 피처 2개 (2차 중간 발표 피드백 "업종을 3개로 줄이면 성능이 떨어진다" 반영, ablation_industry.py로 비교)
#    같은 분기 서울 전체 행정동에서 이 업종의 폐업 점포 수 합 ÷ 유사업종 점포 수 합 × 100 (점포 5곳 미만 조합도 포함)
#    레이블을 쓰지 않으므로 누수가 없고, 업종 100개를 원-핫으로 넣는 것과 성능이 같으면서 피처는 2개뿐이다
INDUSTRY_FEATURES = {
    "ind_close_rate": "업종 서울 전체 폐업률(현재 분기)",
    "ind_close_rate_4q": "업종 서울 전체 폐업률(최근 4개 분기)",
}
FEATURES = {**BASE_FEATURES, **CHANGE_FEATURES, **INDUSTRY_FEATURES}
BASE_COLS = list(BASE_FEATURES.keys())
CHANGE_COLS = list(CHANGE_FEATURES.keys())
INDUSTRY_COLS = list(INDUSTRY_FEATURES.keys())
FEATURE_COLS = list(FEATURES.keys())

# 거시경제 지표 (한국은행 ECOS, 분기별 전국 값 — 같은 분기의 모든 행에 동일하게 붙는다)
# 데이터셋에는 남겨 두지만 최종 모델 입력에서는 뺐다.
# 넣은 모델과 안 넣은 모델을 비교(ablation_macro.py)한 결과 안 넣은 쪽이 테스트 성능이 더 좋았기 때문
# (학습 구간이 17개 분기뿐이라 지표마다 값이 17종류 → 모델이 "어느 분기인지"를 외우는 데 쓰임). docs/05_modeling.md §5.1 참고
MACRO_FEATURES = {
    "gdp_growth": "GDP 성장률",
    "consumption_growth": "민간소비 증감률",
    "cpi_yoy": "소비자물가 상승률",
    "base_rate": "기준금리",
    "consumer_sentiment": "소비자심리지수",
}
MACRO_COLS = list(MACRO_FEATURES.keys())
# 물가 상승률(전년 동기 대비)을 2021Q1부터 계산하려면 1년 앞선 2020Q1부터 받아야 한다
MACRO_START_QUARTER = "2020Q1"
TARGET_COL = "risk_label"

# 서울시 25개 자치구 (행정동코드 앞 5자리)
SEOUL_GU = {
    "11110": "종로구", "11140": "중구", "11170": "용산구", "11200": "성동구",
    "11215": "광진구", "11230": "동대문구", "11260": "중랑구", "11290": "성북구",
    "11305": "강북구", "11320": "도봉구", "11350": "노원구", "11380": "은평구",
    "11410": "서대문구", "11440": "마포구", "11470": "양천구", "11500": "강서구",
    "11530": "구로구", "11545": "금천구", "11560": "영등포구", "11590": "동작구",
    "11620": "관악구", "11650": "서초구", "11680": "강남구", "11710": "송파구",
    "11740": "강동구",
}
