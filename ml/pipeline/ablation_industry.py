"""업종 정보 세분화 비교 실험 (ablation).

2차 중간 발표 피드백 "업종을 대분류 3개로 줄이면 성능이 떨어진다"에 따라, 업종 정보를 넣는 방법을 비교한다.
train.py가 찾은 LightGBM, 랜덤 포레스트 최적 파라미터를 고정하고 피처 묶음만 바꿔 같은 시간 기준 분할로 평가한다.

비교하는 방법
- 대분류 원-핫 3개만 (기본 + 증감률)
- + 업종 100개 원-핫
- + 업종별 고위험 비율 (학습 구간 레이블 평균, target encoding: 정답을 쓰므로 학습 구간으로만 계산)
- + 업종 서울 전체 폐업률 2개 (최종 모델, 레이블을 쓰지 않음)
- + 행정동 전체 폐업률 2개 (지역 정보 비교용)

사용법 (ml/ 디렉터리에서, train.py 실행 후):
    python -m pipeline.ablation_industry
"""
import json

import numpy as np
import pandas as pd

from .ablation_change import make_model, run
from .config import ARTIFACT_DIR, BASE_COLS, CHANGE_COLS, FEATURE_COLS, PROCESSED_DIR, TARGET_COL
from .train import SEED, split_and_label

BASE = BASE_COLS + CHANGE_COLS


def main() -> None:
    meta = json.loads((ARTIFACT_DIR / "meta.json").read_text())
    df = pd.read_parquet(PROCESSED_DIR / "dataset.parquet")
    onehot = pd.get_dummies(df["industry_code"], prefix="ind").astype(np.int8)
    ind_cols = list(onehot.columns)
    df = pd.concat([df, onehot], axis=1)
    train, test, _ = split_and_label(df)
    rate = train.groupby("industry_code")[TARGET_COL].mean()
    train["ind_target_rate"] = train["industry_code"].map(rate)
    test["ind_target_rate"] = test["industry_code"].map(rate).fillna(train[TARGET_COL].mean())

    feature_sets = {
        f"대분류 원-핫 3개 ({len(BASE)}개)": BASE,
        f"+ 업종 100개 원-핫 ({len(BASE) + len(ind_cols)}개)": BASE + ind_cols,
        "+ 업종별 고위험 비율 (학습 구간)": BASE + ["ind_target_rate"],
        f"+ 업종 서울 전체 폐업률 ({len(FEATURE_COLS)}개, 최종)": FEATURE_COLS,
        "+ 행정동 전체 폐업률": BASE + ["dong_close_rate", "dong_close_rate_4q"],
    }
    rows = []
    for name in ("lightgbm", "random_forest"):
        params = meta["results"][name]["best_params"]
        for label, cols in feature_sets.items():
            row = {"모델": name, "피처 묶음": label, **run(make_model(name, params), train, test, cols)}
            row.pop("증감률 중요도 합")
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    out = pd.DataFrame(rows)
    print("\n", out.drop(columns="분기별 AUC").round(4).to_string(index=False))
    (ARTIFACT_DIR / "ablation_industry.json").write_text(
        json.dumps(out.round(4).to_dict(orient="records"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
