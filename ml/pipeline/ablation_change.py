"""증감률 피처 추가 효과 비교 실험 (ablation).

train.py가 찾은 LightGBM, 랜덤 포레스트 최적 파라미터를 고정하고 피처 묶음만 바꿔서
같은 시간 기준 분할(학습 2021Q1~2025Q1 → 테스트 2025Q2~2026Q1)로 성능을 비교한다.
테스트 4개 분기 각각의 AUC도 함께 기록해, 차이가 한 분기의 우연인지 꾸준한지 확인한다.

결측치: 전분기/전년 데이터가 없는 행(2021년 초, 새로 생긴 조합)은 preprocess에서 같은 분기·업종 중앙값으로 채운다.
"2021년 학습 제외"는 전년 동기 값이 아예 없는 2021년 4개 분기를 학습에서 빼는 다른 처리 방법과 비교한 것이다.

사용법 (ml/ 디렉터리에서, train.py 실행 후):
    python -m pipeline.ablation_change
"""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from .config import ARTIFACT_DIR, BASE_COLS, CHANGE_COLS, CHANGE_FEATURE_GROUPS, PROCESSED_DIR, TARGET_COL
from .train import SEED, param_grids, scores, split_and_label

FEATURE_SETS = {
    f"기본 피처 ({len(BASE_COLS)}개)": BASE_COLS,
    **{f"+ {name} ({len(g)}개)": BASE_COLS + list(g) for name, g in CHANGE_FEATURE_GROUPS.items()},
    f"+ 증감률 전체 ({len(BASE_COLS) + len(CHANGE_COLS)}개)": BASE_COLS + CHANGE_COLS,
}
ALL_CHANGE = BASE_COLS + CHANGE_COLS  # 업종 수준 피처(ablation_industry.py)는 빼고 증감률 효과만 본다


def make_model(name: str, params: dict):
    base = param_grids(1.0)[name][0]  # train.py와 같은 기본 설정
    model = base.set_params(**params)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=-1)
    return model


def run(model, train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> dict:
    model.fit(train[cols].to_numpy(), train[TARGET_COL].to_numpy())
    proba = model.predict_proba(test[cols].to_numpy())[:, 1]
    y = test[TARGET_COL].to_numpy()
    m = scores(y, proba, (proba >= 0.5).astype(int))
    per_q = {q: roc_auc_score(y[idx], proba[idx]) for q, idx in test.groupby("quarter").indices.items()}
    imp = pd.Series(model.feature_importances_, cols, dtype=float)
    return {
        "Test AUC": m["roc_auc"], "PR-AUC": m["pr_auc"], "Accuracy": m["accuracy"], "Precision": m["precision"],
        "Recall": m["recall"], "Specificity": m["specificity"], "F1": m["f1"],
        "분기별 AUC": [round(v, 4) for v in per_q.values()],
        "증감률 중요도 합": float(imp[imp.index.isin(CHANGE_COLS)].sum() / imp.sum()),
    }


def main() -> None:
    meta = json.loads((ARTIFACT_DIR / "meta.json").read_text())
    train, test, _ = split_and_label(pd.read_parquet(PROCESSED_DIR / "dataset.parquet"))
    rows = []
    for name in ("lightgbm", "random_forest"):
        params = meta["results"][name]["best_params"]
        experiments = [(label, cols, train) for label, cols in FEATURE_SETS.items()]
        experiments.append(("+ 증감률 전체, 2021년 학습 제외", ALL_CHANGE, train[train["quarter"] >= "20221"]))
        for label, cols, tr in experiments:
            row = {"모델": name, "피처 묶음": label, "학습 행 수": len(tr), **run(make_model(name, params), tr, test, cols)}
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

    out = pd.DataFrame(rows)
    print("\n", out.drop(columns="분기별 AUC").round(4).to_string(index=False))
    (ARTIFACT_DIR / "ablation_change.json").write_text(
        json.dumps(out.round(4).to_dict(orient="records"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
