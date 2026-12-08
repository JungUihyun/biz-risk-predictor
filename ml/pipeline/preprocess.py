"""원천 데이터(data/raw)를 정제·병합해 학습용 데이터셋(data/processed)을 만든다.

출력:
    data/processed/dataset.parquet   t분기 피처 + t+1분기 폐업률 (학습/평가용)
    data/processed/latest.parquet    가장 최근 분기 피처 (서비스 추론용, 레이블 없음)

사용법 (ml/ 디렉터리에서):
    python -m pipeline.preprocess
"""
import numpy as np
import pandas as pd

from .config import (FEATURE_COLS, INDUSTRY_GROUPS, KEY_COLS, MACRO_COLS, MIN_STORES, PROCESSED_DIR, RAW_DIR,
                     TEST_QUARTERS)


def quarter_index(code: pd.Series) -> pd.Series:
    """'20241' → 연속 정수 인덱스 (분기 간 차이 계산용)."""
    code = code.astype(int)
    return (code // 10) * 4 + (code % 10) - 1


def load_macro() -> pd.DataFrame:
    """분기별 거시경제 지표 (collect_macro.py가 만든 data/raw/macro.csv)."""
    path = RAW_DIR / "macro.csv"
    if not path.exists():
        raise SystemExit("data/raw/macro.csv가 없습니다. 먼저 `python -m pipeline.collect_macro`를 실행하세요.")
    return pd.read_csv(path, dtype={"quarter": str})[["quarter", *MACRO_COLS]]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if (RAW_DIR / "MOCK_DATA.txt").exists():
        print("⚠️  data/raw 는 make_mock.py로 만든 임시(가상) 데이터입니다. 결과를 실제 상권 해석에 쓰지 마세요.")
    dtype = {"STDR_YYQU_CD": str, "ADSTRD_CD": str, "SVC_INDUTY_CD": str}
    stores = pd.read_csv(RAW_DIR / "stores.csv", dtype=dtype)
    sales = pd.read_csv(RAW_DIR / "sales.csv", dtype=dtype)
    flpop = pd.read_csv(RAW_DIR / "flpop.csv", dtype=dtype)
    return stores, sales, flpop


def build_stores(stores: pd.DataFrame) -> pd.DataFrame:
    df = stores.rename(columns={
        "STDR_YYQU_CD": "quarter", "ADSTRD_CD": "dong_code", "ADSTRD_CD_NM": "dong_name",
        "SVC_INDUTY_CD": "industry_code", "SVC_INDUTY_CD_NM": "industry_name",
        "STOR_CO": "store_count", "SIMILR_INDUTY_STOR_CO": "similar_store_count",
        "FRC_STOR_CO": "franchise_count", "OPBIZ_RT": "open_rate", "CLSBIZ_RT": "close_rate",
        "CLSBIZ_STOR_CO": "close_count",
    })
    # 원천 폐업률(CLSBIZ_RT) = 폐업 점포 수 ÷ 유사업종 점포 수 × 100 (유사업종 점포 수 = 일반 + 프랜차이즈 점포 수)
    df = df[KEY_COLS + ["dong_name", "industry_name", "store_count", "similar_store_count",
                        "franchise_count", "open_rate", "close_rate", "close_count"]].copy()
    df["franchise_ratio"] = df["franchise_count"] / df["similar_store_count"].replace(0, np.nan)
    df["industry_group"] = df["industry_code"].str[:3]
    return df


def build_sales(sales: pd.DataFrame) -> pd.DataFrame:
    df = sales.rename(columns={
        "STDR_YYQU_CD": "quarter", "ADSTRD_CD": "dong_code", "SVC_INDUTY_CD": "industry_code",
        "THSMON_SELNG_AMT": "sales_amount",
    })
    df["weekend_sales_ratio"] = df["WKEND_SELNG_AMT"] / df["sales_amount"].replace(0, np.nan)
    return df[KEY_COLS + ["sales_amount", "weekend_sales_ratio"]]


def build_flpop(flpop: pd.DataFrame) -> pd.DataFrame:
    df = flpop.rename(columns={
        "STDR_YYQU_CD": "quarter", "ADSTRD_CD": "dong_code", "TOT_FLPOP_CO": "floating_pop",
    })
    day_cols = [f"{d}_FLPOP_CO" for d in ["MON", "TUES", "WED", "THUR", "FRI", "SAT", "SUN"]]
    df["weekend_pop_ratio"] = (df["SAT_FLPOP_CO"] + df["SUN_FLPOP_CO"]) / df[day_cols].sum(axis=1)
    return df[["quarter", "dong_code", "floating_pop", "weekend_pop_ratio"]]


def lagged(df: pd.DataFrame, cols: list[str], k: int) -> pd.DataFrame:
    """같은 (행정동, 업종)의 k분기 전 값. 그 분기 데이터가 없으면 NaN (분기가 비어 있어도 정확히 k분기 전만 본다)."""
    keys = ["dong_code", "industry_code", "qidx"]
    past = df[keys + cols].copy()
    past["qidx"] += k
    return df[keys].merge(past, on=keys, how="left")[cols].set_axis(df.index)


def growth(cur: pd.Series, past: pd.Series) -> pd.Series:
    """증감률 (현재-과거)/과거. 과거가 0이면 계산할 수 없으므로 NaN."""
    return (cur - past) / past.replace(0, np.nan)


def add_change_features(df: pd.DataFrame) -> pd.DataFrame:
    """전분기, 전년 동기, 최근 4개 분기 기준의 증감률 피처 (config.BASE_FEATURES, CHANGE_FEATURE_GROUPS)."""
    count_cols = ["store_count", "similar_store_count", "sales_amount", "sales_per_store", "floating_pop", "pop_per_store"]
    rate_cols = ["open_rate", "close_rate", "franchise_ratio", "weekend_sales_ratio"]
    prev1, prev2, prev4 = (lagged(df, count_cols + rate_cols, k) for k in (1, 2, 4))
    prev3 = lagged(df, ["open_rate", "close_rate"], 3)
    new = {
        # 전분기 대비
        "store_count_qoq": growth(df["store_count"], prev1["store_count"]),
        "sales_qoq": growth(df["sales_amount"], prev1["sales_amount"]),
        **{f"{c}_qoq": growth(df[c], prev1[c])
           for c in ["similar_store_count", "sales_per_store", "floating_pop", "pop_per_store"]},
        **{f"{c}_diff": df[c] - prev1[c] for c in rate_cols},
        # 전년 동기 대비 (계절 효과를 빼고 1년 사이의 변화를 본다)
        "store_count_yoy": growth(df["store_count"], prev4["store_count"]),
        "sales_yoy": growth(df["sales_amount"], prev4["sales_amount"]),
        "sales_per_store_yoy": growth(df["sales_per_store"], prev4["sales_per_store"]),
        "floating_pop_yoy": growth(df["floating_pop"], prev4["floating_pop"]),
        "close_rate_yoy_diff": df["close_rate"] - prev4["close_rate"],
        # 최근 추세: 한 분기 폐업률은 점포 1~2곳에 크게 흔들리므로 여러 분기를 평균해 안정적인 수준을 본다
        "close_rate_prev": prev1["close_rate"],
        "open_rate_prev": prev1["open_rate"],
        "store_count_2q": growth(df["store_count"], prev2["store_count"]),
    }
    for c in ["close_rate", "open_rate"]:
        new[f"{c}_4q_mean"] = pd.concat([df[c], prev1[c], prev2[c], prev3[c]], axis=1).mean(axis=1)
    return pd.concat([df, pd.DataFrame(new, index=df.index).replace([np.inf, -np.inf], np.nan)], axis=1)


def add_group_close_rate(df: pd.DataFrame, key: str, name: str) -> pd.DataFrame:
    """key(업종 또는 행정동) 전체의 폐업률: 같은 분기 모든 조합의 폐업 점포 수 합 ÷ 유사업종 점포 수 합 × 100.
    name_4q는 최근 4개 분기(t ~ t-3)를 합쳐서 계산한다. 점포 5곳 미만 조합도 포함해야 하므로 필터 전에 호출한다."""
    cols = ["close_count", "similar_store_count"]
    per_q = df.groupby([key, "qidx"])[cols].sum().reset_index()
    per_q[name] = per_q["close_count"] / per_q["similar_store_count"].replace(0, np.nan) * 100
    shifted = []
    for k in range(4):  # t, t-1, t-2, t-3 분기를 t에 모아 합친다
        part = per_q[[key, "qidx", *cols]].copy()
        part["qidx"] += k
        shifted.append(part)
    roll = pd.concat(shifted).groupby([key, "qidx"])[cols].sum()
    per_q = per_q.merge((roll["close_count"] / roll["similar_store_count"].replace(0, np.nan) * 100)
                        .rename(f"{name}_4q"), on=[key, "qidx"], how="left")
    return df.merge(per_q[[key, "qidx", name, f"{name}_4q"]], on=[key, "qidx"], how="left")


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    stores, sales, flpop = load_raw()
    df = build_stores(stores)
    df = df.merge(build_sales(sales), on=KEY_COLS, how="left")
    df = df.merge(build_flpop(flpop), on=["quarter", "dong_code"], how="left")
    # 거시경제 지표는 분기마다 하나의 값(전국)이므로 분기 기준으로 모든 행에 붙인다
    df = df.merge(load_macro(), on="quarter", how="left")
    missing_q = sorted(df.loc[df[MACRO_COLS].isna().any(axis=1), "quarter"].unique())
    assert not missing_q, f"거시경제 지표가 없는 분기: {missing_q} (collect_macro.py를 다시 실행하세요)"
    df["qidx"] = quarter_index(df["quarter"])

    # 파생 피처
    # 추정매출은 일반+프랜차이즈 전체(= 유사업종 점포)의 합계이므로 같은 범위의 점포 수로 나눈다
    df["sales_per_store"] = df["sales_amount"] / df["similar_store_count"].replace(0, np.nan)
    df["pop_per_store"] = df["floating_pop"] / df["similar_store_count"].replace(0, np.nan)
    df = add_change_features(df)
    # 업종 서울 전체 폐업률 (최종 피처) / 행정동 전체 폐업률 (비교 실험용, ablation_industry.py)
    df = add_group_close_rate(df, "industry_code", "ind_close_rate")
    df = add_group_close_rate(df, "dong_code", "dong_close_rate")
    for grp in INDUSTRY_GROUPS:
        df[f"grp_{grp}"] = (df["industry_group"] == grp).astype(int)

    # 추정매출은 37개 업종(전문서비스·오락 등)에 아예 제공되지 않으므로, 대체 전에 제공 여부를 피처로 남긴다
    df["has_sales"] = df["sales_amount"].notna().astype(int)

    # 결측치 현황 → 같은 분기·업종의 중앙값으로 대체, 그래도 남으면 학습 구간의 중앙값
    # (테스트 기간 값이 채우는 값에 섞이지 않도록. 학습 구간 = train.py의 분할과 같은 범위)
    print("결측치 현황:\n", df[FEATURE_COLS].isna().sum()[lambda s: s > 0])
    in_train_period = df["qidx"] <= df["qidx"].max() - 1 - TEST_QUARTERS
    for col in FEATURE_COLS:
        df[col] = df.groupby(["quarter", "industry_code"])[col].transform(lambda x: x.fillna(x.median()))
        df[col] = df[col].fillna(df.loc[in_train_period, col].median())
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], 0).astype("float64")

    # 다음 분기 폐업률 붙이기 (레이블 원천)
    nxt = df[["dong_code", "industry_code", "qidx", "close_rate"]].copy()
    nxt["qidx"] -= 1
    nxt = nxt.rename(columns={"close_rate": "next_close_rate"})
    df = df.merge(nxt, on=["dong_code", "industry_code", "qidx"], how="left")

    df = df[df["store_count"] >= MIN_STORES]
    latest = df[df["qidx"] == df["qidx"].max()].drop(columns="next_close_rate")
    dataset = df.dropna(subset=["next_close_rate"])
    return dataset, latest


def main() -> None:
    dataset, latest = build_dataset()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dataset.to_parquet(PROCESSED_DIR / "dataset.parquet", index=False)
    latest.to_parquet(PROCESSED_DIR / "latest.parquet", index=False)
    print(f"dataset: {dataset.shape}, 분기 {dataset['quarter'].min()}~{dataset['quarter'].max()}")
    print(f"latest:  {latest.shape}, 분기 {latest['quarter'].iloc[0]}")


if __name__ == "__main__":
    main()
