from pathlib import Path  # 파일 상단 import에 추가

# 기존 load_raw_data 함수를 아래 두 함수로 교체
def find_diamonds_csv() -> str | None:
    search_roots = [Path(__file__).resolve().parent, Path.cwd()]
    seen = set()
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.csv"):
            resolved = str(p.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            if p.name.lower() == "diamonds.csv":
                return resolved
    return None


@st.cache_data
def read_csv_cached(file_path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(file_path)


def load_raw_data(file_buffer=None) -> pd.DataFrame:
    if file_buffer is not None:
        return pd.read_csv(file_buffer)
    csv_path = find_diamonds_csv()
    if csv_path is not None:
        return read_csv_cached(csv_path, os.path.getmtime(csv_path))
    return pd.DataFrame()

import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    root_mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
)

# -----------------------------------------------------------------------------
# Page Config & Constants
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="다이아몬드 가격 예측 데이터 분석 보고서",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CUT_MAP = {k: i + 1 for i, k in enumerate(CUT_ORDER)}
COLOR_MAP = {k: i + 1 for i, k in enumerate(COLOR_ORDER)}
CLARITY_MAP = {k: i + 1 for i, k in enumerate(CLARITY_ORDER)}


# -----------------------------------------------------------------------------
# Data Loading & Preprocessing
# -----------------------------------------------------------------------------
@st.cache_data
def load_raw_data(file_buffer=None) -> pd.DataFrame:
    if file_buffer is not None:
        return pd.read_csv(file_buffer)
    if os.path.exists("diamonds.csv"):
        return pd.read_csv("diamonds.csv")
    return pd.DataFrame()


@st.cache_data
def preprocess_data(df_raw: pd.DataFrame):
    raw_rows = len(df_raw)
    dup_count = int(df_raw.duplicated().sum())
    df_no_dup = df_raw.drop_duplicates().reset_index(drop=True)

    outlier_mask = (
        (df_no_dup["x"] == 0)
        | (df_no_dup["y"] == 0)
        | (df_no_dup["z"] == 0)
        | (df_no_dup["y"] > 20)
        | (df_no_dup["z"] > 20)
    )
    outlier_count = int(outlier_mask.sum())
    df_clean = df_no_dup[~outlier_mask].reset_index(drop=True)

    df_clean["cut"] = pd.Categorical(df_clean["cut"], categories=CUT_ORDER, ordered=True)
    df_clean["color"] = pd.Categorical(df_clean["color"], categories=COLOR_ORDER, ordered=True)
    df_clean["clarity"] = pd.Categorical(df_clean["clarity"], categories=CLARITY_ORDER, ordered=True)

    summary = {
        "raw_rows": raw_rows,
        "dup_count": dup_count,
        "after_dup_rows": len(df_no_dup),
        "outlier_count": outlier_count,
        "final_rows": len(df_clean),
        "retention_pct": len(df_clean) / raw_rows * 100.0,
    }
    return df_clean, summary


def build_4c_features(df_in: pd.DataFrame, include_interactions: bool = True) -> pd.DataFrame:
    out = pd.DataFrame(index=df_in.index)
    out["log_carat"] = np.log(df_in["carat"])
    dummies = pd.get_dummies(df_in[["cut", "color", "clarity"]], drop_first=True, dtype=float)
    out = pd.concat([out, dummies], axis=1)
    if include_interactions:
        for col in dummies.columns:
            out[f"log_carat_x_{col}"] = out["log_carat"] * dummies[col]
    return out


# -----------------------------------------------------------------------------
# Correlation, VIF, Model Training & Evaluation
# -----------------------------------------------------------------------------
@st.cache_data
def compute_correlation_and_vif(df_clean: pd.DataFrame):
    num_cols = ["carat", "depth", "table", "x", "y", "z"]
    pearson_num = df_clean[num_cols].corr(method="pearson")

    corr_inv = np.linalg.inv(pearson_num.values)
    vif_num = pd.Series(np.diag(corr_inv), index=num_cols)

    df_ord = df_clean.copy()
    df_ord["cut"] = df_ord["cut"].astype(str).map(CUT_MAP)
    df_ord["color"] = df_ord["color"].astype(str).map(COLOR_MAP)
    df_ord["clarity"] = df_ord["clarity"].astype(str).map(CLARITY_MAP)

    corr_4c_inv = np.linalg.inv(df_ord[["carat", "cut", "color", "clarity"]].corr().values)
    vif_4c = pd.Series(np.diag(corr_4c_inv), index=["carat", "cut", "color", "clarity"])

    features = ["carat", "y", "x", "z", "table", "depth", "cut", "color", "clarity"]
    z_carat = df_ord[["carat"]].values
    res_carat = df_ord["price"].values - LinearRegression().fit(z_carat, df_ord["price"].values).predict(z_carat)

    target_rows = []
    for col in features:
        r_p, _ = stats.pearsonr(df_ord[col], df_ord["price"])
        r_s, _ = stats.spearmanr(df_ord[col], df_ord["price"])
        r_log, _ = stats.pearsonr(df_ord[col], np.log(df_ord["price"]))
        if col == "carat":
            part_r = np.nan
        else:
            res_x = df_ord[col].values - LinearRegression().fit(z_carat, df_ord[col].values).predict(z_carat)
            part_r = stats.pearsonr(res_x, res_carat)[0]
        target_rows.append(
            {
                "독립변수": col,
                "피어슨 (r)": round(float(r_p), 4),
                "스피어만 (ρ)": round(float(r_s), 4),
                "log(price) 피어슨": round(float(r_log), 4),
                "carat 통제 편상관": "-" if np.isnan(part_r) else f"{part_r:+.4f}",
                "VIF (수치형)": "-" if col not in vif_num else round(float(vif_num[col]), 2),
                "VIF (4C 조합)": "-" if col not in vif_4c else round(float(vif_4c[col]), 3),
            }
        )
    return pearson_num, pd.DataFrame(target_rows)


@st.cache_resource
def train_and_evaluate_models(df_clean: pd.DataFrame):
    X_raw = df_clean[["carat", "cut", "color", "clarity"]].copy()
    y_raw = df_clean["price"].values

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=42
    )

    # 1. Compare 4 transform combinations (Raw/Log price x Raw/Log carat)
    X_tr_base = pd.get_dummies(X_tr_raw, drop_first=True, dtype=float)
    X_te_base = pd.get_dummies(X_te_raw, drop_first=True, dtype=float)

    X_tr_logc = X_tr_base.copy()
    X_te_logc = X_te_base.copy()
    X_tr_logc["carat"] = np.log(X_tr_logc["carat"])
    X_te_logc["carat"] = np.log(X_te_logc["carat"])

    configs = [
        ("원본 price", "변환 안 함 (carat)", X_tr_base, X_te_base, False),
        ("원본 price", "로그 변환 (log_carat)", X_tr_logc, X_te_logc, False),
        ("log(price)", "변환 안 함 (carat)", X_tr_base, X_te_base, True),
        ("log(price)", "로그 변환 (log_carat)", X_tr_logc, X_te_logc, True),
    ]

    comp_rows = []
    fitted_basic = {}
    for y_lbl, x_lbl, xtr, xte, is_log_y in configs:
        t_tr = np.log(y_tr) if is_log_y else y_tr
        m = LinearRegression().fit(xtr, t_tr)
        res_tr = t_tr - m.predict(xtr)
        hetero_r = float(stats.pearsonr(np.abs(res_tr), X_tr_base["carat"])[0])
        if is_log_y:
            smear = float(np.mean(np.exp(res_tr)))
            pred_d = np.exp(m.predict(xte)) * smear
        else:
            smear = 1.0
            pred_d = m.predict(xte)

        fitted_basic[(y_lbl, x_lbl)] = (m, smear)
        comp_rows.append(
            {
                "종속변수 (price)": y_lbl,
                "독립변수 (carat)": x_lbl,
                "달러 R²": round(float(r2_score(y_te, pred_d)), 4),
                "RMSE ($)": round(float(root_mean_squared_error(y_te, pred_d)), 2),
                "MAE ($)": round(float(mean_absolute_error(y_te, pred_d)), 2),
                "MAPE (%)": round(float(mean_absolute_percentage_error(y_te, pred_d) * 100), 2),
                "음수 예측(건)": int((pred_d <= 0).sum()),
                "이분산성 상관계수": round(hetero_r, 4),
            }
        )

    # 2. Final Model Training: Log-Log OLS + Interaction terms (35 features)
    X_tr_final = build_4c_features(X_tr_raw, include_interactions=True)
    X_te_final = build_4c_features(X_te_raw, include_interactions=True)

    y_tr_log = np.log(y_tr)
    y_te_log = np.log(y_te)

    final_model = LinearRegression().fit(X_tr_final, y_tr_log)
    tr_log_pred = final_model.predict(X_tr_final)
    smearing_final = float(np.mean(np.exp(y_tr_log - tr_log_pred)))

    tr_dollar_pred = np.exp(tr_log_pred) * smearing_final
    te_log_pred = final_model.predict(X_te_final)
    te_dollar_pred = np.exp(te_log_pred) * smearing_final

    # Coefficient table
    coef_rows = []
    for col, val in zip(X_tr_final.columns, final_model.coef_):
        coef_rows.append(
            {
                "피처명": col,
                "항목 구분": (
                    "교호작용항"
                    if col.startswith("log_carat_x_")
                    else ("연속형(무게)" if col == "log_carat" else "주효과(등급)")
                ),
                "회귀계수 (β)": round(float(val), 4),
                "1.0ct 기준 가격 배율 (exp(β))": "-" if col.startswith("log_carat") else round(float(np.exp(val)), 3),
            }
        )
    coef_df = pd.DataFrame(coef_rows)

    # 3. 5-Fold Cross-Validation on full dataset
    X_all_feat = build_4c_features(X_raw, include_interactions=True)
    y_all_log = np.log(y_raw)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    cv_log_r2, cv_log_rmse = [], []
    cv_d_r2, cv_d_rmse, cv_d_mae, cv_d_mape = [], [], [], []
    for tr_i, va_i in kf.split(X_all_feat):
        m_cv = LinearRegression().fit(X_all_feat.iloc[tr_i], y_all_log[tr_i])
        sm_cv = float(np.mean(np.exp(y_all_log[tr_i] - m_cv.predict(X_all_feat.iloc[tr_i]))))
        va_lp = m_cv.predict(X_all_feat.iloc[va_i])
        va_dp = np.exp(va_lp) * sm_cv

        cv_log_r2.append(r2_score(y_all_log[va_i], va_lp))
        cv_log_rmse.append(root_mean_squared_error(y_all_log[va_i], va_lp))
        cv_d_r2.append(r2_score(y_raw[va_i], va_dp))
        cv_d_rmse.append(root_mean_squared_error(y_raw[va_i], va_dp))
        cv_d_mae.append(mean_absolute_error(y_raw[va_i], va_dp))
        cv_d_mape.append(mean_absolute_percentage_error(y_raw[va_i], va_dp) * 100)

    eval_summary_df = pd.DataFrame(
        [
            {
                "데이터셋 구분": f"훈련 세트 (Train, n={len(y_tr):,})",
                "로그 R²": round(float(r2_score(y_tr_log, tr_log_pred)), 4),
                "로그 RMSE": round(float(root_mean_squared_error(y_tr_log, tr_log_pred)), 4),
                "달러 R²": round(float(r2_score(y_tr, tr_dollar_pred)), 4),
                "달러 RMSE ($)": round(float(root_mean_squared_error(y_tr, tr_dollar_pred)), 2),
                "달러 MAE ($)": round(float(mean_absolute_error(y_tr, tr_dollar_pred)), 2),
                "MAPE (%)": round(float(mean_absolute_percentage_error(y_tr, tr_dollar_pred) * 100), 2),
            },
            {
                "데이터셋 구분": f"테스트 세트 (Test, n={len(y_te):,})",
                "로그 R²": round(float(r2_score(y_te_log, te_log_pred)), 4),
                "로그 RMSE": round(float(root_mean_squared_error(y_te_log, te_log_pred)), 4),
                "달러 R²": round(float(r2_score(y_te, te_dollar_pred)), 4),
                "달러 RMSE ($)": round(float(root_mean_squared_error(y_te, te_dollar_pred)), 2),
                "달러 MAE ($)": round(float(mean_absolute_error(y_te, te_dollar_pred)), 2),
                "MAPE (%)": round(float(mean_absolute_percentage_error(y_te, te_dollar_pred) * 100), 2),
            },
            {
                "데이터셋 구분": "5-Fold 교차검증 평균 (CV Mean)",
                "로그 R²": round(float(np.mean(cv_log_r2)), 4),
                "로그 RMSE": round(float(np.mean(cv_log_rmse)), 4),
                "달러 R²": round(float(np.mean(cv_d_r2)), 4),
                "달러 RMSE ($)": round(float(np.mean(cv_d_rmse)), 2),
                "달러 MAE ($)": round(float(np.mean(cv_d_mae)), 2),
                "MAPE (%)": round(float(np.mean(cv_d_mape)), 2),
            },
        ]
    )

    # 4. Price-tier error breakdown on Test Set
    test_eval_df = X_te_raw.copy()
    test_eval_df["actual_price"] = y_te
    test_eval_df["pred_price"] = te_dollar_pred
    test_eval_df["abs_error"] = np.abs(te_dollar_pred - y_te)
    test_eval_df["pct_error"] = test_eval_df["abs_error"] / y_te * 100.0

    bins = [0, 1000, 3000, 7000, 12000, 25000]
    labels = ["$1,000 미만", "$1,000 ~ $3,000", "$3,000 ~ $7,000", "$7,000 ~ $12,000", "$12,000 이상"]
    test_eval_df["price_tier"] = pd.cut(test_eval_df["actual_price"], bins=bins, labels=labels, right=False)

    tier_rows = []
    for tier in labels:
        sub = test_eval_df[test_eval_df["price_tier"] == tier]
        tier_rows.append(
            {
                "실제 가격 구간": tier,
                "표본 수 (건)": int(len(sub)),
                "비중 (%)": round(float(len(sub) / len(test_eval_df) * 100), 1),
                "실제 평균가 ($)": round(float(sub["actual_price"].mean()), 2),
                "예측 평균가 ($)": round(float(sub["pred_price"].mean()), 2),
                "RMSE ($)": round(float(root_mean_squared_error(sub["actual_price"], sub["pred_price"])), 2),
                "MAE ($)": round(float(sub["abs_error"].mean()), 2),
                "MAPE (%)": round(float(sub["pct_error"].mean()), 2),
            }
        )
    tier_df = pd.DataFrame(tier_rows)

    metrics = {
        "train_n": len(X_tr_final),
        "test_n": len(X_te_final),
        "n_features": X_tr_final.shape[1],
        "intercept": float(final_model.intercept_),
        "smearing": smearing_final,
        "train_log_r2": float(r2_score(y_tr_log, tr_log_pred)),
        "train_r2": float(r2_score(y_tr, tr_dollar_pred)),
        "train_rmse": float(root_mean_squared_error(y_tr, tr_dollar_pred)),
        "train_mae": float(mean_absolute_error(y_tr, tr_dollar_pred)),
        "train_mape": float(mean_absolute_percentage_error(y_tr, tr_dollar_pred) * 100),
        "test_log_r2": float(r2_score(y_te_log, te_log_pred)),
        "test_r2": float(r2_score(y_te, te_dollar_pred)),
        "test_rmse": float(root_mean_squared_error(y_te, te_dollar_pred)),
        "test_mae": float(mean_absolute_error(y_te, te_dollar_pred)),
        "test_mape": float(mean_absolute_percentage_error(y_te, te_dollar_pred) * 100),
        "cv_r2": float(np.mean(cv_d_r2)),
        "cv_rmse": float(np.mean(cv_d_rmse)),
        "tol_10": float((test_eval_df["pct_error"] <= 10.0).mean() * 100),
        "tol_15": float((test_eval_df["pct_error"] <= 15.0).mean() * 100),
        "tol_20": float((test_eval_df["pct_error"] <= 20.0).mean() * 100),
    }

    return {
        "comp_df": pd.DataFrame(comp_rows),
        "fitted_basic": fitted_basic,
        "final_model": final_model,
        "feature_cols": list(X_tr_final.columns),
        "coef_df": coef_df,
        "eval_summary_df": eval_summary_df,
        "tier_df": tier_df,
        "metrics": metrics,
        "y_test": y_te,
        "te_dollar_pred": te_dollar_pred,
        "te_log_pred": te_log_pred,
        "te_log_res": y_te_log - te_log_pred,
        "te_pct_error": test_eval_df["pct_error"].values,
    }


# -----------------------------------------------------------------------------
# Sidebar & Data Input
# -----------------------------------------------------------------------------
st.sidebar.title("분석 보고서 단계")
st.sidebar.markdown(
    """
    1. **데이터 개요 및 전처리**
    2. **상관관계 및 다중공선성**
    3. **변수 변환(Log-Log) 검증**
    4. **선형회귀 모델 학습**
    5. **모델 평가 및 잔차 진단**
    6. **실시간 가격 예측기**
    """
)
st.sidebar.divider()
uploaded_file = st.sidebar.file_uploader("diamonds.csv 업로드 (저장소 내 파일 자동 로드)", type=["csv"])

df_raw = load_raw_data(uploaded_file)
if df_raw.empty:
    st.error("`diamonds.csv` 파일을 찾을 수 없습니다. GitHub 저장소 루트에 파일을 추가하거나 좌측 사이드바에서 업로드해 주세요.")
    st.stop()

df_clean, prep_info = preprocess_data(df_raw)
pearson_num, target_corr_df = compute_correlation_and_vif(df_clean)
model_bundle = train_and_evaluate_models(df_clean)

# -----------------------------------------------------------------------------
# Main Header
# -----------------------------------------------------------------------------
st.title("다이아몬드 가격 예측 데이터 분석 및 선형회귀 모델링 보고서")
st.caption("데이터셋: Kaggle Diamonds Dataset | 독립변수: 4C (carat, cut, color, clarity) | 모델: Log-Log + 교호작용 선형회귀")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. 개요 및 전처리",
        "2. 상관관계·VIF 분석",
        "3. 로그 변환 검증",
        "4. 모델 학습 (Train)",
        "5. 모델 평가 (Evaluation)",
        "6. 가격 예측 시뮬레이터",
    ]
)

# -----------------------------------------------------------------------------
# Tab 1: EDA & Preprocessing
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("1. 데이터 규모 및 정제 파이프라인 요약")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("원본 데이터 행 수", f"{prep_info['raw_rows']:,}행")
    c2.metric("중복 행 삭제", f"-{prep_info['dup_count']:,}건", f"잔여 {prep_info['after_dup_rows']:,}행")
    c3.metric("물리 이상치 삭제", f"-{prep_info['outlier_count']:,}건", "치수 0 및 극단 오기입")
    c4.metric("최종 분석 표본", f"{prep_info['final_rows']:,}행", f"잔존율 {prep_info['retention_pct']:.2f}%")

    st.markdown(
        """
        #### 전처리 의사결정 근거
        * **중복 제거 (`146`건)**: 모든 컬럼 값이 완전히 일치하는 중복 관측치를 제거하여 학습 편향 방지.
        * **이상치 일괄 삭제 (`22`건)**:
          * 치수(`x, y, z`) 중 `0`이 포함된 관측치 `19`건 및 극단 오기입(`y=58.9`, `y=31.8`, `z=31.8`) `3`건 식별.
          * 전체 데이터 대비 손실률이 **0.04%**에 불과하며, 통계량 대체 시 `carat`과 `x, y, z` 간의 물리적 비례성이 왜곡되므로 삭제 방식 채택.
        """
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**정제 후 수치형 변수 요약 통계**")
        num_desc = df_clean[["carat", "depth", "table", "x", "y", "z", "price"]].describe().T[
            ["count", "mean", "std", "min", "50%", "max"]
        ]
        st.dataframe(num_desc.round(2), use_container_width=True)

    with col_right:
        st.markdown("**타겟 변수(`price`) 분포: 원본 vs 자연로그 변환**")
        fig1, axes1 = plt.subplots(1, 2, figsize=(8, 3.6), dpi=120)
        axes1[0].hist(df_clean["price"], bins=45, color="#2b5c8f", edgecolor="white")
        axes1[0].set_title(f"Raw Price (Skew: {stats.skew(df_clean['price']):.2f})", fontsize=10)
        axes1[0].set_xlabel("Price (USD)", fontsize=9)
        axes1[0].set_ylabel("Count", fontsize=9)

        log_p = np.log(df_clean["price"])
        axes1[1].hist(log_p, bins=45, color="#2e8b57", edgecolor="white")
        axes1[1].set_title(f"log(Price) (Skew: {stats.skew(log_p):.2f})", fontsize=10)
        axes1[1].set_xlabel("log(Price)", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig1)

# -----------------------------------------------------------------------------
# Tab 2: Correlation & VIF
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("2. 독립변수별 상관관계 및 다중공선성(VIF) 분석")
    st.markdown(
        """
        * **치수 변수(`x, y, z`) 다중공선성**: `carat`과 `x, y, z` 간 피어슨 상관계수가 모두 `0.976` 이상이며, VIF가 `435 ~ 495`로 임계치(`10`)를 크게 초과합니다.
        * **심슨의 역설(Simpson's Paradox)**: `clarity`, `color`, `cut`은 원석 무게(`carat`)와 음의 상관을 띠어 단순 상관계수는 음수로 나타나나, `carat`을 통제한 편상관계수에서는 모두 **양(+)의 상관**으로 전환됩니다.
        * **4C 독립변수 확정**: `carat`, `cut`, `color`, `clarity` 4개 변수만 선택 시 모든 변수의 VIF가 **`1.04 ~ 1.28`** 범위로 다중공선성이 해소됩니다.
        """
    )

    c_left, c_right = st.columns([1.25, 1.0])
    with c_left:
        st.markdown("**타겟(`price`)과의 상관계수 및 VIF 요약표**")
        st.dataframe(target_corr_df, use_container_width=True, hide_index=True)

    with c_right:
        st.markdown("**수치형 독립변수 피어슨 상관계수 히트맵**")
        fig2, ax2 = plt.subplots(figsize=(5.5, 4.3), dpi=120)
        im = ax2.imshow(pearson_num.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax2.set_xticks(range(len(pearson_num.columns)))
        ax2.set_yticks(range(len(pearson_num.columns)))
        ax2.set_xticklabels(pearson_num.columns, fontsize=9)
        ax2.set_yticklabels(pearson_num.columns, fontsize=9)
        for i in range(len(pearson_num)):
            for j in range(len(pearson_num)):
                val = pearson_num.values[i, j]
                ax2.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    color="white" if abs(val) > 0.6 else "black",
                    fontsize=8.5,
                )
        fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
        ax2.set_title("Pearson Correlation Matrix", fontsize=10, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig2)

# -----------------------------------------------------------------------------
# Tab 3: Log-Log Transformation Verification
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("3. 종속변수(`price`) 및 독립변수(`carat`) 로그 변환 검증")
    st.markdown(
        """
        * **원본 `price` 그대로 사용 시 결함**: 테스트셋 기준 `1,021`건(`9.49%`)에서 음수 가격이 예측되며, 고캐럿 구간 오차가 급증하는 이분산성(`r = 0.4135`) 발생.
        * **`log(price)`만 단독 변환 시 결함**: 회귀식이 지수 함수($\\text{price} \\propto e^{\\beta \\cdot \\text{carat}}$)가 되어 `2.0ct` 이상에서 예측값이 기하급수적으로 폭증($R^2 = -379.44$).
        * **`log(price)` + `log(carat)` 동시 변환**: 무게 탄력성($\\text{price} \\propto \\text{carat}^{\\beta}$) 구조를 반영하여 이분산성(`r = -0.0264`)과 음수 예측(`0건`)을 모두 해결.
        """
    )

    st.dataframe(model_bundle["comp_df"], use_container_width=True, hide_index=True)

    sub = df_clean[(df_clean["cut"] == "Ideal") & (df_clean["color"] == "G") & (df_clean["clarity"] == "VS2")]
    c_grid = np.linspace(0.2, 2.5, 180)
    grid_df = pd.DataFrame(
        {
            "carat": c_grid,
            "cut": pd.Categorical(["Ideal"] * len(c_grid), categories=CUT_ORDER, ordered=True),
            "color": pd.Categorical(["G"] * len(c_grid), categories=COLOR_ORDER, ordered=True),
            "clarity": pd.Categorical(["VS2"] * len(c_grid), categories=CLARITY_ORDER, ordered=True),
        }
    )
    g_raw = pd.get_dummies(grid_df, drop_first=True, dtype=float)
    g_log = g_raw.copy()
    g_log["carat"] = np.log(g_log["carat"])

    m_logY_rawC, sm_1 = model_bundle["fitted_basic"][("log(price)", "변환 안 함 (carat)")]
    m_logY_logC, sm_2 = model_bundle["fitted_basic"][("log(price)", "로그 변환 (log_carat)")]
    m_rawY_rawC, _ = model_bundle["fitted_basic"][("원본 price", "변환 안 함 (carat)")]

    fig3, ax3 = plt.subplots(figsize=(9, 4.0), dpi=120)
    ax3.scatter(sub["carat"], sub["price"], alpha=0.35, s=14, color="#666666", label="Actual (Ideal / G / VS2)")
    ax3.plot(c_grid, m_rawY_rawC.predict(g_raw), "g:", lw=1.8, label="Raw price + Raw carat (Linear)")
    ax3.plot(c_grid, np.exp(m_logY_rawC.predict(g_raw)) * sm_1, "r--", lw=1.8, label="log(price) + Raw carat (Exponential Explosion)")
    ax3.plot(c_grid, np.exp(m_logY_logC.predict(g_log)) * sm_2, "b-", lw=2.2, label="log(price) + log(carat) (Power-Law Fit)")
    ax3.set_ylim(0, 24000)
    ax3.set_xlabel("Carat (ct)", fontsize=9.5)
    ax3.set_ylabel("Price (USD)", fontsize=9.5)
    ax3.set_title("Price Curve Comparison by Transformation (Ideal / G / VS2)", fontsize=10.5, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.5)
    ax3.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    st.pyplot(fig3)

# -----------------------------------------------------------------------------
# Tab 4: Model Training (Train Set)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("4. 훈련 데이터 기반 선형회귀 모델 학습 결과")
    m_info = model_bundle["metrics"]

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("훈련 표본 / 피처 수", f"{m_info['train_n']:,}건", f"피처 {m_info['n_features']}개")
    t2.metric("훈련 결정계수 (R²)", f"{m_info['train_r2']:.4f}", f"로그 R²: {m_info['train_log_r2']:.4f}")
    t3.metric("훈련 RMSE / MAE", f"${m_info['train_rmse']:,.2f}", f"MAE: ${m_info['train_mae']:,.2f}")
    t4.metric("절편 / 스미어링 계수", f"{m_info['intercept']:.4f}", f"Smearing: {m_info['smearing']:.6f}")

    st.markdown(
        """
        * **모형 수식**: $\\log(\\text{price}) = \\beta_0 + \\beta_1 \\log(\\text{carat}) + \\sum \\gamma_k D_k + \\sum \\delta_k (\\log(\\text{carat}) \\times D_k)$
        * **기준 등급(Reference Category)**: 연마 `Fair`, 색상 `J`, 투명도 `I1` (각 4C 항목의 최하위 등급 기준)
        * **역변환 보정**: 로그 공간 예측값을 달러(`$`)로 환산할 때 발생하는 기하평균 편향을 제거하기 위해 훈련 잔차 기반 듀안 스미어링(Duan's Smearing) 계수 `1.008632` 적용
        """
    )

    st.markdown("**학습된 회귀계수 상세 (총 35개 피처)**")
    st.dataframe(model_bundle["coef_df"], use_container_width=True, hide_index=True, height=380)

# -----------------------------------------------------------------------------
# Tab 5: Evaluation Stage (Test Set & Cross-Validation)
# -----------------------------------------------------------------------------
with tab5:
    st.subheader("5. 모델 성능 평가(Evaluation) 및 잔차 진단")
    m_info = model_bundle["metrics"]

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("테스트 결정계수 (R²)", f"{m_info['test_r2']:.4f}", f"5-Fold CV R²: {m_info['cv_r2']:.4f}")
    e2.metric("테스트 RMSE", f"${m_info['test_rmse']:,.2f}", f"5-Fold CV RMSE: ${m_info['cv_rmse']:,.2f}")
    e3.metric("테스트 MAE / MAPE", f"${m_info['test_mae']:,.2f}", f"MAPE: {m_info['test_mape']:.2f}%")
    e4.metric("오차율 ±15% 이내 적중률", f"{m_info['tol_15']:.2f}%", f"±10% 이내: {m_info['tol_10']:.2f}%")

    st.markdown("#### ① 데이터 분할 및 5-Fold 교차검증 종합 비교 (과적합 여부 검증)")
    st.dataframe(model_bundle["eval_summary_df"], use_container_width=True, hide_index=True)

    st.markdown("#### ② 테스트 세트 가격 구간별 오차 분해 (`n = 10,755`)")
    st.dataframe(model_bundle["tier_df"], use_container_width=True, hide_index=True)

    st.markdown("#### ③ 테스트 세트 예측 적합도 및 잔차 분포 진단")
    fig4, axes4 = plt.subplots(1, 3, figsize=(15, 4.3), dpi=120)

    # Panel 1: Actual vs Predicted
    axes4[0].scatter(
        model_bundle["y_test"],
        model_bundle["te_dollar_pred"],
        alpha=0.18,
        s=9,
        color="#1f77b4",
        edgecolors="none",
    )
    axes4[0].plot([0, 20000], [0, 20000], "r--", lw=1.4, label="Ideal Fit (y = x)")
    axes4[0].set_xlim(0, 20000)
    axes4[0].set_ylim(0, 22000)
    axes4[0].set_xlabel("Actual Price (USD)", fontsize=9)
    axes4[0].set_ylabel("Predicted Price (USD)", fontsize=9)
    axes4[0].set_title("Actual vs. Predicted Price", fontsize=10, fontweight="bold")
    axes4[0].legend(loc="upper left", fontsize=8.5)
    axes4[0].grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Log Residual Homoscedasticity
    res_std = float(np.std(model_bundle["te_log_res"]))
    axes4[1].scatter(
        model_bundle["te_log_pred"],
        model_bundle["te_log_res"],
        alpha=0.18,
        s=9,
        color="#2ca02c",
        edgecolors="none",
    )
    axes4[1].axhline(0, color="r", linestyle="--", lw=1.4)
    axes4[1].axhline(2 * res_std, color="gray", linestyle=":", lw=1, label="±2 SD Band")
    axes4[1].axhline(-2 * res_std, color="gray", linestyle=":", lw=1)
    axes4[1].set_xlabel("Predicted log(Price)", fontsize=9)
    axes4[1].set_ylabel("Log Residual", fontsize=9)
    axes4[1].set_title("Log-Scale Residual Plot", fontsize=10, fontweight="bold")
    axes4[1].legend(loc="upper right", fontsize=8.5)
    axes4[1].grid(True, linestyle=":", alpha=0.5)

    # Panel 3: Percentage Error Distribution
    pct_err_clipped = np.clip(model_bundle["te_pct_error"], 0, 50)
    axes4[2].hist(pct_err_clipped, bins=40, color="#6a5acd", edgecolor="white")
    axes4[2].axvline(m_info["test_mape"], color="r", linestyle="--", lw=1.4, label=f"MAPE: {m_info['test_mape']:.2f}%")
    axes4[2].set_xlabel("Absolute Percentage Error (%, capped at 50%)", fontsize=9)
    axes4[2].set_ylabel("Test Sample Count", fontsize=9)
    axes4[2].set_title("Percentage Error Distribution", fontsize=10, fontweight="bold")
    axes4[2].legend(loc="upper right", fontsize=8.5)
    axes4[2].grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    st.pyplot(fig4)

# -----------------------------------------------------------------------------
# Tab 6: Interactive Price Predictor
# -----------------------------------------------------------------------------
with tab6:
    st.subheader("6. 4C 기반 다이아몬드 가격 예측 시뮬레이터")
    st.markdown("학습 및 검증이 완료된 **Log-Log 교호작용 선형회귀 모델**을 사용하여 예상 시장 가격(USD)을 산출합니다.")

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    with p_col1:
        in_carat = st.number_input("무게 (Carat)", min_value=0.20, max_value=5.01, value=1.00, step=0.05)
    with p_col2:
        in_cut = st.selectbox("연마 등급 (Cut)", options=CUT_ORDER, index=4)
    with p_col3:
        in_color = st.selectbox("색상 등급 (Color, D가 최고)", options=COLOR_ORDER, index=3)
    with p_col4:
        in_clarity = st.selectbox("투명도 등급 (Clarity, IF가 최고)", options=CLARITY_ORDER, index=3)

    input_df = pd.DataFrame(
        {
            "carat": [in_carat],
            "cut": pd.Categorical([in_cut], categories=CUT_ORDER, ordered=True),
            "color": pd.Categorical([in_color], categories=COLOR_ORDER, ordered=True),
            "clarity": pd.Categorical([in_clarity], categories=CLARITY_ORDER, ordered=True),
        }
    )
    input_X = build_4c_features(input_df, include_interactions=True)[model_bundle["feature_cols"]]

    final_m = model_bundle["final_model"]
    smear_val = model_bundle["smearing"]
    pred_log_val = float(final_m.predict(input_X)[0])
    pred_usd = float(np.exp(pred_log_val) * smear_val)

    similar_df = df_clean[
        (df_clean["cut"] == in_cut)
        & (df_clean["color"] == in_color)
        & (df_clean["clarity"] == in_clarity)
        & (df_clean["carat"].between(in_carat - 0.05, in_carat + 0.05))
    ]

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("선형회귀 예측 가격", f"${pred_usd:,.2f}")
    r2.metric("캐럿당 환산 단가", f"${pred_usd / in_carat:,.2f} / ct")
    if len(similar_df) > 0:
        r3.metric(
            f"유사 조건 실제 중앙값 (n={len(similar_df)})",
            f"${similar_df['price'].median():,.2f}",
            f"평균: ${similar_df['price'].mean():,.2f}",
        )
    else:
        r3.metric("유사 조건 실제 표본", "데이터 없음", "±0.05ct 범위 내 일치 표본 0건")
