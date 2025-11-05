"""
CNT 모르타르 균열 예측(조짐 검출)용 머신러닝 코드
--------------------------------------------------
가설: "부서지면(균열 발생) 전기전도도(저항)에는 그 전에 조짐이 나타난다."

아이디어
 1) 하나의 시편(sample_id)에서 시간에 따라 측정된 전기/역학 데이터가 있다.
 2) 아직 crack_state == 0 인 시점 중에서,
    가까운 미래(예: horizon_steps 안) 안에 crack_state == 1 이 되는지 여부를 예측하는 이진 분류 문제로 바꾼다.
 3) 전기 신호(deltaR_over_R0, 그 변화율 등)를 입력으로 넣고,
    "곧 균열이 날 것(1) vs 아직 멀다(0)" 를 맞추는 모델을 학습한다.
 4) 랜덤포레스트 같은 간단한 모델로 먼저 검증하고,
    정확도/ROC-AUC가 의미 있게 높게 나오면
    "전기 신호만으로도 사전 조짐을 포착할 수 있다" 는 증거로 볼 수 있다.

파일 사용법
  - 같은 폴더에 synthetic_cnt_mortar_crack_piezoresistive_dataset.csv 가 있다고 가정.
  - 터미널에서:
      python cnt_mortar_crack_early_warning_ml.py
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)


# -----------------------------------------------------------
# 1. 데이터 로드 및 기본 정렬
# -----------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """CSV 데이터 로드 + sample_id, time_s 기준 정렬"""
    df = pd.read_csv(path)
    df = df.sort_values(["sample_id", "time_s"]).reset_index(drop=True)
    return df


# -----------------------------------------------------------
# 2. "곧 균열이 날 것인가" 라벨 생성
# -----------------------------------------------------------

def build_future_crack_label(df: pd.DataFrame, horizon_steps: int = 10) -> pd.DataFrame:
    """각 시점에서 horizon_steps 이내에 균열이 발생하는지 여부를 future_crack 라벨로 만든다.

    - crack_state == 0 인 시점만 남긴다 (진짜로 "부서지기 전" 상태만 학습).
    - 미래에 crack_state == 1 이 있으면 future_crack = 1, 아니면 0.
    """
    df = df.copy()
    df["future_crack"] = 0

    for sid, grp in df.groupby("sample_id"):
        crack_arr = grp["crack_state"].to_numpy()
        future = np.zeros_like(crack_arr)

        # i번째 시점에서 앞으로 horizon_steps 안에 crack_state == 1 이 있으면 1
        for i in range(len(crack_arr)):
            start = i + 1
            end = min(len(crack_arr), i + 1 + horizon_steps)
            if start < end and crack_arr[start:end].max() == 1:
                future[i] = 1

        df.loc[grp.index, "future_crack"] = future

    # 진짜로 "균열 전" 데이터만 사용
    pre_mask = df["crack_state"] == 0
    df_model = df[pre_mask].reset_index(drop=True)
    return df_model


# -----------------------------------------------------------
# 3. 특징량(Feature) 구성
# -----------------------------------------------------------

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """전기신호의 변화 패턴을 반영하는 특징량을 추가한다.

    - deltaR_over_R0 : 상대 저항 변화
    - d_deltaR       : 시퀀스 차분 (1-step 차분)
    - ma_deltaR      : 이동평균 (window=5)
    - 그 외: current_mA, strain_microstrain, stress_MPa, CNT_wt_pct, w_c_ratio
    """
    df = df.copy()

    # sample_id 별로 시간축 따라 차분/이동평균 계산
    df["d_deltaR"] = (
        df.groupby("sample_id")["deltaR_over_R0"].diff().fillna(0.0)
    )

    ma = (
        df.groupby("sample_id")["deltaR_over_R0"]
        .rolling(window=5, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["ma_deltaR"] = ma

    return df


def get_feature_matrix(df: pd.DataFrame):
    """모델 입력 X, 타겟 y, 사용한 feature 이름을 반환"""
    feature_cols = [
        "deltaR_over_R0",
        "d_deltaR",
        "ma_deltaR",
        "current_mA",
        "strain_microstrain",
        "stress_MPa",
        "CNT_wt_pct",
        "w_c_ratio",
    ]

    X = df[feature_cols].to_numpy(dtype=float)
    y = df["future_crack"].to_numpy(dtype=int)
    return X, y, feature_cols


# -----------------------------------------------------------
# 4. sample_id 기준 Train/Test 분리 (데이터 누수 방지)
# -----------------------------------------------------------

def split_by_sample(X, y, df_model: pd.DataFrame, test_size: float = 0.33):
    """시편 단위로 train/test를 나누어서 시간적/공간적 누수 방지"""
    sample_ids = df_model["sample_id"].unique()
    train_ids, test_ids = train_test_split(
        sample_ids, test_size=test_size, random_state=42
    )

    train_mask = df_model["sample_id"].isin(train_ids)
    test_mask = df_model["sample_id"].isin(test_ids)

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    return X_train, X_test, y_train, y_test, train_ids, test_ids


# -----------------------------------------------------------
# 5. 모델 학습 & 평가
# -----------------------------------------------------------

def train_model(X_train, y_train) -> RandomForestClassifier:
    """랜덤포레스트로 조짐 탐지 모델 학습"""
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, feature_cols):
    """테스트셋 성능과 feature importance 출력"""
    if X_test.shape[0] == 0:
        print("[경고] 테스트 데이터가 없습니다. sample_id 분할을 확인하세요.")
        return

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")

    try:
        auc = roc_auc_score(y_test, y_prob)
        print(f"ROC-AUC: {auc:.3f}")
    except ValueError:
        print("ROC-AUC 계산 실패 (양/음 클래스가 한쪽만 있는 경우일 수 있습니다.)")

    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred))

    # Feature importance
    importances = model.feature_importances_
    print("\nFeature importances:")
    for name, imp in sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True):
        print(f"  {name:20s}: {imp:.3f}")


# -----------------------------------------------------------
# 6. 여러 시간 지평(horizon)에 대해 실험해보기
# -----------------------------------------------------------

def run_experiment(
    csv_path: str = "synthetic_cnt_mortar_crack_piezoresistive_dataset.csv",
    horizon_list = (5, 10, 20),
):
    """여러 horizon_steps에 대해 조짐 탐지가 가능한지 반복 실험"""
    base_df = load_data(csv_path)

    for horizon in horizon_list:
        print("\n" + "=" * 60)
        print(f"HORIZON_STEPS = {horizon} 일 때 결과 (곧 균열 예측)")
        print("=" * 60)

        df_model = build_future_crack_label(base_df, horizon_steps=horizon)
        df_model = add_features(df_model)

        X, y, feature_cols = get_feature_matrix(df_model)
        X_train, X_test, y_train, y_test, train_ids, test_ids = split_by_sample(
            X, y, df_model, test_size=0.34
        )

        print(f"Train sample_ids: {list(train_ids)}")
        print(f"Test  sample_ids: {list(test_ids)}")

        model = train_model(X_train, y_train)
        evaluate_model(model, X_test, y_test, feature_cols)


# -----------------------------------------------------------
# 7. 메인 실행부
# -----------------------------------------------------------

if __name__ == "__main__":
    run_experiment()
