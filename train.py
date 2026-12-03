"""건물 냉난방 부하 예측 모델을 학습하고 평가하는 스크립트."""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "ENB2012_data.xlsx"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"

FEATURE_COLUMNS = [f"X{i}" for i in range(1, 9)]
TARGET_COLUMNS = {"난방": "Y1", "냉방": "Y2"}
MODEL_FILE_NAMES = {"난방": "heating", "냉방": "cooling"}
RANDOM_STATE = 42


def create_model_candidates():
    """비교할 네 가지 회귀 모델과 탐색할 하이퍼파라미터를 반환한다."""
    return {
        "LinearRegression": (
            LinearRegression(),
            {"model__fit_intercept": [True, False]},
        ),
        "DecisionTreeRegressor": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                "model__max_depth": [None, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
            },
        ),
        "RandomForestRegressor": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 10],
                "model__min_samples_leaf": [1, 2],
            },
        ),
        "GradientBoostingRegressor": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }


def create_pipeline(regressor):
    """결측치 대체기를 모델과 묶어 학습 데이터에서만 대체값을 계산한다."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("model", regressor),
        ]
    )


def main():
    # 결과물 저장 폴더를 자동으로 준비한다.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

    # 엑셀 데이터를 불러오고 필요한 열이 모두 있는지 확인한다.
    data = pd.read_excel(DATA_PATH)
    required_columns = FEATURE_COLUMNS + list(TARGET_COLUMNS.values())
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"데이터에 필요한 열이 없습니다: {missing_columns}")

    data = data[required_columns].copy()
    for column in required_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    print(f"원본 데이터 크기: {data.shape[0]}행 x {data.shape[1]}열")
    print("\n열별 결측치 개수:")
    print(data.isna().sum().to_string())
    print(f"\n중복 행 개수: {data.duplicated().sum()}")
    print("\n기초 통계량:")
    print(data.describe().to_string())

    # 완전히 같은 행은 제거하고, 정답(Y1/Y2)이 없는 행은 학습에서 제외한다.
    data = data.drop_duplicates()
    target_columns = list(TARGET_COLUMNS.values())
    missing_target_rows = data[target_columns].isna().any(axis=1)
    if missing_target_rows.any():
        print(f"\n정답값 결측으로 제외한 행: {missing_target_rows.sum()}개")
        data = data.loc[~missing_target_rows].copy()
    if data.empty:
        raise ValueError("전처리 후 학습에 사용할 데이터가 없습니다.")

    x = data[FEATURE_COLUMNS]
    # 테스트 데이터는 분할 후 최종 평가에만 사용한다.
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        data[target_columns],
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = create_model_candidates()
    cv_rows = []
    final_rows = []
    actual_and_predicted = {}

    # 난방과 냉방은 각각 교차검증으로 모델을 고르고 별도로 튜닝한다.
    for target_name, target_column in TARGET_COLUMNS.items():
        y_train_target = y_train[target_column]
        y_test_target = y_test[target_column]
        scores_by_model = {}

        print(f"\n===== {target_name} 부하 모델 비교 (학습 데이터 5-fold) =====")
        for model_name, (regressor, _) in candidates.items():
            pipeline = create_pipeline(regressor)
            fold_scores = cross_val_score(
                pipeline,
                x_train,
                y_train_target,
                cv=cv,
                scoring="r2",
                n_jobs=-1,
            )
            mean_score = float(np.mean(fold_scores))
            std_score = float(np.std(fold_scores, ddof=1))
            scores_by_model[model_name] = mean_score
            cv_rows.append(
                {
                    "target": target_name,
                    "model": model_name,
                    "cv_r2_mean": mean_score,
                    "cv_r2_std": std_score,
                }
            )
            print(f"{model_name}: R2 {mean_score:.4f} (표준편차 {std_score:.4f})")

        # 테스트 점수는 모델 선택에 사용하지 않는다.
        selected_model_name = max(scores_by_model, key=scores_by_model.get)
        selected_regressor, parameter_grid = candidates[selected_model_name]
        print(f"선정 모델: {selected_model_name}")

        search = GridSearchCV(
            estimator=create_pipeline(selected_regressor),
            param_grid=parameter_grid,
            scoring="r2",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(x_train, y_train_target)
        predictions = search.predict(x_test)

        test_r2 = r2_score(y_test_target, predictions)
        test_mae = mean_absolute_error(y_test_target, predictions)
        test_rmse = float(np.sqrt(mean_squared_error(y_test_target, predictions)))

        print(f"최적 하이퍼파라미터: {search.best_params_}")
        print(
            f"최종 테스트 결과: R2={test_r2:.4f}, "
            f"MAE={test_mae:.4f}, RMSE={test_rmse:.4f}"
        )
        if test_r2 < 0.80:
            print("주의: 테스트 R2 목표(0.80)에 도달하지 못했습니다.")
        else:
            print("테스트 R2 목표(0.80 이상)를 달성했습니다.")

        # GridSearchCV의 best_estimator_는 전체 학습 데이터로 재학습된 모델이다.
        model_path = MODELS_DIR / f"{MODEL_FILE_NAMES[target_name]}_model.joblib"
        joblib.dump(search.best_estimator_, model_path)
        final_rows.append(
            {
                "target": target_name,
                "selected_model": selected_model_name,
                "selection_cv_r2_mean": scores_by_model[selected_model_name],
                "tuned_cv_r2_mean": search.best_score_,
                "test_r2": test_r2,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
                "best_params": str(search.best_params_),
            }
        )
        actual_and_predicted[target_name] = (y_test_target, predictions)

    # 교차검증 비교 결과와 최종 테스트 성능을 각각 CSV로 남긴다.
    cv_results = pd.DataFrame(cv_rows)
    final_results = pd.DataFrame(final_rows)
    cv_results.to_csv(RESULTS_DIR / "model_cv_scores.csv", index=False)
    final_results.to_csv(RESULTS_DIR / "final_test_results.csv", index=False)

    # 모델별 평균 교차검증 R2 비교 그래프를 저장한다.
    pivot_scores = cv_results.pivot(
        index="model", columns="target", values="cv_r2_mean"
    )
    pivot_scores = pivot_scores.rename(columns={"난방": "Heating", "냉방": "Cooling"})
    axis = pivot_scores.plot(kind="bar", figsize=(10, 6), rot=20)
    axis.set_title("5-fold Cross-validation R2 by Model")
    axis.set_xlabel("Model")
    axis.set_ylabel("Mean R2")
    axis.legend(title="Target")
    axis.grid(axis="y", alpha=0.3)
    axis.figure.tight_layout()
    axis.figure.savefig(RESULTS_DIR / "model_cv_comparison.png", dpi=150)
    plt.close(axis.figure)

    # 난방/냉방 테스트 실제값과 예측값을 같은 그림에 비교한다.
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, target_name in zip(axes, TARGET_COLUMNS):
        actual, predicted = actual_and_predicted[target_name]
        axis.scatter(actual, predicted, alpha=0.7)
        lower = min(float(actual.min()), float(predicted.min()))
        upper = max(float(actual.max()), float(predicted.max()))
        axis.plot([lower, upper], [lower, upper], "r--", label="Ideal prediction")
        axis.set_title(f"{target_name} load: actual vs predicted")
        axis.set_xlabel("Actual")
        axis.set_ylabel("Predicted")
        axis.legend()
        axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(figure)

    print(f"\n교차검증 결과: {RESULTS_DIR / 'model_cv_scores.csv'}")
    print(f"최종 테스트 결과: {RESULTS_DIR / 'final_test_results.csv'}")
    print(f"모델 파일: {MODELS_DIR}")
    print(f"그래프 파일: {RESULTS_DIR}")


if __name__ == "__main__":
    main()