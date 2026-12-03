"""건물의 난방 및 냉방 부하를 예측하는 터미널 프로그램."""

from math import isclose, isfinite
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


APP_DIR = Path(__file__).resolve().parent
HEATING_MODEL_PATH = APP_DIR / "models" / "난방_model.joblib"
COOLING_MODEL_PATH = APP_DIR / "models" / "냉방_model.joblib"
DATA_PATH = APP_DIR / "data" / "ENB2012_data.xlsx"
EXPECTED_FEATURES = [f"X{number}" for number in range(1, 9)]
HEATING_TARGET_COLUMN = "Y1"

# 변수 이름과 설명은 UCI Energy Efficiency 데이터셋의 변수 설명을 따른다.
# 원본 문서의 Units 항목이 비어 있어 단위를 임의로 표시하지 않는다.
FEATURE_INFO = {
    "X1": ("상대적 컴팩트성 (Relative Compactness)", "데이터셋 문서에 단위 미표기"),
    "X2": ("표면적 (Surface Area)", "데이터셋 문서에 단위 미표기"),
    "X3": ("벽 면적 (Wall Area)", "데이터셋 문서에 단위 미표기"),
    "X4": ("지붕 면적 (Roof Area)", "데이터셋 문서에 단위 미표기"),
    "X5": ("전체 높이 (Overall Height)", "데이터셋 문서에 단위 미표기"),
    "X6": ("건물 방향 (Orientation)", "데이터셋 문서에 단위 미표기"),
    "X7": ("창 면적 (Glazing Area)", "데이터셋 문서에 단위 미표기"),
    "X8": ("창 면적 분포 (Glazing Area Distribution)", "데이터셋 문서에 단위 미표기"),
}


def load_resources():
    """난방 모델과 원본 데이터에서 입력 순서 및 허용값을 가져온다."""
    if not HEATING_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"난방 예측 모델 파일을 찾을 수 없습니다: {HEATING_MODEL_PATH}"
        )
    model = joblib.load(HEATING_MODEL_PATH)
    feature_order = getattr(model, "feature_names_in_", None)
    if feature_order is None:
        raise ValueError("모델에서 학습 입력 변수 이름을 확인할 수 없습니다.")
    feature_order = list(feature_order)
    if feature_order != EXPECTED_FEATURES:
        raise ValueError(
            "모델의 입력 변수 순서가 예상과 다릅니다. "
            f"예상: {EXPECTED_FEATURES}, 실제: {feature_order}"
        )
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"입력값 확인용 데이터 파일을 찾을 수 없습니다: {DATA_PATH}")

    data = pd.read_excel(DATA_PATH)
    required_columns = feature_order + [HEATING_TARGET_COLUMN]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"데이터 파일에 필요한 열이 없습니다: {missing_columns}")

    # 학습 스크립트와 동일하게 중복 행을 제거하고 정답 결측 행을 제외한다.
    data = data[required_columns].drop_duplicates()
    data = data.dropna(subset=[HEATING_TARGET_COLUMN])
    if data.empty:
        raise ValueError("입력값 확인에 사용할 데이터 행이 없습니다.")

    # 학습 스크립트와 같은 분할을 재현해 학습 조합인지 확인한다.
    x_train, _ = train_test_split(
        data[feature_order],
        test_size=0.2,
        random_state=42,
    )
    allowed_values = {
        feature: sorted(data[feature].dropna().unique().tolist())
        for feature in feature_order
    }
    training_combinations = {
        tuple(row)
        for row in x_train[feature_order].itertuples(index=False, name=None)
    }
    return model, feature_order, allowed_values, training_combinations


def load_cooling_model(feature_order):
    """기존 냉방 모델을 불러오고 학습 입력 순서가 같은지 확인한다."""
    if not COOLING_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"냉방 예측 모델 파일을 찾을 수 없습니다: {COOLING_MODEL_PATH}"
        )

    model = joblib.load(COOLING_MODEL_PATH)
    model_feature_order = getattr(model, "feature_names_in_", None)
    if model_feature_order is None:
        raise ValueError("냉방 모델에서 학습 입력 변수 이름을 확인할 수 없습니다.")
    if list(model_feature_order) != feature_order:
        raise ValueError(
            "냉방 모델의 입력 변수 순서가 난방 모델과 다릅니다. "
            f"난방 모델: {feature_order}, 냉방 모델: {list(model_feature_order)}"
        )
    return model


def show_feature_guide(feature_order, allowed_values):
    """변수의 뜻, 단위 안내, 데이터에서 관찰한 입력값을 출력한다."""
    print("\n건물 설계 정보를 입력해 주세요.")
    print("아래 값은 원본 데이터셋에서 실제로 관찰된 입력값입니다.")
    for feature in feature_order:
        meaning, unit_note = FEATURE_INFO[feature]
        values = allowed_values[feature]
        print(
            f"  {feature}: {meaning}; {unit_note}; "
            f"범위 {min(values)} ~ {max(values)}; "
            f"가능한 값 {values}"
        )
    print("참고: 조합 자체가 학습 데이터에 없으면 예측 전에 경고합니다.")


def read_feature_value(feature, allowed_values):
    """숫자이며 데이터셋에서 관찰된 값일 때까지 해당 변수 입력을 반복한다."""
    allowed = allowed_values[feature]
    allowed_text = ", ".join(str(value) for value in allowed)

    while True:
        raw_value = input(f"{feature} 입력: ").strip()
        try:
            value = float(raw_value)
        except ValueError:
            print("오류: 숫자로 입력해 주세요.")
            continue

        if not isfinite(value):
            print("오류: 유한한 숫자만 입력할 수 있습니다.")
            continue

        matching_value = next(
            (
                known_value
                for known_value in allowed
                if isclose(value, float(known_value), rel_tol=0.0, abs_tol=1e-8)
            ),
            None,
        )
        if matching_value is None:
            print(
                f"오류: {feature}에 허용된 값이 아닙니다. "
                f"가능한 값: {allowed_text}"
            )
            continue
        return matching_value


def collect_building_input(feature_order, allowed_values):
    """모델에서 확인한 열 순서대로 사용자 입력을 모은다."""
    values = {}
    for feature in feature_order:
        meaning, _ = FEATURE_INFO[feature]
        print(f"\n{feature} - {meaning}")
        values[feature] = read_feature_value(feature, allowed_values)
    return values


def create_input_frame(feature_order, input_values):
    """사용자 입력을 모델이 학습한 열 이름과 순서의 DataFrame으로 만든다."""
    return pd.DataFrame(
        [[input_values[feature] for feature in feature_order]],
        columns=feature_order,
    )


def predict_heating_load(model, feature_order, input_values):
    """학습 때와 동일한 열 이름과 순서로 난방 부하를 예측한다."""
    input_frame = create_input_frame(feature_order, input_values)
    return float(model.predict(input_frame)[0])


def predict_cooling_load(model, feature_order, input_values):
    """학습 때와 동일한 열 이름과 순서로 냉방 부하를 예측한다."""
    input_frame = create_input_frame(feature_order, input_values)
    return float(model.predict(input_frame)[0])


def warn_if_unseen_combination(input_values, feature_order, training_combinations):
    """입력한 설계 조합이 학습 데이터에 없으면 사용자에게 경고한다."""
    combination = tuple(input_values[feature] for feature in feature_order)
    if combination not in training_combinations:
        print(
            "\n경고: 이 설계 조합은 모델 학습 데이터에서 관찰되지 않았습니다. "
            "예측 결과의 신뢰도가 낮을 수 있습니다."
        )


def run_heating_prediction(model, feature_order, allowed_values, training_combinations):
    """입력을 확인하고 학습 조합 여부를 알린 뒤 난방 부하를 예측한다."""
    input_values = collect_building_input(feature_order, allowed_values)
    warn_if_unseen_combination(input_values, feature_order, training_combinations)
    prediction = predict_heating_load(model, feature_order, input_values)
    print(f"\n예상 난방 부하: {prediction:.2f}")
    print("의미: 입력한 건물 설계 정보에 대해 모델이 예측한 난방 부하입니다.")
    print("참고: 원본 데이터셋 문서에 부하 단위가 기재되어 있지 않습니다.")


def run_cooling_prediction(model, feature_order, allowed_values, training_combinations):
    """입력을 확인하고 학습 조합 여부를 알린 뒤 냉방 부하를 예측한다."""
    input_values = collect_building_input(feature_order, allowed_values)
    warn_if_unseen_combination(input_values, feature_order, training_combinations)
    prediction = predict_cooling_load(model, feature_order, input_values)
    print(f"\n예상 냉방 부하: {prediction:.2f}")
    print("의미: 입력한 건물 설계 정보에 대해 모델이 예측한 냉방 부하입니다.")
    print("참고: 원본 데이터셋 문서에 부하 단위가 기재되어 있지 않습니다.")


def describe_lower_load(load_name, load_a, load_b):
    """두 설계안 중 각 부하가 더 낮은 쪽을 설명한다."""
    if isclose(load_a, load_b, rel_tol=1e-9, abs_tol=1e-9):
        print(f"{load_name}: 설계안 A와 설계안 B가 동등합니다.")
    elif load_a < load_b:
        print(f"{load_name}: 설계안 A의 부하가 더 낮습니다.")
    else:
        print(f"{load_name}: 설계안 B의 부하가 더 낮습니다.")


def run_design_comparison(
    heating_model,
    cooling_model,
    feature_order,
    allowed_values,
    training_combinations,
):
    """두 설계안의 난방/냉방 부하와 단순 합계를 비교한다."""
    print("\n===== 설계안 A 입력 =====")
    design_a = collect_building_input(feature_order, allowed_values)
    print("\n===== 설계안 B 입력 =====")
    design_b = collect_building_input(feature_order, allowed_values)

    warn_if_unseen_combination(design_a, feature_order, training_combinations)
    warn_if_unseen_combination(design_b, feature_order, training_combinations)

    heating_a = predict_heating_load(heating_model, feature_order, design_a)
    cooling_a = predict_cooling_load(cooling_model, feature_order, design_a)
    heating_b = predict_heating_load(heating_model, feature_order, design_b)
    cooling_b = predict_cooling_load(cooling_model, feature_order, design_b)
    total_a = heating_a + cooling_a
    total_b = heating_b + cooling_b

    # 합산 부하는 난방/냉방 예측값을 더한 비교 지표로만 사용한다.
    print("\n===== 설계안별 부하 비교 =====")
    print(f"{'부하 항목':<14}{'설계안 A':>14}{'설계안 B':>14}")
    print("-" * 42)
    print(f"{'난방 부하':<14}{heating_a:>14.2f}{heating_b:>14.2f}")
    print(f"{'냉방 부하':<14}{cooling_a:>14.2f}{cooling_b:>14.2f}")
    print(f"{'합산 부하':<14}{total_a:>14.2f}{total_b:>14.2f}")

    print("\n===== 비교 결과 =====")
    describe_lower_load("난방 부하", heating_a, heating_b)
    describe_lower_load("냉방 부하", cooling_a, cooling_b)
    if isclose(total_a, total_b, rel_tol=1e-9, abs_tol=1e-9):
        print("합산 부하 기준: 설계안 A와 설계안 B가 동등합니다.")
    elif total_a < total_b:
        print("합산 부하 기준: 설계안 A의 부하가 더 낮습니다.")
    else:
        print("합산 부하 기준: 설계안 B의 부하가 더 낮습니다.")

    if total_a == 0:
        print("설계안 A의 합산 부하가 0이므로 감소율을 계산할 수 없습니다.")
    else:
        change_rate = (total_a - total_b) / total_a * 100
        if isclose(total_a, total_b, rel_tol=1e-9, abs_tol=1e-9):
            print("설계안 B의 합산 부하 변화율: 0.00% (변화 없음)")
        elif change_rate > 0:
            print(f"설계안 B의 합산 부하 변화율: +{change_rate:.2f}% (부하 감소)")
        else:
            print(f"설계안 B의 합산 부하 변화율: {change_rate:.2f}% (부하 증가)")

    print(
        "주의: 합산 부하는 난방/냉방 부하의 단순 비교 지표입니다. "
        "실제 에너지 소비량이나 전기요금을 의미하지 않습니다."
    )


def main():
    """메뉴를 표시하고 사용자가 선택한 기능을 실행한다."""
    heating_model, feature_order, allowed_values, training_combinations = load_resources()
    cooling_model = load_cooling_model(feature_order)
    show_feature_guide(feature_order, allowed_values)

    while True:
        print("\n===== 건물 냉난방 부하 예측 시스템 =====")
        print("1. 난방 부하 예측")
        print("2. 냉방 부하 예측")
        print("3. 건물 설계별 에너지 효율 비교")
        print("0. 프로그램 종료")
        choice = input("메뉴를 선택하세요: ").strip()

        if choice == "1":
            run_heating_prediction(
                heating_model,
                feature_order,
                allowed_values,
                training_combinations,
            )
        elif choice == "2":
            run_cooling_prediction(
                cooling_model,
                feature_order,
                allowed_values,
                training_combinations,
            )
        elif choice == "3":
            run_design_comparison(
                heating_model,
                cooling_model,
                feature_order,
                allowed_values,
                training_combinations,
            )
        elif choice == "0":
            print("프로그램을 종료합니다.")
            break
        else:
            print("오류: 1, 2, 3 또는 0을 입력해 주세요.")


if __name__ == "__main__":
    main()
