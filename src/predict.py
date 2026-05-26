"""Load the trained pipeline and estimate a salary from one user profile."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import joblib
import pandas as pd

from config import MODEL_PATH


FEATURE_COLUMNS = [
    "Возраст",
    "Опыт работы (месяц)",
    "Образование",
    "Пол",
    "Город",
    "Готовность к переезду",
    "Готовность к командировкам",
    "Занятость",
    "График",
    "Ищет работу на должность:",
]
CATEGORICAL_COLUMNS = [
    "Образование",
    "Пол",
    "Город",
    "Готовность к переезду",
    "Готовность к командировкам",
    "Занятость",
    "График",
]


def load_model() -> Any:
    """Load the trained salary pipeline or raise an understandable error."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Модель не найдена. Сначала запустите обучение: "
            f"src/train_model.py. Ожидаемый файл: {MODEL_PATH}"
        )
    try:
        return joblib.load(MODEL_PATH)
    except Exception as error:
        raise RuntimeError(
            f"Не удалось загрузить модель из файла {MODEL_PATH}: {error}"
        ) from error


def profile_to_dataframe(user_profile: Mapping[str, Any]) -> pd.DataFrame:
    """Convert one profile dictionary to the exact model input structure."""
    if not isinstance(user_profile, Mapping):
        raise TypeError("Профиль пользователя должен быть словарем с признаками.")

    missing_columns = [
        column for column in FEATURE_COLUMNS if column not in user_profile
    ]
    if missing_columns:
        raise ValueError(
            "В профиле отсутствуют обязательные признаки: "
            f"{missing_columns}."
        )

    profile_frame = pd.DataFrame(
        [{column: user_profile[column] for column in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )
    profile_frame[CATEGORICAL_COLUMNS] = profile_frame[CATEGORICAL_COLUMNS].astype(
        "object"
    )
    profile_frame["Ищет работу на должность:"] = profile_frame[
        "Ищет работу на должность:"
    ].fillna("").astype("object")
    return profile_frame


def predict_salary(user_profile: Mapping[str, Any]) -> float:
    """Return the model's estimated salary in rubles for one user profile."""
    model = load_model()
    profile_frame = profile_to_dataframe(user_profile)
    prediction = model.predict(profile_frame)
    return float(prediction[0])


def main() -> None:
    """Run a simple example profile for local verification."""
    example_profile = {
        "Ищет работу на должность:": "Data Analyst",
        "Возраст": 25,
        "Опыт работы (месяц)": 24,
        "Образование": "высшее",
        "Пол": "М",
        "Город": "Москва",
        "Готовность к переезду": True,
        "Готовность к командировкам": True,
        "Занятость": "полная занятость",
        "График": "полный день",
    }

    try:
        predicted_salary = predict_salary(example_profile)
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as error:
        print(f"Ошибка прогноза: {error}")
        raise SystemExit(1) from error

    print("Пример профиля: Data Analyst, 25 лет, опыт 24 месяца, город Москва")
    print(f"Оценка зарплаты моделью: {predicted_salary:,.2f} руб.".replace(",", " "))
    print("Оценка модели не является гарантией фактической зарплаты.")


if __name__ == "__main__":
    main()
