"""Simple rule-based recommendations for a predicted salary profile."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import Any


# Product thresholds for messages in the interface, not calculated model metrics.
LOW_PREDICTED_SALARY_RUB = 60_000
HIGH_PREDICTED_SALARY_RUB = 150_000


def _get_profile_value(
    user_profile: Mapping[str, Any], primary_key: str, *aliases: str
) -> Any:
    """Return a profile field using the model column name or a simple alias."""
    for key in (primary_key, *aliases):
        if key in user_profile:
            return user_profile[key]
    return None


def _to_optional_number(value: Any) -> float | None:
    """Convert an optional numeric form value to float."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Ожидалось числовое значение, получено: {value!r}.") from error


def _to_optional_bool(value: Any) -> bool | None:
    """Convert common form representations to a boolean value."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "да", "готов", "готова", "yes", "1"}:
            return True
        if normalized in {"false", "нет", "не готов", "не готова", "no", "0"}:
            return False
    raise ValueError(f"Ожидалось логическое значение, получено: {value!r}.")


def generate_recommendations(
    user_profile: Mapping[str, Any], predicted_salary: Real
) -> list[str]:
    """Generate cautious recommendations using transparent fixed rules.

    Expected Russian profile keys follow the trained model:
    `Опыт работы (месяц)`, `Город`, `Готовность к переезду`,
    `Готовность к командировкам`, and `Ищет работу на должность:`.
    """
    if not isinstance(user_profile, Mapping):
        raise TypeError("Профиль пользователя должен быть словарем с признаками.")
    if isinstance(predicted_salary, bool) or not isinstance(predicted_salary, Real):
        raise ValueError("Прогноз зарплаты должен быть числом в рублях.")

    experience_months = _to_optional_number(
        _get_profile_value(
            user_profile, "Опыт работы (месяц)", "experience_months"
        )
    )
    city = str(_get_profile_value(user_profile, "Город", "city") or "").strip()
    ready_to_move = _to_optional_bool(
        _get_profile_value(
            user_profile, "Готовность к переезду", "ready_to_move"
        )
    )
    ready_for_business_trips = _to_optional_bool(
        _get_profile_value(
            user_profile,
            "Готовность к командировкам",
            "ready_for_business_trips",
        )
    )
    job_title = str(
        _get_profile_value(
            user_profile, "Ищет работу на должность:", "job_title"
        )
        or ""
    ).lower()

    recommendations: list[str] = []

    if experience_months is not None and experience_months < 12:
        recommendations.append(
            "При опыте менее года стоит рассмотреть junior-позиции и развивать "
            "Python, SQL и Git: это может помочь укрепить стартовый профиль."
        )

    if city and city not in {"Москва", "Санкт-Петербург"}:
        recommendations.append(
            "Стоит рассмотреть удаленный формат работы или вакансии крупных "
            "городов. Это может расширить выбор вакансий, но не является "
            "гарантией роста зарплаты."
        )

    if ready_to_move is False and ready_for_business_trips is False:
        recommendations.append(
            "Отсутствие готовности к переезду и командировкам может сужать "
            "доступный рынок вакансий; стоит учитывать это при поиске работы."
        )

    data_role_terms = (
        "data analyst",
        "analyst",
        "data scientist",
        "machine learning",
        "аналитик данных",
        "аналитик",
        "специалист по машинному обучению",
    )
    if any(term in job_title for term in data_role_terms):
        recommendations.append(
            "Для выбранной роли в данных может помочь развитие SQL, Python, "
            "статистики, машинного обучения и визуализации данных."
        )

    if predicted_salary < LOW_PREDICTED_SALARY_RUB:
        recommendations.append(
            "При текущей оценке модели стоит усилить портфолио, учебные или "
            "практические проекты и GitHub: это может помочь лучше показать "
            "навыки работодателю."
        )
    elif predicted_salary >= HIGH_PREDICTED_SALARY_RUB:
        recommendations.append(
            "При высокой оценке модели стоит подтверждать заявленный уровень "
            "проектами, результатами работы и релевантным опытом."
        )

    recommendations.append(
        "Прогноз и рекомендации основаны на правилах и модели проекта; "
        "они не являются гарантией роста зарплаты."
    )
    return recommendations


if __name__ == "__main__":
    user_profile = {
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
    predicted_salary = 108911.34
    recommendations = generate_recommendations(user_profile, predicted_salary)
    print("Карьерные рекомендации:")
    for i, recommendation in enumerate(recommendations, 1):
        print(f"{i}. {recommendation}")
