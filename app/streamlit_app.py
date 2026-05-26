"""Streamlit interface for the AI Salary & Career Advisor project."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import MODEL_PATH, REPORTS_DIR
from predict import load_model, profile_to_dataframe
from recommendations import generate_recommendations


METRICS_PATH = REPORTS_DIR / "model_metrics.csv"


@st.cache_resource
def get_model() -> Any:
    """Load the trained pipeline once per Streamlit session."""
    return load_model()


@st.cache_data
def get_best_model_mae() -> float | None:
    """Return the lowest calculated test MAE if the metrics report exists."""
    if not METRICS_PATH.exists():
        return None
    metrics = pd.read_csv(METRICS_PATH, encoding="utf-8-sig")
    if "MAE" not in metrics.columns or metrics.empty:
        return None
    mae = float(metrics["MAE"].min())
    return mae if math.isfinite(mae) else None


def format_rubles(amount: float) -> str:
    """Format rubles for a compact user-facing output."""
    return f"{amount:,.0f}".replace(",", " ") + " руб."


def render_about_project() -> None:
    """Render factual project information for a beginner-friendly defense."""
    st.subheader("О проекте")
    st.markdown(
        """
**Данные.** Основной источник - резюме HeadHunter из файла
`data/raw/dst-3.0_16_1_hh_database.csv`. Для перевода желаемой зарплаты
в рубли использован файл `data/raw/ExchangeRates.csv`.

**Задача.** Решается задача регрессии: модель оценивает желаемую зарплату
кандидата в рублях по признакам резюме.

**Сравненные модели.** `DummyRegressor` как базовый ориентир, `Ridge`,
`RandomForestRegressor` и `GradientBoostingRegressor`.

**Метрики.** Для сравнения используются `MAE`, `RMSE`, `R2` и
`Median Absolute Error`, рассчитанные на тестовой выборке.
"""
    )


def main() -> None:
    """Render the form and calculate a salary estimate after submission."""
    st.set_page_config(
        page_title="AI Salary & Career Advisor",
        page_icon=None,
        layout="centered",
    )
    st.title("AI Salary & Career Advisor")
    st.write(
        "Сервис оценивает желаемую зарплату кандидата по данным профиля "
        "резюме и предлагает простые карьерные рекомендации."
    )

    if not MODEL_PATH.exists():
        st.error("Сначала запустите python src/train_model.py")
        render_about_project()
        return

    with st.form("candidate_profile"):
        st.subheader("Профиль кандидата")
        job_title = st.text_input("Должность", value="Data Analyst")

        left_column, right_column = st.columns(2)
        with left_column:
            age = st.number_input("Возраст", min_value=14, max_value=80, value=25)
            experience_months = st.number_input(
                "Опыт работы в месяцах", min_value=0, max_value=780, value=24
            )
            education = st.selectbox(
                "Образование",
                [
                    "высшее",
                    "неоконченное высшее",
                    "среднее специальное",
                    "среднее",
                ],
            )
            gender = st.selectbox("Пол", ["М", "Ж"])
            city = st.selectbox(
                "Город",
                ["Москва", "Санкт-Петербург", "город миллионник", "другие"],
                help="Категории города соответствуют подготовке данных модели.",
            )

        with right_column:
            ready_to_move = st.checkbox("Готовность к переезду", value=True)
            ready_for_business_trips = st.checkbox(
                "Готовность к командировкам", value=True
            )
            employment = st.selectbox(
                "Занятость",
                [
                    "полная занятость",
                    "частичная занятость",
                    "проектная работа",
                    "стажировка",
                    "волонтерство",
                ],
            )
            schedule = st.selectbox(
                "График",
                [
                    "полный день",
                    "удаленная работа",
                    "гибкий график",
                    "сменный график",
                    "вахтовый метод",
                ],
            )

        submitted = st.form_submit_button("Оценить зарплату", type="primary")

    if submitted:
        user_profile = {
            "Ищет работу на должность:": job_title.strip(),
            "Возраст": int(age),
            "Опыт работы (месяц)": int(experience_months),
            "Образование": education,
            "Пол": gender,
            "Город": city,
            "Готовность к переезду": ready_to_move,
            "Готовность к командировкам": ready_for_business_trips,
            "Занятость": employment,
            "График": schedule,
        }
        try:
            model = get_model()
            predicted_salary = float(model.predict(profile_to_dataframe(user_profile))[0])
            recommendations = generate_recommendations(user_profile, predicted_salary)
        except FileNotFoundError:
            st.error("Сначала запустите python src/train_model.py")
        except (RuntimeError, TypeError, ValueError) as error:
            st.error(f"Не удалось получить оценку: {error}")
        else:
            st.subheader("Результат")
            st.metric("Оценка зарплаты", format_rubles(predicted_salary))

            test_mae = get_best_model_mae()
            if test_mae is not None:
                lower_bound = max(0, predicted_salary - test_mae)
                upper_bound = predicted_salary + test_mae
                st.write(
                    "Примерный диапазон на основе MAE модели: "
                    f"**{format_rubles(lower_bound)} - {format_rubles(upper_bound)}**"
                )
                st.caption(
                    "Диапазон построен как оценка модели +/- MAE на тестовой "
                    "выборке и не является гарантированным интервалом зарплаты."
                )
            else:
                st.info(
                    "Диапазон не показан: не найден файл рассчитанных метрик "
                    "`reports/model_metrics.csv`."
                )

            st.warning(
                "Это оценка модели по данным проекта, а не гарантия фактической "
                "зарплаты или ее роста."
            )
            st.subheader("Карьерные рекомендации")
            for recommendation in recommendations:
                st.write(f"- {recommendation}")

    st.divider()
    render_about_project()


if __name__ == "__main__":
    main()
