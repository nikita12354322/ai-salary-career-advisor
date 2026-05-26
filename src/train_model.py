"""Train and compare salary regression models on the processed HH dataset."""

from __future__ import annotations

import platform
from typing import Any

import joblib
import matplotlib
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MODEL_PATH, PROCESSED_DATA_PATH, REPORTS_DIR


matplotlib.use("Agg")
import matplotlib.pyplot as plt


TARGET_COLUMN = "ЗП (руб)"
NUMERIC_FEATURES = ["Возраст", "Опыт работы (месяц)"]
CATEGORICAL_FEATURES = [
    "Образование",
    "Пол",
    "Город",
    "Готовность к переезду",
    "Готовность к командировкам",
    "Занятость",
    "График",
]
JOB_TITLE_COLUMN = "Ищет работу на должность:"
RANDOM_STATE = 42


def load_training_data() -> tuple[pd.DataFrame, pd.Series, str | None]:
    """Load only columns needed for training and verify their availability."""
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            "Не найден обработанный датасет. "
            f"Сначала запустите src/data_preprocessing.py: {PROCESSED_DATA_PATH}"
        )

    available_columns = pd.read_csv(
        PROCESSED_DATA_PATH, encoding="utf-8-sig", nrows=0
    ).columns.tolist()
    required_columns = [TARGET_COLUMN, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
    missing_columns = [
        column for column in required_columns if column not in available_columns
    ]
    if missing_columns:
        raise ValueError(
            "В обработанном датасете отсутствуют необходимые колонки: "
            f"{missing_columns}."
        )

    text_column = JOB_TITLE_COLUMN if JOB_TITLE_COLUMN in available_columns else None
    selected_columns = required_columns + ([text_column] if text_column else [])
    data = pd.read_csv(
        PROCESSED_DATA_PATH, usecols=selected_columns, encoding="utf-8-sig"
    )
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("В целевой колонке 'ЗП (руб)' найдены пропуски.")
    # pandas 3 string columns are normalized for sklearn's categorical imputer.
    data[CATEGORICAL_FEATURES] = data[CATEGORICAL_FEATURES].astype("object")

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    if text_column:
        data[text_column] = data[text_column].fillna("").astype("object")
        feature_columns.append(text_column)
    return data[feature_columns], data[TARGET_COLUMN], text_column


def build_preprocessor(text_column: str | None) -> ColumnTransformer:
    """Build numeric, categorical, and optional job-title transformations."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    transformers: list[tuple[str, Any, Any]] = [
        ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
    ]

    if text_column:
        transformers.append(
            (
                "job_title",
                TfidfVectorizer(
                    max_features=1_000,
                    min_df=2,
                    ngram_range=(1, 2),
                ),
                text_column,
            )
        )

    return ColumnTransformer(transformers=transformers, sparse_threshold=1.0)


def build_models() -> dict[str, Any]:
    """Return simple regression models to compare on one fixed split."""
    return {
        "DummyRegressor (median)": DummyRegressor(strategy="median"),
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    text_column: str | None,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Train each model and calculate regression metrics on the test sample."""
    metrics: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    for model_name, model in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(text_column)),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        metrics.append(
            {
                "Model": model_name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": root_mean_squared_error(y_test, predictions),
                "R2": r2_score(y_test, predictions),
                "Median Absolute Error": median_absolute_error(y_test, predictions),
            }
        )
        fitted_pipelines[model_name] = pipeline

    metrics_table = pd.DataFrame(metrics).sort_values("MAE").reset_index(drop=True)
    return metrics_table, fitted_pipelines


def metrics_to_markdown(metrics: pd.DataFrame) -> str:
    """Render a small Markdown table without optional pandas dependencies."""
    columns = metrics.columns.tolist()
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in metrics.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def calculate_feature_importance(
    model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Calculate input-feature permutation importance using test MAE."""
    importance = permutation_importance(
        model,
        x_test,
        y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=RANDOM_STATE,
    )
    return (
        pd.DataFrame(
            {
                "Feature": x_test.columns,
                "Importance Mean (MAE increase)": importance.importances_mean,
                "Importance Std": importance.importances_std,
            }
        )
        .sort_values("Importance Mean (MAE increase)", ascending=False)
        .reset_index(drop=True)
    )


def save_feature_importance_plot(
    feature_importance: pd.DataFrame, figure_path: Any
) -> None:
    """Save a horizontal chart of the top input-feature importances."""
    top_features = feature_importance.head(15).sort_values(
        "Importance Mean (MAE increase)"
    )
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(10, 6))
    axis.barh(
        top_features["Feature"],
        top_features["Importance Mean (MAE increase)"],
        xerr=top_features["Importance Std"],
        color="#2f6f9f",
        alpha=0.85,
    )
    axis.set_title("Permutation importance: top features")
    axis.set_xlabel("Mean MAE increase after permutation, RUB")
    axis.set_ylabel("Feature")
    axis.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def build_report(
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    best_model_name: str,
    row_count: int,
    train_count: int,
    test_count: int,
    text_column: str | None,
) -> str:
    """Create a factual Markdown report from calculated model metrics."""
    displayed_metrics = metrics.copy()
    for metric in ["MAE", "RMSE", "R2", "Median Absolute Error"]:
        displayed_metrics[metric] = displayed_metrics[metric].round(2)
    leading_features = feature_importance[
        feature_importance["Importance Mean (MAE increase)"] > 0
    ].head(3)
    if leading_features.empty:
        importance_summary = (
            "На тестовой выборке признаки не показали положительного среднего "
            "роста MAE при перестановке."
        )
    else:
        formatted_features = ", ".join(
            f"`{row['Feature']}` ({row['Importance Mean (MAE increase)']:.2f} руб.)"
            for _, row in leading_features.iterrows()
        )
        importance_summary = (
            "Наибольшее среднее увеличение MAE при перестановке получили признаки: "
            f"{formatted_features}. Это показывает их вклад в прогноз данной модели, "
            "но не доказывает причинное влияние на зарплату."
        )

    report_lines = [
        "# Отчет об обучении модели",
        "",
        "Отчет сформирован скриптом `src/train_model.py` на обработанных данных.",
        "",
        "## Окружение запуска",
        "",
        f"- Python: `{platform.python_version()}`",
        f"- pandas: `{pd.__version__}`",
        f"- scikit-learn: `{sklearn.__version__}`",
        "",
        "## Данные и признаки",
        "",
        f"- Целевая переменная: `{TARGET_COLUMN}`",
        f"- Всего строк: {row_count}",
        f"- Обучающая выборка: {train_count} строк",
        f"- Тестовая выборка: {test_count} строк",
        f"- Разбиение: `train_test_split(test_size=0.2, random_state={RANDOM_STATE})`",
        f"- Числовые признаки: {', '.join(f'`{column}`' for column in NUMERIC_FEATURES)}",
        "- Категориальные признаки: "
        + ", ".join(f"`{column}`" for column in CATEGORICAL_FEATURES),
    ]
    if text_column:
        report_lines.append(f"- Текстовый признак с TF-IDF: `{text_column}`")
    else:
        report_lines.append("- Текстовый признак должности не найден и не использован.")

    report_lines.extend(
        [
            "",
            "## Метрики на тестовой выборке",
            "",
            "Лучшая модель выбирается по минимальному значению `MAE`.",
            "",
            metrics_to_markdown(displayed_metrics),
            "",
            f"- Выбранная модель: `{best_model_name}`",
            f"- Модель сохранена в: `{MODEL_PATH}`",
            "",
            "## Важность признаков",
            "",
            "Важность рассчитана методом `permutation_importance` на тестовой "
            "выборке с метрикой `MAE`: чем сильнее увеличивается ошибка после "
            "перемешивания признака, тем полезнее он был модели.",
            "",
            importance_summary,
            "",
            "- Таблица важности: `reports/feature_importance.csv`",
            "- График важности: `reports/figures/feature_importance.png`",
            "",
            "## Интерпретация",
            "",
            "Метрики показывают качество оценки зарплаты на отложенной тестовой "
            "выборке. Модель оценивает ожидаемую зарплату по признакам резюме "
            "и не гарантирует фактический доход или его рост.",
            "",
        ]
    )
    return "\n".join(report_lines)


def main() -> None:
    """Train candidate models, print metrics, and save the best pipeline."""
    try:
        features, target, text_column = load_training_data()
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            random_state=RANDOM_STATE,
        )
        metrics, fitted_pipelines = evaluate_models(
            x_train, x_test, y_train, y_test, text_column
        )
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Ошибка обучения модели: {error}")
        raise SystemExit(1) from error

    best_model_name = str(metrics.iloc[0]["Model"])
    best_model = fitted_pipelines[best_model_name]
    feature_importance = calculate_feature_importance(best_model, x_test, y_test)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "model_metrics.csv"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    feature_importance_path = REPORTS_DIR / "feature_importance.csv"
    feature_importance.to_csv(feature_importance_path, index=False, encoding="utf-8-sig")
    figure_path = REPORTS_DIR / "figures" / "feature_importance.png"
    save_feature_importance_plot(feature_importance, figure_path)
    report_path = REPORTS_DIR / "model_report.md"
    report_path.write_text(
        build_report(
            metrics=metrics,
            feature_importance=feature_importance,
            best_model_name=best_model_name,
            row_count=len(features),
            train_count=len(x_train),
            test_count=len(x_test),
            text_column=text_column,
        ),
        encoding="utf-8",
    )

    printed_metrics = metrics.copy()
    for metric in ["MAE", "RMSE", "R2", "Median Absolute Error"]:
        printed_metrics[metric] = printed_metrics[metric].round(2)
    print("Метрики моделей на тестовой выборке:")
    print(printed_metrics.to_string(index=False))
    print(f"\nЛучшая модель по MAE: {best_model_name}")
    print(f"Модель сохранена: {MODEL_PATH}")
    print(f"Метрики сохранены: {metrics_path}")
    print(f"Важность признаков сохранена: {feature_importance_path}")
    print(f"График важности сохранен: {figure_path}")
    print(f"Отчет сохранен: {report_path}")


if __name__ == "__main__":
    main()
