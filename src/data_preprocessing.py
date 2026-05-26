"""Prepare HeadHunter resume data for the salary prediction project."""

from __future__ import annotations

from typing import Any

import pandas as pd

from config import EXCHANGE_RATES_PATH, PROCESSED_DATA_PATH, RAW_DATA_PATH, REPORTS_DIR


REQUIRED_MAIN_COLUMNS = [
    "Образование и ВУЗ",
    "Пол, возраст",
    "Опыт работы",
    "Город, переезд, командировки",
    "ЗП",
    "Обновление резюме",
]
REQUIRED_RATES_COLUMNS = ["currency", "date", "close", "proportion"]
MILLION_CITIES = {
    "Новосибирск",
    "Екатеринбург",
    "Нижний Новгород",
    "Казань",
    "Челябинск",
    "Омск",
    "Самара",
    "Ростов-на-Дону",
    "Уфа",
    "Красноярск",
    "Пермь",
    "Воронеж",
    "Волгоград",
}
CURRENCY_CODES = {
    "руб": "RUB",
    "USD": "USD",
    "KZT": "KZT",
    "грн": "UAH",
    "белруб": "BYN",
    "EUR": "EUR",
    "KGS": "KGS",
    "сум": "UZS",
    "AZN": "AZN",
}


def _require_columns(data: pd.DataFrame, columns: list[str], dataset_name: str) -> None:
    """Raise an understandable error when expected source columns are missing."""
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError(
            f"В файле {dataset_name} не найдены обязательные колонки: {missing}."
        )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the main resume dataset and exchange-rate table."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Не найден основной датасет: {RAW_DATA_PATH}")
    if not EXCHANGE_RATES_PATH.exists():
        raise FileNotFoundError(f"Не найден файл курсов валют: {EXCHANGE_RATES_PATH}")

    data = pd.read_csv(RAW_DATA_PATH, sep=";", encoding="utf-8")
    rates = pd.read_csv(EXCHANGE_RATES_PATH, encoding="utf-8")
    _require_columns(data, REQUIRED_MAIN_COLUMNS, RAW_DATA_PATH.name)
    _require_columns(rates, REQUIRED_RATES_COLUMNS, EXCHANGE_RATES_PATH.name)
    return data, rates


def extract_education(data: pd.DataFrame) -> pd.DataFrame:
    """Create the education-level feature from the education description."""
    result = data.copy()
    result["Образование"] = (
        result["Образование и ВУЗ"]
        .str.extract(
            r"^(Высшее|Неоконченное высшее|Среднее специальное|Среднее) образование",
            expand=False,
        )
        .str.lower()
    )
    missing_count = int(result["Образование"].isna().sum())
    if missing_count:
        raise ValueError(
            "Не удалось выделить уровень образования "
            f"для {missing_count} строк из колонки 'Образование и ВУЗ'."
        )
    return result


def extract_gender_age(data: pd.DataFrame) -> pd.DataFrame:
    """Create gender and age features from the combined source column."""
    result = data.copy()
    genders = result["Пол, возраст"].str.extract(r"^(Мужчина|Женщина)", expand=False)
    result["Пол"] = genders.map({"Мужчина": "М", "Женщина": "Ж"})
    result["Возраст"] = pd.to_numeric(
        result["Пол, возраст"].str.extract(
            r",\s*(\d+)\s+(?:год|года|лет)\b", expand=False
        ),
        errors="coerce",
    ).astype("Int64")

    invalid_count = int(result[["Пол", "Возраст"]].isna().any(axis=1).sum())
    if invalid_count:
        raise ValueError(
            "Не удалось выделить пол или возраст "
            f"для {invalid_count} строк из колонки 'Пол, возраст'."
        )
    return result


def extract_experience_months(data: pd.DataFrame) -> pd.DataFrame:
    """Extract total experience stated at the beginning of the resume text."""
    result = data.copy()
    source = result["Опыт работы"].str.strip()
    parsed = source.str.extract(
        r"^Опыт работы\s+"
        r"(?:(?P<years>\d+)\s+(?:год|года|лет))?"
        r"\s*(?:(?P<months>\d+)\s+(?:месяц|месяца|месяцев))?"
    )
    has_source_value = source.notna() & source.ne("Не указано")
    not_parsed = has_source_value & ~parsed.notna().any(axis=1)
    if not_parsed.any():
        raise ValueError(
            "Не удалось разобрать опыт работы "
            f"для {int(not_parsed.sum())} заполненных строк."
        )

    years = pd.to_numeric(parsed["years"], errors="coerce").fillna(0)
    months = pd.to_numeric(parsed["months"], errors="coerce").fillna(0)
    total_months = (years * 12 + months).where(has_source_value)
    result["Опыт работы (месяц)"] = total_months.astype("Int64")
    return result


def extract_city_move_business_trip(data: pd.DataFrame) -> pd.DataFrame:
    """Create grouped city and mobility features using the legacy notebook rules."""
    result = data.copy()
    source = result["Город, переезд, командировки"]
    if source.isna().any():
        raise ValueError(
            "В колонке 'Город, переезд, командировки' есть пропуски; "
            "невозможно надежно выделить признаки."
        )

    raw_city = source.str.split(" , ", n=1).str[0].str.strip()
    result["Город"] = "другие"
    result.loc[raw_city.isin(MILLION_CITIES), "Город"] = "город миллионник"
    result.loc[raw_city.eq("Москва"), "Город"] = "Москва"
    result.loc[raw_city.eq("Санкт-Петербург"), "Город"] = "Санкт-Петербург"

    lower_source = source.str.lower()
    result["Готовность к переезду"] = ~lower_source.str.contains(
        r"не готов[а]? к переезду", regex=True
    )
    result["Готовность к командировкам"] = lower_source.str.contains(
        "командиров", regex=False
    ) & ~lower_source.str.contains(r"не готов[а]? к командировкам", regex=True)
    return result


def convert_salary_to_rub(data: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
    """Convert stated salary values to rubles at the resume update date."""
    result = data.copy()
    salary_parts = result["ЗП"].str.extract(
        r"^\s*(?P<amount>\d+(?:[.,]\d+)?)\s+(?P<currency>\S+)\s*$"
    )
    result["_salary_amount"] = pd.to_numeric(
        salary_parts["amount"].str.replace(",", ".", regex=False), errors="coerce"
    )
    currency_labels = salary_parts["currency"].str.replace(".", "", regex=False)
    result["_salary_currency"] = currency_labels.map(CURRENCY_CODES)

    invalid_salary = result["_salary_amount"].isna() | result["_salary_currency"].isna()
    if invalid_salary.any():
        unknown_currencies = sorted(
            currency_labels[result["_salary_currency"].isna()].dropna().unique().tolist()
        )
        raise ValueError(
            "Не удалось разобрать зарплату или валюту "
            f"для {int(invalid_salary.sum())} строк. "
            f"Неизвестные обозначения валют: {unknown_currencies}."
        )

    result["_resume_date"] = pd.to_datetime(
        result["Обновление резюме"], format="%d.%m.%Y %H:%M", errors="coerce"
    ).dt.normalize()
    if result["_resume_date"].isna().any():
        raise ValueError(
            "Не удалось разобрать дату обновления резюме "
            f"для {int(result['_resume_date'].isna().sum())} строк."
        )

    rates_for_merge = rates[REQUIRED_RATES_COLUMNS].copy()
    rates_for_merge["date"] = pd.to_datetime(
        rates_for_merge["date"], format="%d/%m/%y", errors="coerce"
    ).dt.normalize()
    rates_for_merge["close"] = pd.to_numeric(
        rates_for_merge["close"], errors="coerce"
    )
    rates_for_merge["proportion"] = pd.to_numeric(
        rates_for_merge["proportion"], errors="coerce"
    )
    invalid_rates = rates_for_merge[
        rates_for_merge[["date", "close", "proportion"]].isna().any(axis=1)
        | rates_for_merge["proportion"].eq(0)
    ]
    if not invalid_rates.empty:
        raise ValueError(
            "Файл курсов валют содержит некорректные даты, курсы "
            "или нулевой номинал."
        )
    if rates_for_merge.duplicated(["currency", "date"]).any():
        raise ValueError("В файле курсов валют найдены повторяющиеся дата и валюта.")

    result["_row_order"] = range(len(result))
    result = result.merge(
        rates_for_merge,
        how="left",
        left_on=["_salary_currency", "_resume_date"],
        right_on=["currency", "date"],
        sort=False,
        validate="many_to_one",
    )
    foreign_without_rate = result["_salary_currency"].ne("RUB") & result["close"].isna()
    if foreign_without_rate.any():
        missing_rates = (
            result.loc[foreign_without_rate, ["_salary_currency", "_resume_date"]]
            .drop_duplicates()
            .head(5)
            .to_dict(orient="records")
        )
        raise ValueError(
            "Для некоторых зарплат в иностранной валюте не найден курс "
            f"на дату резюме. Примеры: {missing_rates}."
        )

    conversion_rate = result["close"].fillna(1) / result["proportion"].fillna(1)
    result["ЗП (руб)"] = (result["_salary_amount"] * conversion_rate).round(2)
    result = result.sort_values("_row_order").drop(
        columns=[
            "_salary_amount",
            "_salary_currency",
            "_resume_date",
            "_row_order",
            "currency",
            "date",
            "close",
            "proportion",
        ]
    )
    return result


def remove_outliers(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove rows outside the requested salary and experience limits."""
    salary_outliers = (data["ЗП (руб)"] < 1_000) | (data["ЗП (руб)"] > 1_000_000)
    cleaned = data.loc[~salary_outliers].copy()

    experience_outliers = (
        cleaned["Опыт работы (месяц)"] / 12 > cleaned["Возраст"]
    ).fillna(False)
    cleaned = cleaned.loc[~experience_outliers].copy()
    counts = {
        "salary_outliers_removed": int(salary_outliers.sum()),
        "experience_outliers_removed": int(experience_outliers.sum()),
    }
    return cleaned, counts


def preprocess_data(
    data: pd.DataFrame, rates: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run feature extraction, currency conversion, deduplication, and filtering."""
    processed = extract_education(data)
    processed = extract_gender_age(processed)
    processed = extract_experience_months(processed)
    processed = extract_city_move_business_trip(processed)
    processed = convert_salary_to_rub(processed, rates)

    rows_before_duplicates = len(processed)
    processed = processed.drop_duplicates().copy()
    duplicates_removed = rows_before_duplicates - len(processed)
    processed, outlier_counts = remove_outliers(processed)

    statistics: dict[str, Any] = {
        "source_rows": len(data),
        "source_columns": len(data.columns),
        "duplicates_removed": duplicates_removed,
        **outlier_counts,
        "processed_rows": len(processed),
        "processed_columns": len(processed.columns),
        "missing_experience_rows": int(
            processed["Опыт работы (месяц)"].isna().sum()
        ),
    }
    return processed, statistics


def _build_report(statistics: dict[str, Any]) -> str:
    """Build a short factual Markdown report for the completed preprocessing."""
    return "\n".join(
        [
            "# Отчет о предобработке данных",
            "",
            "Отчет сформирован скриптом `src/data_preprocessing.py`.",
            "",
            "## Размер данных",
            "",
            f"- Строк в исходном датасете: {statistics['source_rows']}",
            f"- Колонок в исходном датасете: {statistics['source_columns']}",
            f"- Строк после обработки: {statistics['processed_rows']}",
            f"- Колонок после обработки: {statistics['processed_columns']}",
            "",
            "## Созданные признаки",
            "",
            "- `Образование`",
            "- `Пол`",
            "- `Возраст`",
            "- `Опыт работы (месяц)`",
            "- `Город`",
            "- `Готовность к переезду`",
            "- `Готовность к командировкам`",
            "- `ЗП (руб)`",
            "",
            "## Удаленные строки",
            "",
            "| Причина | Количество |",
            "| --- | ---: |",
            f"| Полные дубликаты | {statistics['duplicates_removed']} |",
            "| Зарплата меньше 1000 или больше 1000000 рублей | "
            f"{statistics['salary_outliers_removed']} |",
            "| Опыт работы в годах больше возраста | "
            f"{statistics['experience_outliers_removed']} |",
            "",
            "## Пропуски после обработки",
            "",
            "- Пропуски в признаке `Опыт работы (месяц)`: "
            f"{statistics['missing_experience_rows']}",
            "",
        ]
    )


def main() -> None:
    """Load, preprocess, save the dataset, and write a factual summary report."""
    try:
        data, rates = load_data()
        processed, statistics = preprocess_data(data, rates)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Ошибка предобработки: {error}")
        raise SystemExit(1) from error

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(PROCESSED_DATA_PATH, index=False, encoding="utf-8-sig")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "preprocessing_report.md"
    report_path.write_text(_build_report(statistics), encoding="utf-8")

    print(
        "Исходный датасет: "
        f"{statistics['source_rows']} строк, {statistics['source_columns']} колонок"
    )
    print(f"Удалено полных дубликатов: {statistics['duplicates_removed']}")
    print(
        "Удалено строк с зарплатой вне диапазона "
        "[1000, 1000000] рублей: "
        f"{statistics['salary_outliers_removed']}"
    )
    print(
        "Удалено строк, где опыт работы больше возраста: "
        f"{statistics['experience_outliers_removed']}"
    )
    print(
        "Обработанный датасет: "
        f"{statistics['processed_rows']} строк, {statistics['processed_columns']} колонок"
    )
    print(f"Данные сохранены: {PROCESSED_DATA_PATH}")
    print(f"Отчет сохранен: {report_path}")


if __name__ == "__main__":
    main()
