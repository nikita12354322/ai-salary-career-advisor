"""Create a simple factual review of the raw HeadHunter resume dataset."""

import pandas as pd

from config import RAW_DATA_PATH, REPORTS_DIR


def build_markdown_report(data: pd.DataFrame) -> str:
    """Return a Markdown report based only on calculated dataset properties."""
    rows_count, columns_count = data.shape
    missing_values = data.isna().sum()

    lines = [
        "# Data Review: HeadHunter Resume Dataset",
        "",
        "This report is generated from the raw CSV file by `src/data_review.py`.",
        "",
        "## Dataset Size",
        "",
        f"- Rows: {rows_count}",
        f"- Columns: {columns_count}",
        "",
        "## Columns",
        "",
    ]
    lines.extend(f"- `{column}`" for column in data.columns)
    lines.extend(
        [
            "",
            "## Data Types",
            "",
            "| Column | Type |",
            "| --- | --- |",
        ]
    )
    lines.extend(f"| `{column}` | `{dtype}` |" for column, dtype in data.dtypes.items())
    lines.extend(
        [
            "",
            "## Missing Values",
            "",
            "| Column | Missing values |",
            "| --- | ---: |",
        ]
    )
    lines.extend(
        f"| `{column}` | {missing_values[column]} |" for column in data.columns
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    """Load the main CSV, print its review, and save the Markdown report."""
    data = pd.read_csv(RAW_DATA_PATH, sep=";", encoding="utf-8")

    print(f"Dataset size: {data.shape[0]} rows, {data.shape[1]} columns")

    print("\nColumns:")
    for column in data.columns:
        print(f"- {column}")

    print("\nData types:")
    print(data.dtypes.to_string())

    print("\nMissing values:")
    print(data.isna().sum().to_string())

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "data_review.md"
    report_path.write_text(build_markdown_report(data), encoding="utf-8")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
