"""Project paths used by the salary advisor pipeline."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "dst-3.0_16_1_hh_database.csv"
EXCHANGE_RATES_PATH = PROJECT_ROOT / "data" / "raw" / "ExchangeRates.csv"
DS_SALARIES_PATH = PROJECT_ROOT / "data" / "raw" / "ds_salaries.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "hh_processed.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "salary_model.pkl"
REPORTS_DIR = PROJECT_ROOT / "reports"
