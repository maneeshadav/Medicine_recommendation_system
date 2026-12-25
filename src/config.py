"""All file paths and settings in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "Medicine_Details.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "medicines_clean.csv"
DB_PATH = ROOT / "database" / "medicine.db"
SCHEMA = ROOT / "database" / "schema.sql"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

INGREDIENT_WEIGHT = 0.7   # design choice, not a medical fact
USES_WEIGHT = 0.3
MIN_SIMILARITY = 0.35
LOW_OCR_CONFIDENCE = 60
DISCLAIMER = ("Educational prototype. Results are computationally similar records, NOT approved "
              "substitutes. Do not change any medicine without a doctor or pharmacist.")
