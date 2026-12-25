"""Phase 1: look at the raw medicine dataset. This script changes nothing."""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = PROJECT_ROOT / "data" / "raw" / "Medicine_Details.csv"

EXPECTED_COLUMNS = [
    "Medicine Name", "Composition", "Uses", "Side_effects", "Image URL",
    "Manufacturer", "Excellent Review %", "Average Review %", "Poor Review %",
]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    if not path.exists():
        sys.exit(f"File not found: {path}\nPut Medicine_Details.csv inside data/raw/")

    df = pd.read_csv(path)

    print("File:", path.name)
    print("Rows, columns:", df.shape)

    print("\nColumn data types:")
    print(df.dtypes)

    missing_columns = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    print("\nExpected columns not found:", missing_columns or "none")
    if missing_columns:
        sys.exit("Stop here and share the column list above.")

    print("\nMissing values per column:")
    print(df.isna().sum())

    print("\nFully duplicated rows:", df.duplicated().sum())

    names = df["Medicine Name"].str.strip().str.lower()
    print("Rows repeating an earlier medicine name:", names.duplicated().sum())

    print("Unique compositions:", df["Composition"].nunique())

    ingredient_count = df["Composition"].str.split("+", regex=False).str.len()
    print("\nNumber of medicines by ingredient count:")
    print(ingredient_count.value_counts().sort_index())

    print("\nFirst 3 rows:")
    print(df[["Medicine Name", "Composition", "Manufacturer"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
