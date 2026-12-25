import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import data_preprocessing
import feature_extraction
from recommendation import Recommender


@pytest.fixture
def clean_df():
    """Invented records for testing only."""
    rows = [("Alpha 500 Tablet", "Drugone (500mg)", "Treatment of Fever"),
            ("Beta 500 Tablet", "Drugone  (500mg)", "Treatment of Fever"),
            ("Beta 500 Tablet", "Drugone (500mg)", "Treatment of Fever"),
            ("Gamma Syrup", "Drugtwo (5mg) + Drugthree (2mg)", "Treatment of CoughTreatment of Cold")]
    raw = pd.DataFrame(rows, columns=["Medicine Name", "Composition", "Uses"])
    raw["Manufacturer"], raw["Side_effects"] = "Test Ltd", "None"
    return data_preprocessing.clean(raw)


@pytest.fixture
def model(clean_df):
    df = clean_df.rename(columns={"Medicine Name": "name", "Composition": "composition",
                                  "Uses": "uses", "Manufacturer": "manufacturer"})
    df["id"] = range(1, len(df) + 1)
    ing, uses = feature_extraction.fit(df)
    return Recommender(df, feature_extraction.transform(df, ing, uses))
