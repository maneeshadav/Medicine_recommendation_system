import data_preprocessing as dp


def test_duplicates_and_spacing(clean_df):
    assert len(clean_df) == 3


def test_composition_and_uses():
    assert dp.parse_composition("B (5mg) +  A") == [("b", "5mg"), ("a", "")]
    assert dp.split_uses("AnxietyTreatment of X") == "Anxiety; Treatment of X"


def test_missing_values_are_dropped_safely():
    import pandas as pd
    raw = pd.DataFrame({"Medicine Name": ["X"], "Composition": [None], "Uses": [None],
                        "Manufacturer": [None], "Side_effects": [None]})
    assert len(dp.clean(raw)) == 0
