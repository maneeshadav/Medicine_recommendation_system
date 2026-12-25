"""TF-IDF features from ingredients and uses (never from brand names)."""
import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer

import config


def ingredient_tokens(text):
    """Each whole ingredient is one token, so 'clavulanic acid' stays together."""
    return str(text).split("|")


def fit(df):
    ing = TfidfVectorizer(analyzer=ingredient_tokens).fit(df["ingredients"])
    uses = TfidfVectorizer(stop_words="english").fit(df["uses"].fillna(""))
    return ing, uses


def transform(df, ing, uses):
    """Each block has length 1, so the dot product = 0.7*ingredient cosine + 0.3*uses cosine."""
    a = ing.transform(df["ingredients"]) * np.sqrt(config.INGREDIENT_WEIGHT)
    b = uses.transform(df["uses"].fillna("")) * np.sqrt(config.USES_WEIGHT)
    return hstack([a, b]).tocsr()


def run():
    import database
    df = database.load_medicines()
    ing, uses = fit(df)
    matrix = transform(df, ing, uses)
    config.MODELS.mkdir(exist_ok=True)
    joblib.dump((ing, uses), config.MODELS / "tfidf_vectorizer.pkl")
    joblib.dump({"matrix": matrix, "ids": df["id"].to_numpy()}, config.MODELS / "feature_data.pkl")
    print("Feature matrix (records, terms):", matrix.shape)
