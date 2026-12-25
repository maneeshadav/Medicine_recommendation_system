"""Match a typed or OCR name, then rank similar records."""
import re
from difflib import SequenceMatcher, get_close_matches

import joblib
import numpy as np

import config
import database
import similarity

NOISE = r"\b(tab|tabs|tablet|cap|caps|capsule|syp|syrup|inj|injection|daily|days?|od|bd|tds|sos|after|before|food)\b"


def name_key(text):
    """Reduce 'Tab. Augmentin 625 Duo 1-0-1' to 'augmentin 625 duo'."""
    text = str(text).lower()
    text = re.sub(r"\b\d(\s*-\s*\d){2}\b", " ", text)   # dosing pattern
    text = re.sub(r"\bx\s*\d+\b", " ", text)            # duration, e.g. x 5
    text = re.sub(NOISE, " ", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


class Recommender:
    def __init__(self, df, matrix, clusters=None):
        self.df = df.reset_index(drop=True)
        self.matrix = matrix
        self.clusters = clusters
        self.keys = self.df["name"].map(name_key)

    @classmethod
    def load(cls):
        df = database.load_medicines()
        data = joblib.load(config.MODELS / "feature_data.pkl")
        if not np.array_equal(data["ids"], df["id"].to_numpy()):
            raise RuntimeError("Database and model differ. Run: python src/main.py all")
        labels = joblib.load(config.MODELS / "kmeans_model.pkl")["labels"]
        return cls(df, data["matrix"], labels)

    def match(self, text, limit=5):
        """Possible records for a name. The user must confirm one."""
        query = name_key(text)
        if len(query) < 3:
            return []
        keys = list(dict.fromkeys(self.keys))
        close = get_close_matches(query, keys, n=limit, cutoff=0.6)
        starts = [k for k in keys if k.startswith(query + " ")][:limit]
        found = []
        for key in dict.fromkeys(close + starts):
            score = SequenceMatcher(None, query, key).ratio()
            for row in self.keys.index[self.keys == key]:
                found.append((int(row), round(score, 2)))
        return sorted(found, key=lambda item: -item[1])[:limit]

    def recommend(self, row, top_k=5, threshold=config.MIN_SIMILARITY):
        scores = similarity.scores_for(row, self.matrix)
        source = self.df.iloc[row]
        results, seen = [], {(source["name"].lower(), source["composition"].lower())}
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] < threshold or len(results) == top_k:
                break
            item = self.df.iloc[i]
            key = (item["name"].lower(), item["composition"].lower())
            # Require at least one shared ingredient: shared uses alone is not enough.
            shared = set(item["ingredients"].split("|")) & set(source["ingredients"].split("|"))
            if key in seen or not shared:
                continue
            seen.add(key)
            results.append({
                "id": int(item["id"]), "name": item["name"], "composition": item["composition"],
                "manufacturer": item["manufacturer"], "form": item["dosage_form"],
                "uses": item["uses"], "similarity": round(float(scores[i]), 3),
                "same_ingredients_and_strength": bool(item["ingredient_strength"] == source["ingredient_strength"]),
                "same_form": bool(item["dosage_form"] == source["dosage_form"]),
            })
        return results
