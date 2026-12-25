"""Clean the raw CSV. Run: python src/main.py preprocess"""
import re

import pandas as pd

import config

FORMS = ["tablet", "capsule", "syrup", "injection", "cream", "gel", "ointment", "drop",
         "suspension", "inhaler", "rotacap", "spray", "lotion", "solution", "powder", "respules"]


def squash(text):
    """Trim and collapse repeated whitespace."""
    return re.sub(r"\s+", " ", str(text)).strip()


def parse_composition(text):
    """'A (500mg) + B (5mg)' -> [('a', '500mg'), ('b', '5mg')]"""
    pairs = []
    for part in str(text).split("+"):
        part = squash(part)
        match = re.match(r"^(.*)\(([^()]*)\)$", part)
        name, strength = (match.group(1), match.group(2)) if match else (part, "")
        if squash(name):
            pairs.append((squash(name).lower(), strength.replace(" ", "").lower()))
    return pairs


def split_uses(text):
    """The source glues uses together: 'AnxietyTreatment of ...' -> 'Anxiety; Treatment of ...'"""
    return re.sub(r"(?<=[a-z\)])(?=[A-Z])", "; ", squash(text))


def dosage_form(name):
    """Derived from the product name only; 'unknown' if the name does not say."""
    words = re.findall(r"[a-z]+", name.lower())
    for word in reversed(words):
        for form in FORMS:
            if word in (form, form + "s"):
                return form
    return "unknown"


def clean(df):
    df = df.copy()
    for col in ["Medicine Name", "Composition", "Manufacturer", "Side_effects"]:
        df[col] = df[col].fillna("").map(squash)
    df["Uses"] = df["Uses"].fillna("").map(split_uses)
    df = df[(df["Medicine Name"] != "") & (df["Composition"] != "")]
    # Only rows identical in all medical fields are removed.
    df = df.drop_duplicates(subset=["Medicine Name", "Composition", "Uses",
                                    "Side_effects", "Manufacturer"])
    parsed = df["Composition"].map(parse_composition)
    df["ingredients"] = parsed.map(lambda p: "|".join(sorted(n for n, _ in p)))
    df["ingredient_strength"] = parsed.map(lambda p: "|".join(sorted(f"{n}:{s}" for n, s in p)))
    df["dosage_form"] = df["Medicine Name"].map(dosage_form)
    return df.reset_index(drop=True)


def run():
    raw = pd.read_csv(config.RAW_CSV)
    df = clean(raw)
    config.CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_CSV, index=False)
    config.REPORTS.mkdir(exist_ok=True)
    conflicts = df.groupby(df["Medicine Name"].str.lower())["Composition"].nunique()
    report = (f"# Dataset summary\n\n- Raw rows: {len(raw)}\n- Clean rows: {len(df)}\n"
              f"- Removed: {len(raw) - len(df)}\n"
              f"- Ingredient sets: {df['ingredients'].nunique()}\n"
              f"- Names with more than one composition (kept): {(conflicts > 1).sum()}\n"
              f"- Unknown dosage form: {(df['dosage_form'] == 'unknown').sum()}\n")
    (config.REPORTS / "dataset_summary.md").write_text(report)
    print(report)
