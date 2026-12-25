"""SQLite access. Every value is passed with ? placeholders (prevents SQL injection)."""
import sqlite3
from contextlib import contextmanager

import pandas as pd

import config

COLUMNS = ["id", "name", "composition", "uses", "side_effects", "manufacturer",
           "dosage_form", "ingredients", "ingredient_strength"]


@contextmanager
def connect(path=None):
    """Open, commit (or roll back on error) and always close."""
    conn = sqlite3.connect(path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def build(df, path=None):
    """Recreate all tables (this clears history) and load the medicines."""
    table = df.rename(columns={"Medicine Name": "name", "Composition": "composition",
                               "Uses": "uses", "Side_effects": "side_effects",
                               "Manufacturer": "manufacturer"}).copy()
    table.insert(0, "id", range(1, len(table) + 1))
    with connect(path) as conn:
        conn.executescript(config.SCHEMA.read_text())
        table[COLUMNS].to_sql("medicines", conn, if_exists="append", index=False)


def run():
    build(pd.read_csv(config.CLEAN_CSV))
    print("Database created:", config.DB_PATH)


def load_medicines(path=None):
    db = path or config.DB_PATH
    if not db.exists():
        raise FileNotFoundError("Database missing. Run: python src/main.py all")
    with connect(db) as conn:
        return pd.read_sql_query("SELECT * FROM medicines ORDER BY id", conn)


def save_search(query, medicine_id, score, results, confidence=None, path=None):
    """results is a list of (candidate_id, similarity)."""
    with connect(path) as conn:
        upload_id = None
        if confidence is not None:
            upload_id = conn.execute("INSERT INTO prescription_uploads (mean_confidence) VALUES (?)",
                                     (confidence,)).lastrowid
        extracted = conn.execute(
            "INSERT INTO extracted_medicines (upload_id, query_text, medicine_id, match_score) "
            "VALUES (?, ?, ?, ?)", (upload_id, query, medicine_id, score)).lastrowid
        conn.executemany(
            "INSERT INTO recommendation_history (extracted_id, candidate_id, similarity, rank) "
            "VALUES (?, ?, ?, ?)",
            [(extracted, cid, sim, rank) for rank, (cid, sim) in enumerate(results, 1)])
