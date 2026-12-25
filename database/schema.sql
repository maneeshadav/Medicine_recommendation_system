PRAGMA foreign_keys = ON;
DROP TABLE IF EXISTS recommendation_history;
DROP TABLE IF EXISTS extracted_medicines;
DROP TABLE IF EXISTS prescription_uploads;
DROP TABLE IF EXISTS medicines;

CREATE TABLE medicines (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    composition TEXT NOT NULL,
    uses TEXT,
    side_effects TEXT,
    manufacturer TEXT,
    dosage_form TEXT,
    ingredients TEXT NOT NULL,
    ingredient_strength TEXT NOT NULL
);
CREATE INDEX idx_medicines_name ON medicines(name COLLATE NOCASE);

-- Metadata only: no image and no file name (it may contain a patient's name).
CREATE TABLE prescription_uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    uploaded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    mean_confidence REAL
);

CREATE TABLE extracted_medicines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    upload_id INTEGER REFERENCES prescription_uploads(id) ON DELETE CASCADE,
    query_text TEXT NOT NULL,
    medicine_id INTEGER REFERENCES medicines(id),
    match_score REAL
);

CREATE TABLE recommendation_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    extracted_id INTEGER NOT NULL REFERENCES extracted_medicines(id) ON DELETE CASCADE,
    candidate_id INTEGER NOT NULL REFERENCES medicines(id),
    similarity REAL NOT NULL,
    rank INTEGER NOT NULL
);
