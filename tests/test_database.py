import sqlite3

import pytest

import database


def test_build_search_and_history(clean_df, tmp_path):
    path = tmp_path / "test.db"
    database.build(clean_df, path)
    assert len(database.load_medicines(path)) == 3
    database.save_search("x'; DROP TABLE medicines; --", 1, 1.0, [(2, 0.9)], 80, path)
    assert len(database.load_medicines(path)) == 3


def test_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        database.load_medicines(tmp_path / "none.db")


def test_foreign_key(clean_df, tmp_path):
    path = tmp_path / "test.db"
    database.build(clean_df, path)
    with pytest.raises(sqlite3.IntegrityError):
        database.save_search("q", 999, 1.0, [], None, path)
