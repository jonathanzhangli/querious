import sqlite3
import time

import pytest

from querious.db import find_docs_dir, load_column_descriptions, load_db, query_db


def test_query_returns_dataframe_and_dicts(db_path):
    conn = load_db(db_path)
    df = query_db(conn, "SELECT COUNT(*) AS n FROM customer")
    assert df["n"].iloc[0] == 3
    rows = query_db(conn, 'SELECT id FROM "order" WHERE status = ? ORDER BY id', ("A",), return_as_df=False)
    assert rows == [{"id": 1}, {"id": 3}]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO customer VALUES (4, 'Di', 'Ostrava')",
        "UPDATE customer SET city = 'X'",
        "DELETE FROM customer",
        "DROP TABLE customer",
        "CREATE TABLE evil (x)",
    ],
)
def test_connection_is_read_only(db_path, statement):
    conn = load_db(db_path)
    with pytest.raises(sqlite3.Error):
        query_db(conn, statement)
    assert query_db(conn, "SELECT COUNT(*) AS n FROM customer")["n"].iloc[0] == 3


@pytest.mark.parametrize(
    "statement",
    [
        "PRAGMA query_only = OFF",  # would switch off the query_only layer
        "PRAGMA writable_schema = ON",
        "BEGIN",
        "VACUUM INTO '{tmp}/copy.sqlite'",  # would write a copy of the database to another file
    ],
)
def test_pragmas_and_transactions_are_denied(db_path, tmp_path, statement):
    conn = load_db(db_path)
    with pytest.raises(sqlite3.Error, match="authoriz"):
        query_db(conn, statement.format(tmp=tmp_path), return_as_df=False)
    assert not (tmp_path / "copy.sqlite").exists()
    with pytest.raises(sqlite3.Error):
        query_db(conn, "INSERT INTO customer VALUES (4, 'Di', 'Ostrava')")


def test_attach_cannot_create_or_write_other_files(db_path, tmp_path):
    conn = load_db(db_path)
    target = tmp_path / "attached.sqlite"
    with pytest.raises(sqlite3.Error, match="authoriz"):
        query_db(conn, f"ATTACH DATABASE '{target}' AS x", return_as_df=False)
    assert not target.exists()


def test_reads_still_work_under_the_authorizer(db_path):
    conn = load_db(db_path)
    recursive = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 3) SELECT SUM(i) AS s FROM n"
    assert query_db(conn, recursive)["s"].iloc[0] == 6
    assert len(query_db(conn, 'PRAGMA table_info("order")')) == 4
    assert query_db(conn, "SELECT upper(name) AS u FROM customer WHERE id = 1")["u"].iloc[0] == "ANA"


def test_multiple_statements_are_rejected(db_path):
    conn = load_db(db_path)
    with pytest.raises(sqlite3.Error):
        query_db(conn, "SELECT 1; DELETE FROM customer", return_as_df=False)


def test_bad_sql_raises_sqlite_error(db_path):
    with pytest.raises(sqlite3.Error, match="no such table"):
        query_db(load_db(db_path), "SELECT * FROM nope")


def test_missing_database(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_db(tmp_path / "missing.sqlite")


def test_column_docs_are_optional(db_path, tmp_path):
    docs_dir = find_docs_dir(db_path)
    assert docs_dir is not None
    assert load_column_descriptions(docs_dir)["order"][0]["original_column_name"] == "status"
    assert load_column_descriptions(None) == {}
    assert find_docs_dir(tmp_path / "sub" / "x.sqlite") is None


def test_runaway_query_is_cancelled(db_path):
    conn = load_db(db_path)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT MAX(i) FROM n"
    started = time.monotonic()
    with pytest.raises(sqlite3.Error, match="cancelled"):
        query_db(conn, endless, timeout_s=0.3)
    assert time.monotonic() - started < 3
    assert query_db(conn, "SELECT COUNT(*) AS n FROM customer")["n"].iloc[0] == 3  # connection still usable


def test_large_results_are_capped(db_path):
    conn = load_db(db_path)
    many = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 50) SELECT i FROM n"
    df = query_db(conn, many, max_rows=10)
    assert len(df) == 10 and df.attrs["truncated"] is True
    assert query_db(conn, many, max_rows=100).attrs["truncated"] is False
