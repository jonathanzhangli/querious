"""SQLite helpers: read-only connections, queries and optional column documentation."""

import csv
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DB_PATH = PROJECT_ROOT / "data" / "financial.sqlite"
DOCS_DIR_NAME = "database_description"


# The only operations generated SQL may perform. Everything else (writes, DDL, ATTACH/DETACH,
# transactions, setting pragmas) is denied by the authorizer before it runs.
_ALLOWED_ACTIONS = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
# Pragmas that only read schema information. Their argument is a table or index name, never a setting.
_READ_ONLY_PRAGMAS = {"table_info", "table_xinfo", "index_list", "index_info", "foreign_key_list"}


def _read_only_authorizer(action: int, arg1: str | None, arg2: str | None, _db: str | None, _trigger: str | None):
    """SQLite calls this for every operation while it compiles a statement; deny anything that isn't a read.

    This is what actually enforces read-only. mode=ro alone doesn't cover ATTACH (which creates and writes
    other files), and query_only can be switched off by a PRAGMA in generated SQL.
    """
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 and arg1.lower() in _READ_ONLY_PRAGMAS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def load_db(db_path: str | Path = DEMO_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite database read-only, so generated SQL can never modify it or any other file.

    The authorizer allows only reads (see _read_only_authorizer). The file is also opened with mode=ro
    and the connection set to query_only, as defense in depth.
    """
    db_file = Path(db_path)
    if not db_file.exists():
        hint = "Run ./setup.sh to download the demo database." if db_file == DEMO_DB_PATH else ""
        raise FileNotFoundError(f"Database file not found: {db_path}. {hint}".strip())

    try:
        conn = sqlite3.connect(f"file:{db_file.resolve()}?mode=ro", uri=True, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        conn.set_authorizer(_read_only_authorizer)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as e:
        raise sqlite3.Error(f"Error connecting to database: {e}") from e


def query_db(
    conn: sqlite3.Connection,
    query: str,
    params: tuple | None = None,
    return_as_df: bool = True,
) -> list[dict[str, Any]] | pd.DataFrame:
    """Run one query and return a DataFrame (default) or a list of dicts. Errors are raised as sqlite3.Error."""
    try:
        if return_as_df:
            return pd.read_sql_query(query, conn, params=params)
        cursor = conn.execute(query, params or ())
        columns = [d[0] for d in cursor.description]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]
    except (sqlite3.Error, pd.errors.DatabaseError) as e:
        raise sqlite3.Error(f"Error executing query: {e}") from e


def find_docs_dir(db_path: str | Path) -> Path | None:
    """Column docs live in a `database_description/` folder next to the database, if there is one."""
    docs_dir = Path(db_path).resolve().parent / DOCS_DIR_NAME
    return docs_dir if docs_dir.is_dir() else None


def load_column_descriptions(docs_dir: str | Path | None) -> dict[str, list[dict[str, str]]]:
    """Load per-table column documentation CSVs (BIRD format: one `<table>.csv` per table).

    Each CSV has rows with original_column_name, column_name, column_description, data_format and
    value_description. Returns {} when there is no docs folder: docs are optional.
    """
    if docs_dir is None or not Path(docs_dir).is_dir():
        return {}
    descriptions: dict[str, list[dict[str, str]]] = {}
    for csv_path in sorted(Path(docs_dir).glob("*.csv")):
        with csv_path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
            descriptions[csv_path.stem] = [dict(row) for row in csv.DictReader(handle)]
    return descriptions
