"""Agent logic for text-to-SQL conversion.

Design: put the full schema in the prompt -> generate SQL -> execute -> if it errors,
send the error back to the model and retry. Conversation history is kept so
follow-up questions ("now only for women") work.
"""

import os
import re
import sqlite3
import time
from dataclasses import dataclass

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.utils import load_column_descriptions, query_db

load_dotenv()

FIREWORKS_BASE_URL = "https://api.fireworks.ai/inference/v1"
DEFAULT_MODEL = "accounts/fireworks/models/deepseek-v4p1-flash"
MAX_RETRIES = 2
MAX_HISTORY_TURNS = 5
SAMPLE_ROWS = 3
HISTORY_PREVIEW_ROWS = 5

INSTRUCTIONS = """You are an expert SQLite analyst. Write one SQLite query that answers the user's question.

Rules:
- Use only the tables and columns in the schema below. Never invent names.
- Use the column descriptions to map business terms to coded values (e.g. loan status letters, region names).
- Quote the table "order" because ORDER is a reserved word.
- Return only the columns the question asks for.
- Respond with the query in a single ```sql code block and nothing else."""


def get_client() -> OpenAI:
    """Fireworks exposes an OpenAI-compatible API, so we use the standard OpenAI SDK."""
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        raise RuntimeError("FIREWORKS_API_KEY is not set. Export it or add it to a .env file in the repo root.")
    return OpenAI(base_url=FIREWORKS_BASE_URL, api_key=api_key)


def build_schema_context(conn: sqlite3.Connection) -> str:
    """CREATE TABLE statements + column docs + sample rows for every table.

    The whole thing is ~3k tokens, so we send it every time instead of retrieving pieces of it.
    """
    try:
        docs = load_column_descriptions()
    except FileNotFoundError:
        docs = {}  # docs are optional: any SQLite DB works with just the DDL + samples

    tables = conn.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
    sections = []
    for name, ddl in tables:
        parts = [ddl]
        if name in docs:
            parts.append("Column descriptions:")
            for row in docs[name]:
                # Every non-empty description field (some CSVs have an extra unnamed column).
                skip = {"original_column_name", "column_name", "data_format"}
                fields = [(v or "").strip() for k, v in row.items() if k not in skip]
                parts.append(f"  {row['original_column_name'].strip()}: " + " | ".join(f for f in fields if f))
        sample = pd.read_sql_query(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}', conn)
        parts.append(f"Sample rows:\n{sample.to_string(index=False)}")
        sections.append("\n".join(parts))
    return "\n\n".join(sections)


def extract_sql(text: str) -> str:
    """Pull the SQL out of a ```sql block; fall back to the raw text."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip().rstrip(";")


@dataclass
class AgentResult:
    sql: str
    df: pd.DataFrame | None  # None if every attempt failed
    error: str | None
    attempts: int
    latency_s: float


class SQLAgent:
    def __init__(self, conn: sqlite3.Connection, model: str = DEFAULT_MODEL, client: OpenAI | None = None):
        self.conn = conn
        self.model = model
        self.client = client or get_client()
        system_prompt = f"{INSTRUCTIONS}\n\nDatabase schema:\n\n{build_schema_context(conn)}"
        self.history: list[dict] = [{"role": "system", "content": system_prompt}]

    def _complete(self, messages: list[dict]) -> str:
        response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0)
        return response.choices[0].message.content or ""

    def ask(self, question: str) -> AgentResult:
        start = time.perf_counter()
        messages = self.history + [{"role": "user", "content": question}]
        sql, df, error = "", None, None

        for attempt in range(1, MAX_RETRIES + 2):
            reply = self._complete(messages)
            sql = extract_sql(reply)
            try:
                df = query_db(self.conn, sql)
                error = None
                break
            except sqlite3.Error as e:
                error = str(e)
                # Self-correction: show the model its own SQL and the database error.
                messages += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"That query failed with: {error}\nReturn a corrected query."},
                ]

        # Remember only the final SQL + a small result preview, so follow-ups have context
        # without the history growing by whole result sets.
        outcome = df.head(HISTORY_PREVIEW_ROWS).to_string(index=False) if df is not None else f"Error: {error}"
        self.history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"```sql\n{sql}\n```\nResult preview:\n{outcome}"},
        ]
        if len(self.history) >= MAX_HISTORY_TURNS * 2 + 1:
            new_history = [self.history[0]]
            new_history.extend(self.history[-MAX_HISTORY_TURNS*2:])
            self.history = new_history
        return AgentResult(sql, df, error, attempt, time.perf_counter() - start)


def summarize(df: pd.DataFrame) -> str:
    """Human-readable answer built from the rows (no extra LLM call, so no added latency or cost)."""
    if df.empty:
        return "No rows returned."
    if df.shape == (1, 1):
        value = df.iat[0, 0]
        if isinstance(value, float):
            return f"{value:,.2f}"
        return f"{value:,}" if pd.api.types.is_number(value) else str(value)
    rows = df.round(2).to_dict(orient="records")  # no separators here: columns may be IDs
    return f"{len(rows)} rows: " + "; ".join(", ".join(f"{k}={v}" for k, v in r.items()) for r in rows)
