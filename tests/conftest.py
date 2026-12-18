import json
import sqlite3
from types import SimpleNamespace

import pytest


@pytest.fixture
def db_path(tmp_path):
    """A tiny SQLite database with a reserved-word table name and a column-docs folder next to it."""
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
        CREATE TABLE "order" (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT);
        INSERT INTO customer VALUES (1, 'Ana', 'Brno'), (2, 'Bo', 'Prague'), (3, 'Cy', 'Prague');
        INSERT INTO "order" VALUES (1, 1, 10.5, 'A'), (2, 2, 20.0, 'B'), (3, 2, 5.25, 'A');
        """
    )
    conn.commit()
    conn.close()
    docs = tmp_path / "database_description"
    docs.mkdir()
    (docs / "order.csv").write_text(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        'status,status,order status,text,"A: shipped, B: cancelled"\n'
    )
    return path


def tool_call(name: str, query: str, call_id: str = "call_1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps({"query": query})),
        model_dump=lambda: {
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps({"query": query})},
        },
    )


def response(content: str = "", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


class FakeClient:
    """Stands in for the OpenAI client: replays scripted responses and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)
