"""Evaluate the agent (and a naive baseline prompt) on the dev questions.

Run with: uv run eval [--model MODEL] [--baseline]
Writes dev_answers.json and prints accuracy + latency.
"""

import argparse
import json
import sqlite3
import statistics
import time

from src.agent import DEFAULT_MODEL, SQLAgent, extract_sql, get_client, summarize
from src.utils import load_db, query_db

QUESTIONS_PATH = "data/dev_questions_with_answers.json"
ANSWERS_PATH = "dev_answers.json"


def normalize(rows: list[dict], ordered: bool) -> list[tuple]:
    """Compare on values only (column aliases don't matter); round floats; ignore row order unless ORDER BY."""
    tuples = [tuple(round(v, 2) if isinstance(v, float) else v for v in row.values()) for row in rows]
    return tuples if ordered else sorted(tuples, key=str)


def is_correct(rows: list[dict], expected: list[dict], gold_sql: str) -> bool:
    ordered = "ORDER BY" in gold_sql.upper()
    return normalize(rows, ordered) == normalize(expected, ordered)


def run_baseline(client, model: str, conn: sqlite3.Connection, question: str):
    """The naive approach: no schema, no retries."""
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"Convert this question to SQL:\n{question}"}],
        temperature=0,
    )
    sql = extract_sql(response.choices[0].message.content or "")
    try:
        df = query_db(conn, sql)
    except sqlite3.Error:
        df = None
    return sql, df, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--baseline", action="store_true", help="also run a naive baseline prompt")
    args = parser.parse_args()

    conn = load_db()
    client = get_client()
    with open(QUESTIONS_PATH) as f:
        questions = json.load(f)
    answers, correct, latencies = {}, 0, []
    baseline_correct, baseline_latencies = 0, []

    for q in questions:
        # Fresh agent per question: dev questions are independent, so no shared history.
        result = SQLAgent(conn, model=args.model, client=client).ask(q["question"])
        rows = result.df.to_dict(orient="records") if result.df is not None else []
        ok = result.df is not None and is_correct(rows, q["expected_result"], q["gold_sql"])
        correct += ok
        latencies.append(result.latency_s)
        answers[q["id"]] = {
            "sql": result.sql,
            "answer": summarize(result.df) if result.df is not None else f"Error: {result.error}",
        }
        line = f"{q['id']} (tier {q['tier']}): {'PASS' if ok else 'FAIL'}  {result.latency_s:.1f}s  attempts={result.attempts}"

        if args.baseline:
            _, b_df, b_latency = run_baseline(client, args.model, conn, q["question"])
            b_ok = b_df is not None and is_correct(b_df.to_dict(orient="records"), q["expected_result"], q["gold_sql"])
            baseline_correct += b_ok
            baseline_latencies.append(b_latency)
            line += f"  | baseline: {'PASS' if b_ok else 'FAIL' if b_df is not None else 'SQL ERROR'}"
        print(line)

    with open(ANSWERS_PATH, "w") as f:
        json.dump(answers, f, indent=2)

    n = len(questions)
    print(f"\nModel: {args.model}")
    print(f"Agent:    {correct}/{n} correct, P50 {statistics.median(latencies):.2f}s, max {max(latencies):.2f}s")
    if args.baseline:
        print(f"Baseline: {baseline_correct}/{n} correct, P50 {statistics.median(baseline_latencies):.2f}s")
    print(f"Wrote {ANSWERS_PATH}")


if __name__ == "__main__":
    main()
