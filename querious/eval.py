"""Accuracy eval: run the agent on a benchmark file and score its result rows against gold SQL results.

Run with: querious eval [--questions FILE] [--db PATH] [--model MODEL] [--baseline]
Prints per-question PASS/FAIL, accuracy and latency, and writes a JSON report to results/.

A benchmark file is a JSON list of {"id", "question", "gold_sql", "expected_result", ...}.
The bundled one, benchmarks/financial.json, has 10 questions over the demo database in 3 difficulty tiers.
"""

import argparse
import json
import re
import sqlite3
import statistics
import time
from datetime import datetime
from pathlib import Path

from querious.agent import DEFAULT_MODEL, Agent, get_client
from querious.db import DEMO_DB_PATH, PROJECT_ROOT, find_docs_dir, load_db, query_db

DEFAULT_QUESTIONS = PROJECT_ROOT / "benchmarks" / "financial.json"
RESULTS_DIR = PROJECT_ROOT / "results"


def normalize(rows: list[dict], ordered: bool) -> list[tuple]:
    """Compare on values only (column aliases don't matter); round floats; ignore row order unless ORDER BY."""
    tuples = [tuple(round(v, 2) if isinstance(v, float) else v for v in row.values()) for row in rows]
    return tuples if ordered else sorted(tuples, key=str)


def is_correct(rows: list[dict], expected: list[dict], gold_sql: str) -> bool:
    ordered = "ORDER BY" in gold_sql.upper()
    return normalize(rows, ordered) == normalize(expected, ordered)


def extract_fenced_sql(text: str) -> str:
    """Pull the SQL out of a ``` block (```sql or bare); fall back to the raw text."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (match.group(1) if match else text).strip().rstrip(";")


def run_baseline(client, model: str, conn: sqlite3.Connection, question: str):
    """The naive approach Querious is compared against: a one-line prompt, no schema, no retries."""
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": f"Convert this question to SQL:\n{question}"}],
        temperature=0,
    )
    sql = extract_fenced_sql(response.choices[0].message.content or "")
    try:
        df = query_db(conn, sql)
    except sqlite3.Error:
        df = None
    return sql, df, time.perf_counter() - start


def results_path(kind: str, model: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return RESULTS_DIR / f"{kind}-{model.rsplit('/', 1)[-1]}-{stamp}.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="querious eval", description="Score the agent on a benchmark file.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="benchmark JSON file")
    parser.add_argument("--db", default=str(DEMO_DB_PATH), help="database the benchmark runs against")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--baseline", action="store_true", help="also run a naive schema-less prompt for comparison")
    args = parser.parse_args(argv)

    conn = load_db(args.db)
    docs_dir = find_docs_dir(args.db)
    client = get_client()
    with open(args.questions) as f:
        questions = json.load(f)
    report, correct, latencies = [], 0, []
    baseline_correct, baseline_latencies = 0, []

    for q in questions:
        # Fresh agent per question: benchmark questions are independent, so no shared history.
        result = Agent(conn, model=args.model, client=client, docs_dir=docs_dir).ask(q["question"])
        rows = result.df.to_dict(orient="records") if result.df is not None else []
        ok = result.df is not None and is_correct(rows, q["expected_result"], q["gold_sql"])
        correct += ok
        latencies.append(result.latency_s)
        entry = {
            "id": q["id"],
            "question": q["question"],
            "pass": bool(ok),
            "sql": result.sql,
            # The answer ends with the answering query, which is already in "sql".
            "answer": re.sub(r"```sql.*?```", "", result.answer, flags=re.DOTALL).strip() or f"Error: {result.error}",
            "latency_s": round(result.latency_s, 3),
            "model_calls": result.model_calls,
        }
        tier = f" (tier {q['tier']})" if "tier" in q else ""
        line = f"{q['id']}{tier}: {'PASS' if ok else 'FAIL'}  {result.latency_s:.1f}s  model_calls={result.model_calls}"

        if args.baseline:
            b_sql, b_df, b_latency = run_baseline(client, args.model, conn, q["question"])
            b_ok = b_df is not None and is_correct(b_df.to_dict(orient="records"), q["expected_result"], q["gold_sql"])
            baseline_correct += b_ok
            baseline_latencies.append(b_latency)
            entry["baseline"] = {"pass": bool(b_ok), "sql": b_sql, "sql_error": b_df is None}
            line += f"  | baseline: {'PASS' if b_ok else 'FAIL' if b_df is not None else 'SQL ERROR'}"
        searches = [s.query for s in result.steps if s.tool == "web_search"]
        if searches:  # benchmark questions are database-only, so a search here is worth seeing
            line += f"  searched={searches}"
        print(line)
        report.append(entry)

    n = len(questions)
    summary = {
        "model": args.model,
        "questions_file": str(args.questions),
        "correct": correct,
        "total": n,
        "latency_p50_s": statistics.median(latencies),
        "latency_max_s": max(latencies),
    }
    print(f"\nModel: {args.model}")
    print(f"Agent:    {correct}/{n} correct, P50 {summary['latency_p50_s']:.2f}s, max {summary['latency_max_s']:.2f}s")
    if args.baseline:
        summary["baseline_correct"] = baseline_correct
        summary["baseline_latency_p50_s"] = statistics.median(baseline_latencies)
        print(f"Baseline: {baseline_correct}/{n} correct, P50 {summary['baseline_latency_p50_s']:.2f}s")

    out = results_path("eval", args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "questions": report}, indent=2, default=str))
    print(f"Wrote {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
