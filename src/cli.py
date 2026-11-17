"""CLI entry point. Run with: uv run cli (or python -m src.cli)"""

import argparse
import sys

from src.agent import DEFAULT_MODEL, SQLAgent
from src.utils import DEFAULT_DB_PATH, load_db

MAX_DISPLAY_ROWS = 20


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about a SQLite database in natural language.")
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="path to a SQLite database")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Fireworks model id")
    args = parser.parse_args()

    try:
        agent = SQLAgent(load_db(args.db), model=args.model)
    except (FileNotFoundError, RuntimeError) as e:  # missing database or API key
        sys.exit(f"Error: {e}")
    print(f"Connected to {args.db} using {args.model}")
    print("Ask a question (follow-ups welcome). Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            result = agent.ask(question)
        except Exception as e:  # API/network errors shouldn't kill the session
            print(f"Error: {e}\n")
            continue

        print(f"\nSQL:\n{result.sql}\n")
        if result.df is None:
            print(f"Query failed after {result.attempts} attempts: {result.error}")
        else:
            print(result.df.head(MAX_DISPLAY_ROWS).to_string(index=False))
            if len(result.df) > MAX_DISPLAY_ROWS:
                print(f"... ({len(result.df)} rows total)")
        print(f"\n({result.latency_s:.1f}s, {result.attempts} attempt(s))\n")


if __name__ == "__main__":
    main()
