"""Command-line entry point.

querious [--db PATH] [--docs DIR] [--model MODEL]   interactive session (default)
querious eval [...]                                 accuracy on the benchmark questions
querious bench [...]                                latency, cost and throughput under load
"""

import argparse
import sys
from pathlib import Path

from querious import __version__
from querious.agent import DEFAULT_MODEL, MAX_HISTORY_TURNS, Agent, AgentResult, Step
from querious.db import DEMO_DB_PATH, find_docs_dir, load_db

MAX_DISPLAY_ROWS = 20
SUBCOMMANDS = {"eval": "querious.eval", "bench": "querious.bench"}


def print_step(step: Step) -> None:
    """Show each tool call as it happens (web questions can take several seconds per step).

    Only the query and its row count: the table shown at the end is the answering query's result, so an
    exploratory query (like SELECT DISTINCT region) is never mistaken for the answer.
    """
    if step.tool == "web_search":
        print(f"\nSearch: {step.query}")
        for url in step.urls:
            print(f"  {url}")
    else:
        print(f"\nSQL: {step.query}")
        if step.df is not None:
            more = "more than " if step.df.attrs.get("truncated") else ""
            print(f"  -> {more}{len(step.df)} row(s)")
    if step.error:
        print(f"  Error: {step.error}")


def print_result(result: AgentResult) -> None:
    """The answering query (the one the model names, re-run by the agent), its rows, then the answer."""
    if result.sql and result.df is not None:
        print(f"\nAnswering query:\n{result.sql}\n")
        print(result.df.head(MAX_DISPLAY_ROWS).to_string(index=False))
        if len(result.df) > MAX_DISPLAY_ROWS:
            more = "more than " if result.df.attrs.get("truncated") else ""
            print(f"... ({more}{len(result.df)} rows total)")
    print(f"\n{result.answer or '(no answer)'}")
    print(f"\n({result.latency_s:.1f}s, {result.model_calls} model call(s), {len(result.steps)} tool call(s))\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="querious",
        description="Ask questions about a SQLite database in plain English. Querious writes the SQL, runs it "
        "read-only, and shows the query, the rows and a short answer.",
        epilog="Subcommands: 'querious eval --help' (benchmark accuracy), "
        "'querious bench --help' (latency under load).",
    )
    parser.add_argument("--db", default=str(DEMO_DB_PATH), help="path to a SQLite database (default: the demo DB)")
    parser.add_argument(
        "--docs",
        help="folder of per-table column-doc CSVs (default: database_description/ next to the DB, if present)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Fireworks model id")
    parser.add_argument(
        "--history", type=int, default=MAX_HISTORY_TURNS, help="previous turns kept for follow-up questions"
    )
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="disable web search, so nothing from the database can be sent to a search engine",
    )
    parser.add_argument("--version", action="version", version=f"querious {__version__}")
    return parser


def chat(argv: list[str]) -> None:
    args = build_parser().parse_args(argv)
    docs_dir = Path(args.docs) if args.docs else find_docs_dir(args.db)

    try:
        agent = Agent(
            load_db(args.db),
            model=args.model,
            docs_dir=docs_dir,
            max_history_turns=args.history,
            web_search_enabled=not args.no_web,
        )
    except (FileNotFoundError, RuntimeError) as e:  # missing database or API key
        sys.exit(f"Error: {e}")
    print(f"Connected to {args.db} using {args.model}" + (f" (column docs: {docs_dir})" if docs_dir else ""))
    if args.no_web:
        print("Web search is off.")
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
            result = agent.ask(question, on_step=print_step)
        except Exception as e:  # API/network errors shouldn't kill the session
            print(f"Error: {e}\n")
            continue

        print_result(result)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in SUBCOMMANDS:
        import importlib

        importlib.import_module(SUBCOMMANDS[argv[0]]).main(argv[1:])
    else:
        chat(argv)


if __name__ == "__main__":
    main()
