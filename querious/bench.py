"""Performance under load: startup time, latency (end-to-end and per component), calls, tokens,
estimated cost, throughput and errors at several concurrency levels.

Run with: querious bench [--concurrency 1,4,8] [--repeat 1] [--web] [--model MODEL]
Writes a JSON report (every question's raw measurements) to results/ and prints a summary per level.

Measurement is done from the outside, without changing the agent: the agent gets an OpenAI client
wrapper that times each model call and records its token usage, and a subclass that times each tool call.
Each simulated user is a thread with its own database connection (sqlite3 connections can't be shared
across threads) and a fresh agent per question, like the eval.
"""

import argparse
import json
import logging
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import openai

from querious.agent import DEFAULT_MODEL, Agent, get_client
from querious.db import DEMO_DB_PATH, PROJECT_ROOT, find_docs_dir, load_db
from querious.eval import DEFAULT_QUESTIONS, results_path

# Questions that need outside facts, so they exercise web_search (not scored: there is no gold answer).
WEB_QUESTIONS = [
    "Which districts had a 1996 unemployment rate above the Czech national rate for that year?",
    "Which three districts have the highest share of loans in default? Look up what was happening economically "
    "in those districts in the mid-1990s, then list their defaulted loans.",
]
STARTUP_RUNS = 3
# Fireworks serverless list prices for the default model, USD per 1M tokens, at the time of measurement.
# Override with --price-in/--price-out for other models or updated pricing.
PRICE_IN_PER_M = 0.30
PRICE_OUT_PER_M = 1.20

# Runs in a fresh Python process, so imports are cold like a real `querious` launch.
STARTUP_SCRIPT = """
import json, time
t0 = time.perf_counter()
import querious.cli  # everything the CLI imports: openai, pandas, ddgs, ...
t1 = time.perf_counter()
from querious.agent import Agent
from querious.db import DEMO_DB_PATH, find_docs_dir, load_db
conn = load_db()
t2 = time.perf_counter()
Agent(conn, docs_dir=find_docs_dir(DEMO_DB_PATH))  # builds the schema prompt and the API client
t3 = time.perf_counter()
print(json.dumps({"imports_s": t1 - t0, "load_db_s": t2 - t1, "agent_init_s": t3 - t2}))
"""


# ---------- instrumentation ----------


@dataclass
class QuestionRecord:
    """Everything measured for one question."""

    kind: str  # "db" (database-only benchmark question) or "web"
    question: str
    concurrency: int
    latency_s: float = 0.0
    llm_s: float = 0.0  # time inside model calls
    sql_s: float = 0.0
    search_s: float = 0.0
    model_calls: int = 0
    llm_call_latencies: list[float] = field(default_factory=list)
    sql_calls: int = 0
    search_calls: int = 0
    sql_errors: int = 0
    search_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None  # the question failed outright (exception out of the agent)
    error_type: str | None = None  # "rate_limit" | "api_error" | "other"


class TimedCompletions:
    """Stands in for client.chat.completions: times each call and records token usage."""

    def __init__(self, inner, recorder: "Recorder"):
        self.inner = inner
        self.recorder = recorder

    def create(self, **kwargs):
        start = time.perf_counter()
        response = self.inner.create(**kwargs)
        elapsed = time.perf_counter() - start
        rec = self.recorder.current
        rec.llm_s += elapsed
        rec.model_calls += 1
        rec.llm_call_latencies.append(elapsed)
        if response.usage:
            rec.prompt_tokens += response.usage.prompt_tokens or 0
            rec.completion_tokens += response.usage.completion_tokens or 0
        return response


class TimedClient:
    """Minimal stand-in for the OpenAI client: the agent only uses client.chat.completions.create."""

    def __init__(self, inner, recorder: "Recorder"):
        self.chat = type("Chat", (), {})()
        self.chat.completions = TimedCompletions(inner.chat.completions, recorder)


class Recorder:
    """Points at the record of the question a worker is currently answering."""

    current: QuestionRecord


class TimedAgent(Agent):
    """The real agent with each tool call timed."""

    def __init__(self, *args, recorder: Recorder, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorder = recorder

    def _run_tool(self, name, args):
        start = time.perf_counter()
        step, text = super()._run_tool(name, args)
        elapsed = time.perf_counter() - start
        rec = self.recorder.current
        if name == "web_search":
            rec.search_s += elapsed
            rec.search_calls += 1
            rec.search_errors += step.error is not None
        else:
            rec.sql_s += elapsed
            rec.sql_calls += 1
            rec.sql_errors += step.error is not None
        return step, text


class RetryCounter(logging.Handler):
    """The OpenAI SDK retries 429s and 5xx errors itself (2 retries, with backoff), so those errors
    only show up as extra latency. Count its "Retrying request" log lines to make them visible."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.count = 0

    def emit(self, record):  # Handler.handle() already holds the handler's lock around emit()
        if "Retrying request" in record.getMessage():
            self.count += 1


# ---------- measurements ----------


def measure_startup() -> dict:
    """Median over a few fresh processes. Wall time includes starting the Python interpreter."""
    runs = []
    for _ in range(STARTUP_RUNS):
        start = time.perf_counter()
        out = subprocess.run([sys.executable, "-c", STARTUP_SCRIPT], capture_output=True, text=True, check=True)
        phases = json.loads(out.stdout.strip().splitlines()[-1])
        phases["process_wall_s"] = time.perf_counter() - start
        runs.append(phases)
    return {k: statistics.median(r[k] for r in runs) for k in runs[0]}


def run_level(questions: list[tuple[str, str]], concurrency: int, model: str, base_client) -> tuple[list, float, int]:
    """Answer every question with `concurrency` simulated users working through a shared queue."""
    lock = threading.Lock()
    queue = list(questions)
    records: list[QuestionRecord] = []

    def worker():
        conn = load_db()  # one connection per thread
        docs_dir = find_docs_dir(DEMO_DB_PATH)
        recorder = Recorder()
        client = TimedClient(base_client, recorder)
        while True:
            with lock:
                if not queue:
                    return
                kind, question = queue.pop(0)
            rec = QuestionRecord(kind=kind, question=question, concurrency=concurrency)
            recorder.current = rec
            # Fresh history per question, like the eval.
            agent = TimedAgent(conn, model=model, client=client, recorder=recorder, docs_dir=docs_dir)
            start = time.perf_counter()
            try:
                agent.ask(question)
            except openai.RateLimitError as e:  # still rate limited after the SDK's own retries
                rec.error, rec.error_type = str(e), "rate_limit"
            except openai.APIError as e:
                rec.error, rec.error_type = str(e), "api_error"
            except Exception as e:
                rec.error, rec.error_type = str(e), "other"
            rec.latency_s = time.perf_counter() - start
            with lock:
                records.append(rec)
                done = len(records)
            status = f"ERROR ({rec.error_type})" if rec.error else "ok"
            print(f"  [{done}/{len(questions)}] {rec.latency_s:5.1f}s  {status}  {question[:60]}", flush=True)

    retries = RetryCounter()
    logging.getLogger("openai").addHandler(retries)
    logging.getLogger("openai").setLevel(logging.INFO)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for future in [pool.submit(worker) for _ in range(concurrency)]:
            future.result()
    wall = time.perf_counter() - start
    logging.getLogger("openai").removeHandler(retries)
    return records, wall, retries.count


# ---------- reporting ----------


def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile (no interpolation), fine for small samples."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(p / 100 * len(ordered)) - 1))]


def summarize(
    records: list[QuestionRecord], price_in: float = PRICE_IN_PER_M, price_out: float = PRICE_OUT_PER_M
) -> dict:
    ok = [r for r in records if not r.error]
    lat = [r.latency_s for r in ok]
    llm_calls = [x for r in ok for x in r.llm_call_latencies]
    mean = lambda f: statistics.mean(f(r) for r in ok) if ok else 0.0  # noqa: E731
    return {
        "questions": len(records),
        "failed": len(records) - len(ok),
        "failed_by_type": {t: sum(r.error_type == t for r in records) for t in ("rate_limit", "api_error", "other")},
        "latency_p50_s": pct(lat, 50),
        "latency_p95_s": pct(lat, 95),
        "latency_max_s": max(lat, default=0.0),
        "mean_llm_s": mean(lambda r: r.llm_s),
        "mean_sql_s": mean(lambda r: r.sql_s),
        "mean_search_s": mean(lambda r: r.search_s),
        "mean_other_s": mean(lambda r: r.latency_s - r.llm_s - r.sql_s - r.search_s),
        "llm_call_p50_s": pct(llm_calls, 50),
        "llm_call_p95_s": pct(llm_calls, 95),
        "mean_model_calls": mean(lambda r: r.model_calls),
        "mean_tool_calls": mean(lambda r: r.sql_calls + r.search_calls),
        "mean_prompt_tokens": mean(lambda r: r.prompt_tokens),
        "mean_completion_tokens": mean(lambda r: r.completion_tokens),
        "mean_cost_usd": mean(lambda r: (r.prompt_tokens * price_in + r.completion_tokens * price_out) / 1e6),
        "sql_errors": sum(r.sql_errors for r in records),
        "search_errors": sum(r.search_errors for r in records),
        "search_calls": sum(r.search_calls for r in records),
    }


def print_summary(concurrency: int, kind: str, s: dict, wall_s: float | None, retries: int | None) -> None:
    print(f"\n== concurrency {concurrency}, {kind} questions ==")
    print(f"  questions        {s['questions']}  (failed {s['failed']}: {s['failed_by_type']})")
    if wall_s is not None:
        print(f"  throughput       {s['questions'] / wall_s:.2f} questions/s  ({wall_s:.1f}s wall for this level)")
        print(f"  SDK retries      {retries}  (429/5xx retried by the OpenAI SDK; adds latency)")
    print(
        f"  latency          P50 {s['latency_p50_s']:.2f}s  P95 {s['latency_p95_s']:.2f}s  "
        f"max {s['latency_max_s']:.2f}s"
    )
    print(
        f"  where time goes  LLM {s['mean_llm_s']:.2f}s  SQL {s['mean_sql_s']:.3f}s  "
        f"search {s['mean_search_s']:.2f}s  other {s['mean_other_s']:.3f}s  (mean per question)"
    )
    print(f"  per model call   P50 {s['llm_call_p50_s']:.2f}s  P95 {s['llm_call_p95_s']:.2f}s")
    print(
        f"  per question     {s['mean_model_calls']:.1f} model calls, {s['mean_tool_calls']:.1f} tool calls, "
        f"{s['mean_prompt_tokens']:,.0f} prompt + {s['mean_completion_tokens']:,.0f} completion tokens"
    )
    print(f"  est. cost        ${s['mean_cost_usd']:.5f} per question  (${s['mean_cost_usd'] * 1000:.2f} per 1k)")
    print(f"  tool errors      SQL {s['sql_errors']}, search {s['search_errors']} of {s['search_calls']} searches")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="querious bench", description="Measure the agent's performance under load.")
    parser.add_argument("--concurrency", default="1,4,8", help="comma-separated numbers of simultaneous users")
    parser.add_argument("--repeat", type=int, default=1, help="times to run the question set at each level")
    parser.add_argument("--web", action="store_true", help="also run the 2 web-search questions (slow)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--price-in", type=float, default=PRICE_IN_PER_M, help="USD per 1M prompt tokens")
    parser.add_argument("--price-out", type=float, default=PRICE_OUT_PER_M, help="USD per 1M completion tokens")
    args = parser.parse_args(argv)
    levels = [int(c) for c in args.concurrency.split(",")]

    with open(DEFAULT_QUESTIONS) as f:
        questions = [("db", q["question"]) for q in json.load(f)]
    if args.web:
        questions += [("web", q) for q in WEB_QUESTIONS]
    questions *= args.repeat

    print(f"Startup (median of {STARTUP_RUNS} fresh processes)...")
    startup = measure_startup()
    print(
        f"  imports {startup['imports_s']:.2f}s  load_db {startup['load_db_s']:.3f}s  "
        f"agent init {startup['agent_init_s']:.3f}s  | process wall {startup['process_wall_s']:.2f}s "
        "(includes Python startup)"
    )

    base_client = get_client()  # shared: the OpenAI client is thread-safe and pools connections
    output = {"model": args.model, "startup": startup, "levels": []}
    for concurrency in levels:
        print(f"\nRunning {len(questions)} questions with {concurrency} concurrent user(s)...")
        records, wall, retries = run_level(questions, concurrency, args.model, base_client)
        level = {"concurrency": concurrency, "wall_s": wall, "sdk_retries": retries, "summary": {}}
        prices = (args.price_in, args.price_out)
        level["summary"]["all"] = summarize(records, *prices)
        print_summary(concurrency, "all", level["summary"]["all"], wall, retries)
        if args.web:  # db and web questions behave very differently, so also report them separately
            for kind in ("db", "web"):
                subset = [r for r in records if r.kind == kind]
                level["summary"][kind] = summarize(subset, *prices)
                print_summary(concurrency, kind, level["summary"][kind], None, None)
        level["questions"] = [asdict(r) for r in records]
        output["levels"].append(level)

    print(f"\n== latency vs load ==\n  {'users':>5}  {'P50':>6}  {'P95':>6}  {'q/s':>5}  {'failed':>6}  {'retries':>7}")
    for level in output["levels"]:
        s = level["summary"]["all"]
        print(
            f"  {level['concurrency']:>5}  {s['latency_p50_s']:>5.2f}s  {s['latency_p95_s']:>5.2f}s  "
            f"{s['questions'] / level['wall_s']:>5.2f}  {s['failed']:>6}  {level['sdk_retries']:>7}"
        )

    out = results_path("bench", args.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2))
    print(f"\nWrote {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
