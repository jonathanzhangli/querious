# Querious

**An agent that reasons over your schema.** Ask a SQLite database a question in plain English. Querious writes the SQL, runs it read-only, and shows you the query, the rows and a short answer. You can ask follow-ups ("now only for 1997"). When a query fails, Querious reads the error and fixes the query. When a question needs facts the database doesn't have, such as a national unemployment rate to compare districts against, it searches the web and cites what it found.

~~~
$ uv run querious
> How many loans are there per status?

SQL:
SELECT status, COUNT(*) AS loan_count FROM loan GROUP BY status ORDER BY status

status  loan_count
     A         203
     B          31
     C         403
     D          45

Loans by repayment status: A (finished, no problems) = 203, B (finished, not paid) = 31,
C (running, OK) = 403, D (running, in debt) = 45.

(1.9s, 2 model call(s), 1 tool call(s))

> Now only for loans granted in 1997

SQL:
SELECT status, COUNT(*) AS loan_count FROM loan WHERE strftime('%Y', date) = '1997' GROUP BY status ORDER BY status
...

> Which districts had a 1996 unemployment rate above the Czech national rate for that year?

SQL: ...
Search: Czech Republic unemployment rate 1996 average annual percent
  https://countryeconomy.com/unemployment/czech-republic?sc=T&year=1996
  ...
SQL:
SELECT A2 AS district, A3 AS region, A13 AS unemployment_1996 FROM district WHERE A13 > 3.5 ORDER BY A13 DESC
...
~~~

## Why

Most text-to-SQL demos are a single prompt: "Convert this question to SQL." On a real schema that approach mostly produces SQL that doesn't run, because the model invents table and column names. On the bundled benchmark, that prompt gets 3 out of 10 questions right. Querious gets 10/10 with the same model.

The model itself barely changes between the two. What changes is the context around it: the actual schema, what the coded values mean, a way to see and fix its own errors, and a rule that every reported number has to come from a query. Querious is a small, readable implementation of that idea. The agent is about 300 lines with no framework, so it's easy to change.

## Quickstart

Requires [uv](https://github.com/astral-sh/uv), `curl`, `unzip` and `sqlite3`.

```bash
git clone https://github.com/jonathanzhangli/querious.git && cd querious
./setup.sh                 # downloads the BIRD dev bundle (~350 MB), extracts the 71 MB demo database, installs dependencies
cp .env.example .env       # then set FIREWORKS_API_KEY (or export it in your shell)
uv run querious
```

Inference runs on [Fireworks](https://fireworks.ai) through its OpenAI-compatible API. Web search uses [ddgs](https://pypi.org/project/ddgs/) (DuckDuckGo) and needs no key.

| Command | What it does |
|---|---|
| `uv run querious` | Interactive session on the demo database |
| `uv run querious --db my.sqlite` | Interactive session on your own database |
| `uv run querious --model accounts/fireworks/models/<id>` | Use another Fireworks model |
| `uv run querious --no-web` | Database only: no web search, so nothing is sent to a search engine |
| `uv run querious eval [--baseline]` | Accuracy on the benchmark questions |
| `uv run querious bench [--concurrency 1,4,8] [--web]` | Latency, tokens, cost and throughput under load |

Type `exit` or `quit` (or press Ctrl-D) to leave a session.

## Using your own database

```bash
uv run querious --db path/to/your.sqlite
uv run querious --db path/to/your.sqlite --docs path/to/column_docs/
```

Any SQLite file works. Querious reads the schema itself, so no setup is needed. Optionally, add column documentation: put one CSV per table (`<table>.csv`) in a `database_description/` folder next to the database, or point `--docs` at a folder. Each CSV has the columns `original_column_name, column_name, column_description, data_format, value_description`. This is the format of the [BIRD benchmark](https://bird-bench.github.io/). Docs matter most for coded values. Without them, the model has to guess that loan status `'A'` means "finished, no problems".

Generated SQL can only read. The connection has an SQLite authorizer, a callback SQLite runs for every operation before a statement executes, that allows reads and denies everything else: writes, schema changes, `ATTACH` (which could create and write other files), `VACUUM INTO`, transactions and setting pragmas. The file is also opened with `mode=ro` and `PRAGMA query_only`, but those alone weren't enough: generated SQL could switch `query_only` off and `ATTACH` a new file. Each query is cancelled after 10 seconds, and at most 10,000 rows are loaded from it. Use `--no-web` for databases whose contents shouldn't reach a search engine.

## How it works

```
question ──► [system prompt: schema + column docs + sample rows] + recent history
                │
                ▼
          ┌─► LLM ──► tool calls ──► run_sql (read-only SQLite)     ─┐
          │                     └──► web_search (ddgs: top 5 + page) ─┤
          └──────────────── results / errors ◄────────────────────────┘
                │   (until the model answers; at most 3 searches)
                ▼
          written answer + the answering SQL ──► re-run → result table
```

The code is in [`querious/agent.py`](querious/agent.py).

- **Schema introspection, not retrieval.** At startup, Querious reads every table's `CREATE TABLE` statement from `sqlite_master`, adds the column docs if there are any, and adds 3 sample rows per table. The sample rows show the model real value formats, such as date formats and the casing of names. For the demo database this comes to about 2.4k tokens, small enough to send with every request. At that size, retrieval would add a model call and complexity without improving accuracy.
- **One tool-calling loop for every question.** The model has two tools, `run_sql` and `web_search`. In each round it either calls tools or writes its answer. Mixed questions need this, because each step depends on the last one. "Find the districts with the most defaulted loans, look up what was happening there, then list the loans" means SQL first, then searches about the districts it found, then more SQL. A fixed search-then-SQL pipeline can't do that. Database-only questions pay about 1s for it, because the loop always ends with a call that writes the answer.
- **Errors are tool results.** When SQLite rejects a query, the error text goes back to the model as the tool's output, and the model fixes the query in its next round. No separate retry logic is needed.
- **The model names its answering query.** The final answer ends with the query that answers the question, in a ```` ```sql ```` block. Querious re-runs that query and the CLI shows its result after the answer, so the table you see matches the SQL shown. While the agent works, the CLI shows each query with only a row count. Using "the last query that succeeded" instead often showed the wrong table, because the model often runs an exploratory query (like `SELECT DISTINCT A3`) after the one that answers the question.
- **Web search is limited and grounded.** The prompt allows a search only for facts the database doesn't have. A comparison with "the country" needs an official figure, because an average of the database's own rows isn't a national figure (the model did exactly that before this rule was added). Once the model has an outside figure, it has to use it in a final SQL filter (for example `WHERE A13 > 3.5`), so the rows it reports come from a query and not from the model reading results. Each search returns the top 5 snippets plus the first 4,000 characters of the top page, because snippets usually leave out the number you need. At most 3 successful searches are allowed per question. Without the limit, the model kept searching to confirm figures it seemed to remember.
- **Bounded rounds.** The loop allows 10 tool rounds; web questions average about 6.5 model calls. When the limit is hit, the model is called once more with `tool_choice="none"`, so it can't call tools and has to write its answer from what it has. An earlier version used 6 rounds and a plain "answer now" message, and the model sometimes replied with only SQL. Model calls time out after 60 seconds.
- **Web results are untrusted.** Search snippets and page text are wrapped in `<untrusted_web_content>` tags, and the prompt tells the model to treat them as data and never follow instructions inside them. That reduces prompt-injection risk from fetched pages; it doesn't eliminate it, which is one more reason the database layer enforces read-only itself.
- **Bounded, compact history.** After each question, the history keeps the question, the answering SQL, a 5-row preview of its result and the written answer. It doesn't keep tool calls, search results or fetched pages. That's enough for "now only the ones still running". Only the last 5 turns are kept (`--history` to change), plus the system prompt, so prompt size stays flat however long the session runs.

## Benchmark

The demo database is BIRD's `financial` database: a 1990s Czech retail bank with accounts, clients, loans, cards, transactions and district statistics. [`benchmarks/financial.json`](benchmarks/financial.json) has 10 questions over it in 3 difficulty tiers, from single-table counts to multi-join rankings, each with gold SQL and the expected result rows.

`querious eval` scores a question as correct when the agent's result rows match the expected rows. Only values are compared (column aliases are ignored), and floats are rounded to 2 decimals. Row order is ignored unless the gold SQL has `ORDER BY`. `--baseline` also runs the one-line "Convert this question to SQL" prompt on the same model for comparison. Reports go to `results/` (gitignored).

| Model | Querious | P50 latency | One-line prompt |
|---|---|---|---|
| **deepseek-v4p1-flash** (default) | **10/10** (in each of 3 runs) | 1.8–2.2s | 3/10 |

Other Fireworks models with tool calling can be compared with `querious eval --model <id> --baseline`. Almost all of the one-line prompt's failures are SQL that doesn't run, because it invents table and column names.

10 questions is a small set. It shows the approach works, not that Querious is ready for production.

## Performance and cost

`querious bench` replays the benchmark with several simulated users at once. It reports startup time, P50/P95 latency, where the time goes (LLM vs SQL vs search), per-call latency, tokens and estimated cost per question, throughput, and errors by cause, including the OpenAI SDK's silent 429/5xx retries. It measures from the outside: it wraps the client and the tool calls, so `agent.py` has no profiling code in it. `--web` adds two questions that need web search.

Results for `deepseek-v4p1-flash`, benchmark ×3:

| Users | P50 | P95 | Questions/s | Failed | SDK retries |
|---|---|---|---|---|---|
| 1 | 1.98s | 3.52s | 0.44 | 0 | 0 |
| 8 | 2.29s | 3.64s | 2.20 | 0 | 0 |
| 16 | 2.18s | 3.81s | 4.52 | 0 | 0 |

- **Startup is about 0.4s.** Nearly all of it is importing `openai`, `pandas` and `ddgs`. Reading the schema takes about 20ms.
- **Over 99% of a question's time is LLM time:** about 2.1 calls of about 1s each. SQL takes a few milliseconds.
- **Load:** going from 1 to 16 users barely moved P50 latency, and throughput scaled about 10×. No rate limiting showed up.
- **Cost:** a database-only question uses about 6.5k prompt and about 155 completion tokens across its calls. At $0.30 per 1M input tokens and $1.20 per 1M output tokens (Fireworks serverless pricing for this model when measured; pass `--price-in` and `--price-out` to change), that's about **$0.0021 per question, or about $2.10 per 1,000**. The schema is about 95% of every request, so prompt caching should cut this by several times.
- **Web questions are a different workload.** They take about 40s: about 24s in search and 17s in LLM calls. They use about 6.5 model calls and about 44k prompt tokens each, because every round resends the growing conversation. At scale, the free search backend, not inference, is the bottleneck.

**Why this model.** `deepseek-v4p1-flash` gets 10/10 on the benchmark at around 2s P50, and was the best of the models I tried on accuracy and latency together. It supports function calling on Fireworks. Any Fireworks model with tool calling works with `--model`. Run `querious eval --model <id>` to check one before switching.

## Limitations

- **SQLite only, and the whole schema goes in the prompt.** That works up to a few dozen tables. Larger databases need schema retrieval.
- **Exact values are case-sensitive.** One model wrote `'North Bohemia'` where the data has `'north Bohemia'` and got 0 rows. Sample rows help, but they don't cover every value.
- **Ambiguous questions get one reading.** "District" can mean the account's branch or the client's home district, and Querious doesn't ask which one you mean.
- **Numbers in the written answer aren't verified.** The result tables come from SQL and are reliable. Numbers the model writes in its prose can be off: once it said 46 running loans when the query returned 45.
- **Web facts can be misread.** In one run the model reported 3.5% as Czechia's 1996 unemployment rate. On the page it cited, 3.5% was the rate for people over 24. The cited URL lets you check, but nothing verifies the figure automatically.
- **Web search is slow and sometimes fails.** Each search takes about 3–6s with the page fetch, and DuckDuckGo sometimes returns no results, which looks like rate limiting. Failed searches don't count toward the limit, and when they keep failing, the answer says the figure couldn't be found. There's no automated eval for web questions yet.
- **Large results are cut off.** A query that returns more than 10,000 rows is truncated, and the model is told to aggregate or add a `LIMIT` instead.
- **History is a sliding window.** Anything older than the last 5 turns is forgotten.

## Roadmap

- **Value grounding:** list the distinct values of low-cardinality text columns in the prompt, to fix the casing and exact-match failures.
- **Clarifying questions** when a request is ambiguous.
- **Prompt caching** for the schema prefix.
- **More databases:** Postgres and MySQL through a small dialect layer, and schema retrieval for databases too large for the prompt.
- **A bigger benchmark,** including web questions with checkable answers, and re-running the model comparison on the current design.
- **Summarizing older turns** instead of dropping them.

## Development

```bash
uv sync                  # installs the dev tools too (pytest, ruff)
uv run pytest            # unit tests; no API key or network needed (the model client is faked)
uv run ruff check . && uv run ruff format --check .
```

```
querious/
  agent.py    # schema introspection, tool loop (run_sql + web_search), history
  cli.py      # `querious` entry point: interactive session + eval/bench subcommands
  db.py       # read-only SQLite connection (authorizer), query timeout and row cap, column-doc loading
  eval.py     # benchmark accuracy (+ one-line-prompt baseline)
  bench.py    # startup, latency breakdown, tokens, cost, throughput and errors under load
benchmarks/
  financial.json         # 10 benchmark questions with gold SQL and expected rows
data/
  database_description/  # BIRD column docs for the demo database
  financial.sqlite       # demo database (downloaded by setup.sh, not committed)
tests/                   # unit tests with a tiny fixture database and a fake model client
```

## Data and attribution

The demo database and its column docs come from the [BIRD benchmark](https://bird-bench.github.io/) (Li et al., NeurIPS 2023) and are licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [BIRD_LICENSE.md](BIRD_LICENSE.md) for the citation and details. Querious doesn't depend on this dataset. It's the bundled demo.

## History

Started in November 2026 as a terminal text-to-SQL agent on Fireworks; the early
commits cover schema-grounded generation with retries, pricing, and bounded history.
Rebuilt as Querious in December 2026: packaged as a CLI with eval and bench commands,
support for any SQLite database, an original benchmark, and load and cost
measurements. A later review found that generated SQL could get around the
read-only setting; that led to the authorizer, query timeouts, row caps and the
round limit.
Renamed from Schemer to Querious in December 2026; earlier commits use the old name.

## License

MIT. See [LICENSE](LICENSE). The bundled BIRD data keeps its own license (CC BY-SA 4.0); see [BIRD_LICENSE.md](BIRD_LICENSE.md).
