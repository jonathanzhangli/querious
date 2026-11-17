# Text-to-SQL CLI on Fireworks

An interactive terminal agent that turns natural-language questions into SQL, runs them against a SQLite database, and shows the SQL along with the results. It handles follow-up questions and recovers from SQL errors automatically.

**Results on the 10 dev questions:** 10/10 correct, P50 latency 0.9s end-to-end, about $0.0009 per query (`deepseek-v4p1-flash`).

## Setup

Requires [uv](https://github.com/astral-sh/uv), `curl`, `unzip`, `sqlite3`.

```bash
./setup.sh                                   # downloads data/financial.sqlite and installs dependencies
echo 'FIREWORKS_API_KEY=<your-key>' > .env   # or: export FIREWORKS_API_KEY=<your-key>
```

| Environment variable | Required | Description |
|---|---|---|
| `FIREWORKS_API_KEY` | yes | Fireworks API key. Read from the environment or from `.env` in the repo root |

## Usage

```bash
uv run cli                       # or: python -m src.cli
uv run cli --db path/to/other.sqlite --model accounts/fireworks/models/kimi-k3
```

```
> How many loans are there per status?

SQL:
SELECT status, COUNT(*) AS loan_count FROM loan GROUP BY status

status  loan_count
     A         203
     B          31
     C         403
     D          45

(0.7s, 1 attempt(s))

> Now only for loans approved in 1997
...
```

Type `exit` or `quit` (or press Ctrl-D) to leave.

## Evaluation

```bash
uv run eval                      # agent on the 10 dev questions → dev_answers.json
uv run eval --baseline           # also run a naive one-line prompt for comparison
uv run eval --model <model-id>   # try another model
```

A question counts as correct when the result rows match the expected result. Only values are compared (column aliases are ignored) and floats are rounded to 2 decimals. Row order is ignored unless the gold SQL has `ORDER BY`.

| Model | Agent | P50 | Max | Baseline prompt |
|---|---|---|---|---|
| **deepseek-v4p1-flash** (default) | **10/10** (7 of 7 runs) | **0.9s** | 3.0s | 4/10 |
| kimi-k3 | 10/10 | 5.3s | 22.4s | 2/10 |
| glm-5p3-flash | 9/10\* | 2.0s | 4.3s | 4/10 |
| gpt-oss-120b | 8/10 | 1.0s | 3.0s | 0/10 |

The baseline is a naive one-line prompt (`Convert this question to SQL: {question}`) on the same model. Almost all of its failures are SQL that doesn't execute, usually because it invents table or column names.

\* glm's q_008 result is actually correct. Two districts tie at 53 owners, and the eval's strict ordering check expects them in the gold answer's order.

## Design

```
question ──► [system prompt: schema + column docs + sample rows] + conversation history
                │
                ▼
            LLM → SQL ──► execute (read-only) ──► results
                ▲                │
                └── error text ◄─┘   (up to 2 retries)
```

- **Full schema in the prompt instead of retrieval.** Every table's `CREATE TABLE` statement, the column-description CSVs (which explain codes like loan status `'A'`) and 3 sample rows per table come to about 2.4k tokens. At this size, retrieval would add a call and complexity without any accuracy gain. The column docs are optional, so any SQLite file works with `--db`.
- **Generate, execute, retry on error, instead of a tool-calling loop.** One LLM call per question in the normal case keeps latency predictable. If SQLite rejects the query, the error message goes back to the model for a corrected attempt, up to 2 retries.
- **Follow-ups.** After each question, the conversation history keeps the question, the final SQL and a 5-row preview of the result. That's enough for "now only for 1997" without the history filling up with whole result sets. Only the last 5 turns (`MAX_HISTORY_TURNS`) are kept, plus the system prompt, so prompt size, cost and latency stay flat however long a session runs.
- **Read-only connection.** The database is opened with `mode=ro`, so generated SQL can never modify data.
- **Model choice.** We benchmarked 4 serverless models (table above). `deepseek-v4p1-flash` was the only one that was both 10/10 and well under the 3s P50 target.
- **Plain-English answer** (`dev_answers.json`). It's formatted from the result rows rather than written by a second LLM call, which saves latency and cost.

## Known limitations

- 10 dev questions is a small eval set. The results show the approach works, not that it's ready for production.
- Values are case-sensitive. gpt-oss-120b wrote `'North Bohemia'` where the data has `'north Bohemia'` and got 0 rows. Planned fix: list the distinct values of low-cardinality text columns in the prompt.
- Some questions are ambiguous. "District" can mean the account's branch district or the client's home district, and gpt-oss-120b chose the other reading on q_008.
- SQLite only, and the whole schema goes in the prompt. Large databases will need schema retrieval.
- The agent forgets anything older than the last 5 turns. Summarizing older turns would keep more context, at the cost of an extra LLM call.

## Project structure

```
src/
  agent.py   # schema prompt, SQL generation, execute + retry, history
  cli.py     # interactive REPL
  eval.py    # dev-set evaluation + baseline comparison → dev_answers.json
  utils.py   # DB helpers (adapted from a starter template; load_db made read-only)
data/        # financial.sqlite (via setup.sh), column docs, dev questions
```

Dataset license: see [BIRD_LICENSE.md](BIRD_LICENSE.md).
