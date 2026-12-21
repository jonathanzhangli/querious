import pytest

from querious.cli import main


def test_help(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "--db" in capsys.readouterr().out


@pytest.mark.parametrize("sub", ["eval", "bench"])
def test_subcommand_help(sub, capsys):
    with pytest.raises(SystemExit) as exc:
        main([sub, "--help"])
    assert exc.value.code == 0
    assert f"querious {sub}" in capsys.readouterr().out


def test_missing_db_exits_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "test")
    with pytest.raises(SystemExit) as exc:
        main(["--db", str(tmp_path / "nope.sqlite")])
    assert "not found" in str(exc.value.code)


def test_shows_the_answering_query_result_not_the_last_exploratory_one(db_path, capsys):
    """The model explores (SELECT DISTINCT city) after the query that answers; the table shown must be the answer's."""
    from conftest import FakeClient, response, tool_call

    from querious.agent import Agent
    from querious.cli import print_result, print_step
    from querious.db import load_db

    client = FakeClient(
        [
            response(
                tool_calls=[
                    tool_call("run_sql", "SELECT COUNT(*) AS prague_customers FROM customer WHERE city = 'Prague'")
                ]
            ),
            response(tool_calls=[tool_call("run_sql", "SELECT DISTINCT city FROM customer", "c2")]),
            response("Two.\n```sql\nSELECT COUNT(*) AS prague_customers FROM customer WHERE city = 'Prague'\n```"),
        ]
    )
    result = Agent(load_db(db_path), client=client).ask("How many customers in Prague?", on_step=print_step)
    print_result(result)
    out = capsys.readouterr().out

    shown_table = out.split("Answering query:")[1]
    assert "prague_customers" in shown_table and "Brno" not in shown_table
    assert "Brno" not in out  # exploratory rows are summarized as a row count, not printed
    assert "-> 2 row(s)" in out
