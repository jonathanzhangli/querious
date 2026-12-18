import pytest

from schemer.cli import main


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
    assert f"schemer {sub}" in capsys.readouterr().out


def test_missing_db_exits_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "test")
    with pytest.raises(SystemExit) as exc:
        main(["--db", str(tmp_path / "nope.sqlite")])
    assert "not found" in str(exc.value.code)
