from querious.eval import extract_fenced_sql, is_correct


def test_values_compared_not_aliases():
    assert is_correct([{"n": 554}], [{"account_count": 554}], "SELECT COUNT(*) AS account_count FROM account")


def test_floats_rounded():
    assert is_correct([{"x": 1.2345}], [{"y": 1.23}], "SELECT AVG(x)")


def test_order_ignored_without_order_by():
    assert is_correct([{"a": 2}, {"a": 1}], [{"a": 1}, {"a": 2}], "SELECT a FROM t")


def test_order_enforced_with_order_by():
    assert not is_correct([{"a": 2}, {"a": 1}], [{"a": 1}, {"a": 2}], "SELECT a FROM t order by a")


def test_row_count_matters():
    assert not is_correct([{"a": 1}], [{"a": 1}, {"a": 1}], "SELECT a FROM t")


def test_extract_fenced_sql():
    assert extract_fenced_sql("```sql\nSELECT 1;\n```") == "SELECT 1"
    assert extract_fenced_sql("```\nSELECT 2\n```") == "SELECT 2"
    assert extract_fenced_sql("SELECT 3;") == "SELECT 3"
