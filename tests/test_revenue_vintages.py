"""合成營收的歷史查詢與反例。執行 python -m pytest -q tests/test_revenue_vintages.py"""

import pytest

from quant_ml_research.revenue_vintages import SAMPLE, as_of


def query(records=SAMPLE, *, at="2020-02-28T18:00:00+08:00", source="vendor"):
    return as_of(records, company="A", period="2019-12-31", as_of_time=at, source=source)


@pytest.mark.parametrize("at,vendor,local", [
    ("2020-02-28T17:00:00+08:00", None, None),
    ("2020-02-28T18:00:00+08:00", 100, None),
    ("2020-02-28T19:00:00+08:00", 100, 100),
    ("2020-03-02T18:00:00+08:00", 120, 100),
    ("2020-03-02T19:00:00+08:00", 120, 120),
])
def test_revenue_at_each_cutoff(at, vendor, local):
    for source, expected in [("vendor", vendor), ("local", local)]:
        row = query(at=at, source=source)
        if expected is None:
            assert row is None
        else:
            assert row == {"revision_id": 1 if expected == 100 else 2, "value": expected}


def test_zero_is_distinct_from_missing_revenue():
    assert query([dict(SAMPLE[0], value=0)]) == {"revision_id": 1, "value": 0}


def test_future_revision_does_not_rewrite_earlier_revenue():
    # 只取最新版本會誤用 120，當天供應商只提供了 100。
    assert max(SAMPLE, key=lambda row: row["revision_id"])["value"] == 120
    for value in (999, None):
        later = dict(SAMPLE[1], value=value)
        assert query([later, SAMPLE[0]]) == {"revision_id": 1, "value": 100}


def test_other_companies_and_periods_are_independent():
    rows = [SAMPLE[0], dict(SAMPLE[0], company="B", value=500),
            dict(SAMPLE[0], period="2019-11-30", revision_id=5, value=300)]
    assert query(rows)["value"] == 100


def test_revision_number_breaks_ties_independently_of_input_order():
    rows = [SAMPLE[0], dict(SAMPLE[0], revision_id=2, value=125)]
    assert query(rows) == query(rows[::-1]) == {"revision_id": 2, "value": 125}


def test_duplicate_revision_is_ambiguous():
    with pytest.raises(ValueError, match="Duplicate revision"):
        query([SAMPLE[0], dict(SAMPLE[0], value=101)])


def test_one_microsecond_late_is_not_available():
    assert query([dict(SAMPLE[0], available_at="2020-02-28T18:00:00.000001+08:00")]) is None


def test_local_query_requires_ingestion_record():
    row = dict(SAMPLE[0], ingested_at=None)
    assert query([row])["value"] == 100
    with pytest.raises(ValueError, match="timestamp"):
        query([row], source="local")


def test_invalid_ingestion_time():
    with pytest.raises(ValueError, match="Ingestion"):
        query([dict(SAMPLE[0], ingested_at="2020-02-28T17:00:00+08:00")], source="local")


@pytest.mark.parametrize("field,value,reason", [
    ("value", None, "finite"),
    ("value", float("nan"), "finite"),
    ("value", True, "finite"),
    ("company", "", "company"),
    ("period", "2020-02-30", "day"),
    ("period", "20191231", "period"),
    ("release_at", "2020-02-28T19:00:00+08:00", "publication"),
    ("available_at", "2020-02-28T18:00:00", "timestamp"),
    ("available_at", "2020-02-28T18:00:00.0000001+08:00", "timestamp"),
    ("revision_id", True, "revision"),
])
def test_malformed_records_stop_lookup(field, value, reason):
    with pytest.raises(ValueError, match=reason):
        query([dict(SAMPLE[0], **{field: value})])


def test_invalid_query_does_not_fall_back_to_latest():
    with pytest.raises(ValueError, match="Period ends"):
        query(at="2019-12-01T18:00:00+08:00")
    with pytest.raises(ValueError, match="Choose"):
        query(source="latest")
