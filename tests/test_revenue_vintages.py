"""合成營收初值為 100。後來的修訂不可回填到先前的查詢結果。

安裝專案的 dev 依賴後，在儲存庫根目錄執行
python -m pytest -q tests/test_revenue_vintages.py

來源與證明識別碼僅為測試佔位值。測試會重新核對合成資料內容的 SHA-256。
"""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from quant_ml_research.revenue_vintages import ContractError, as_of, check_source


GOLDEN = {
    "release_record": {
        "feature_id": "revenue",
        "observation_date": "2019-12-31",
        "release_at": "2020-02-28T16:00:00+08:00",
        "available_at": "2020-02-28T18:00:00+08:00",
        "ingested_at": "2020-02-28T19:00:00+08:00",
        "revision_id": 1,
        "vintage_id": "initial",
        "value": 100
    }
}


def source(records, **changes):
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    meta = {"kind": "SYNTHETIC_FIXTURE", "proof_scope": "SYNTHETIC_TEST_ONLY",
            "source_sha256": sha256(payload).hexdigest(), "producer_sha256": "1" * 64,
            "proof_sha256": "2" * 64, "classification_mode": "NOT_CLASSIFICATION"}
    meta.update(changes)
    return meta, payload


def record(**changes):
    row = deepcopy(GOLDEN["release_record"])
    row.update(changes)
    return row


def features(rows, freeze="2020-02-28T18:00:00+08:00", **changes):
    meta, payload = source(rows, **changes)
    return as_of(rows, freeze, "2020-02-28", meta, payload)


def test_01_release_not_availability():
    # Public announcement 16:00, usable feed 18:00. Period is 2019-12-31.
    with pytest.raises(ContractError, match="NO_AVAILABLE_VINTAGE"):
        features([record()], freeze="2020-02-28T17:00:00+08:00")
    chosen = features([record()])["revenue@2019-12-31"]
    assert chosen == GOLDEN["release_record"]
    assert chosen["available_at"] == "2020-02-28T18:00:00+08:00"
    with pytest.raises(ContractError, match="AVAILABILITY_BEFORE_RELEASE"):
        features([record(available_at="2019-12-31T18:00:00+08:00")])


def test_02_future_revision_cannot_change_past_asof():
    initial = features([record()])
    future = record(revision_id=2, vintage_id="later", value=999,
                    release_at="2020-03-02T16:00:00+08:00", available_at="2020-03-02T18:00:00+08:00",
                    ingested_at="2020-03-02T19:00:00+08:00")
    assert features([record(), future]) == initial
    future["value"] = -999
    assert features([future, record()]) == initial
    # A deliberately wrong current-latest join selects a different PIT value.
    wrong = max([record(), future], key=lambda row: row["revision_id"])
    assert wrong["value"] != initial["revenue@2019-12-31"]["value"]


def test_01_one_microsecond_availability_boundary():
    assert features([record()])["revenue@2019-12-31"]["value"] == 100
    later = record(available_at="2020-02-28T18:00:00.000001+08:00")
    with pytest.raises(ContractError, match="NO_AVAILABLE_VINTAGE"):
        features([later])


def test_06_revision_uses_available_order_not_input_order():
    revision = record(revision_id=2, vintage_id="revision2", value=120)
    assert features([revision, record()])["revenue@2019-12-31"]["value"] == 120
    assert features([record(), revision]) == features([revision, record()])
    with pytest.raises(ContractError, match="DUPLICATE_REVISION"):
        features([record(), record()])


@pytest.mark.parametrize("field,value,reason", [
    ("value", None, "MISSING_OR_NONFINITE"), ("value", float("nan"), "MISSING_OR_NONFINITE"),
    ("observation_date", "2020-02-30", "INVALID_DATE"),
    ("observation_date", "20200228", "INVALID_DATE"),
    ("observation_date", "2020-03-02", "OBSERVATION_AFTER_D0"),
    ("available_at", "2020-02-28T18:00:00", "EXPLICIT_TAIPEI"),
    ("revision_id", True, "REVISION_ID_INVALID"),
])
def test_06_bad_records_fail_closed(field, value, reason):
    assert features([record()])["revenue@2019-12-31"]["value"] == 100
    with pytest.raises(ContractError, match=reason):
        features([record(**{field: value})])


def test_07_static_industry_is_not_pit():
    row = record(feature_id="industry_code", value=1)
    actual = features([row], classification_mode="PIT_VINTAGES")
    assert actual["industry_code@2019-12-31"]["vintage_id"] == "initial"
    with pytest.raises(ContractError, match="STATIC_CLASSIFICATION_IS_NOT_PIT"):
        features([row], classification_mode="CURRENT_STATIC_SNAPSHOT")


def test_08_source_and_payload_fail_closed():
    rows = [record()]
    meta, payload = source(rows)
    check_source(meta, payload)
    assert as_of(rows, "2020-02-28T18:00:00+08:00", "2020-02-28", meta, payload)["revenue@2019-12-31"] == rows[0]
    with pytest.raises(ContractError, match="SOURCE_HASH_CONFLICT"):
        check_source(meta, payload + b" ")
    with pytest.raises(ContractError, match="SOURCE_NOT_SYNTHETIC_PROVEN"):
        check_source({**meta, "proof_scope": "REAL_PIT_APPROVED"}, payload)
    with pytest.raises(ContractError, match="RECORD_PAYLOAD_CONFLICT"):
        as_of([record(value=999)], "2020-02-28T18:00:00+08:00", "2020-02-28", meta, payload)
    with pytest.raises(ContractError, match="SOURCE_PROVENANCE_MISSING"):
        check_source({**meta, "producer_sha256": None}, payload)
    with pytest.raises(ContractError, match="FEATURE_SCHEMA_INVALID"):
        features([{"feature_id": "revenue"}])
