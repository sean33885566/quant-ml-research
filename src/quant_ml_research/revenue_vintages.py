"""合成營收修訂案例。按供應商可得時間還原單一公司的資料版本。

同一資料期可能有多次修訂，revision_id 越大代表越新的版本。
本例用 available_at 判斷當時供應商提供的版本。ingested_at 只用於檢查
時間順序，不能據此推論本機已在決策前完成入庫。
執行範例與反例請見 tests/test_revenue_vintages.py。
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from hashlib import sha256
import json
import math


class ContractError(ValueError):
    pass


def day(raw: str) -> date:
    try:
        value = date.fromisoformat(raw)
        if value.isoformat() != raw:
            raise ValueError()
        return value
    except (ValueError, TypeError):
        raise ContractError("INVALID_DATE") from None


def timestamp(raw: str) -> datetime:
    try:
        value = datetime.fromisoformat(raw)
        if value.tzinfo is None or value.utcoffset() != timedelta(hours=8):
            raise ValueError()
        return value
    except (ValueError, TypeError):
        raise ContractError("EXPLICIT_TAIPEI_OFFSET_REQUIRED") from None


def check_source(metadata: dict, payload: bytes) -> None:
    if metadata.get("kind") != "SYNTHETIC_FIXTURE" or metadata.get("proof_scope") != "SYNTHETIC_TEST_ONLY":
        raise ContractError("SOURCE_NOT_SYNTHETIC_PROVEN")
    if sha256(payload).hexdigest() != metadata.get("source_sha256"):
        raise ContractError("SOURCE_HASH_CONFLICT")
    for name in ("producer_sha256", "proof_sha256"):
        digest = metadata.get(name)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ContractError("SOURCE_PROVENANCE_MISSING")
    if metadata.get("classification_mode") not in ("NOT_CLASSIFICATION", "PIT_VINTAGES"):
        raise ContractError("STATIC_CLASSIFICATION_IS_NOT_PIT")


def as_of(records: list[dict], freeze_raw: str, d0_raw: str, metadata: dict, payload: bytes) -> dict:
    check_source(metadata, payload)
    for row in records:
        if isinstance(row, dict) and "value" in row and (row["value"] is None or type(row["value"]) not in (int, float) or not math.isfinite(row["value"])):
            raise ContractError("MISSING_OR_NONFINITE_FEATURE")
    # Bind the actual parsed records to the verified fixture bytes.
    if records != json.loads(payload):
        raise ContractError("RECORD_PAYLOAD_CONFLICT")
    freeze, d0 = timestamp(freeze_raw), day(d0_raw)
    eligible: dict[tuple[str, str], dict] = {}
    identities = set()
    for row in records:
        required = {"feature_id", "observation_date", "release_at", "available_at", "ingested_at", "revision_id", "vintage_id", "value"}
        if not isinstance(row, dict) or not required <= row.keys() or not isinstance(row["feature_id"], str) or not row["feature_id"]:
            raise ContractError("FEATURE_SCHEMA_INVALID")
        observed = day(row["observation_date"])
        release = timestamp(row["release_at"])
        available = timestamp(row["available_at"])
        ingested = timestamp(row["ingested_at"])
        revision = row["revision_id"]
        if type(revision) is not int or revision < 0 or not row.get("vintage_id"):
            raise ContractError("REVISION_ID_INVALID")
        if not (release <= available <= ingested):
            raise ContractError("AVAILABILITY_BEFORE_RELEASE_OR_INGEST")
        identity = (row["feature_id"], row["observation_date"], revision)
        if identity in identities:
            raise ContractError("DUPLICATE_REVISION")
        identities.add(identity)
        if row["value"] is None or type(row["value"]) not in (int, float) or not math.isfinite(row["value"]):
            raise ContractError("MISSING_OR_NONFINITE_FEATURE")
        if observed > d0:
            raise ContractError("OBSERVATION_AFTER_D0")
        if available > freeze:
            continue
        key = (row["feature_id"], row["observation_date"])
        if key not in eligible or revision > eligible[key]["revision_id"]:
            eligible[key] = dict(row)
    if not eligible:
        raise ContractError("NO_AVAILABLE_VINTAGE")
    return {f"{feature}@{observed}": row for (feature, observed), row in sorted(eligible.items())}
