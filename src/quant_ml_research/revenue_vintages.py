"""按查詢時間還原同一公司、同一期間的營收。範例僅使用合成資料。

執行 python -m quant_ml_research.revenue_vintages 比較供應商與本機紀錄。
"""

from __future__ import annotations

from datetime import date, datetime
import math
import re
from typing import Literal


def timestamp(raw: str) -> datetime:
    """使用明確的台灣時間，避免截斷微秒後誤判可用時間。"""
    if not isinstance(raw, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{6})?\+08:00", raw
    ):
        raise ValueError("Expected local timestamp with +08:00 offset")
    return datetime.fromisoformat(raw)


def period_end(raw: str) -> date:
    if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        raise ValueError("Expected period end as YYYY-MM-DD")
    return date.fromisoformat(raw)


def as_of(
    records: list[dict],
    *,
    company: str,
    period: str,
    as_of_time: str,
    source: Literal["vendor", "local"],
) -> dict | None:
    """回傳指定來源當時已提供的最高修訂版。尚無資料時回傳 None。

    同一公司與期間的版本號遞增。先定位公司、期間與時間，再驗證可用版本。
    缺少識別欄位或無法判別時點時，停止查詢。
    """
    if source not in ("vendor", "local"):
        raise ValueError("Choose vendor or local")
    if not isinstance(company, str) or not company.strip():
        raise ValueError("Missing company")
    cutoff = timestamp(as_of_time)
    observed = period_end(period)
    if observed > cutoff.date():
        raise ValueError("Period ends after query date")

    versions = {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Expected a revenue record")
        if not isinstance(row.get("company"), str) or not row["company"].strip():
            raise ValueError("Missing company")
        if row["company"] != company or period_end(row.get("period")) != observed:
            continue

        available = timestamp(row.get("available_at"))
        if available > cutoff:
            continue
        published = timestamp(row.get("release_at"))
        if observed > published.date() or published > available:
            raise ValueError("Invalid publication or vendor time")
        if source == "local":
            ingested = timestamp(row.get("ingested_at"))
            if ingested < available:
                raise ValueError("Ingestion precedes vendor availability")
            if ingested > cutoff:
                continue

        revision = row.get("revision_id")
        if type(revision) is not int or revision < 1:
            raise ValueError("Expected a positive revision number")
        if revision in versions:
            raise ValueError("Duplicate revision")
        value = row.get("value")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Expected finite numeric revenue")
        versions[revision] = value

    if not versions:
        return None
    latest = max(versions)
    return {"revision_id": latest, "value": versions[latest]}


SAMPLE = [
    dict(company="A", period="2019-12-31", revision_id=1, value=100,
         release_at="2020-02-28T16:00:00+08:00",
         available_at="2020-02-28T18:00:00+08:00",
         ingested_at="2020-02-28T19:00:00+08:00"),
    dict(company="A", period="2019-12-31", revision_id=2, value=120,
         release_at="2020-03-02T16:00:00+08:00",
         available_at="2020-03-02T18:00:00+08:00",
         ingested_at="2020-03-02T19:00:00+08:00"),
]


def main() -> None:
    print("Time (+08:00)      Vendor   Local")
    for day, hours in [("2020-02-28", (17, 18, 19)), ("2020-03-02", (18, 19))]:
        for hour in hours:
            at = f"{day}T{hour}:00:00+08:00"
            values = []
            for source in ("vendor", "local"):
                row = as_of(SAMPLE, company="A", period="2019-12-31",
                            as_of_time=at, source=source)
                values.append("-" if row is None else row["value"])
            print(f"{day} {hour}:00 {values[0]:>8} {values[1]:>7}")


if __name__ == "__main__":
    main()
