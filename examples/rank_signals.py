"""Convert user-supplied point-in-time scores to cross-sectional ranks. Python 3.10+."""
from datetime import datetime, timezone
from collections import defaultdict
import csv
import math
import re
import sys

COLUMNS = ['asof_at', 'available_at', 'decision_at', 'asset_id', 'horizon', 'score']
HORIZONS = {22, 44, 66, 126}
STAMP = re.compile(
    r"(?P<minute>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2})"
    r"(?::(?P<second>[0-9]{2})(?:\.(?P<fraction>[0-9]{1,6}))?)?"
    r"(?P<offset>Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def timestamp(text: str) -> datetime:
    """Reject excess precision before a parser can silently truncate it."""
    match = STAMP.fullmatch(text)
    if not match:
        raise ValueError("Expected an offset timestamp with at most six fractional digits")
    seconds = match["second"] or "00"
    fraction = (match["fraction"] or "").ljust(6, "0")
    offset = "+00:00" if match["offset"] == "Z" else match["offset"]
    value = f'{match["minute"]}:{seconds}.{fraction}{offset}'
    try:
        return datetime.fromisoformat(value).astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("UTC instant out of range") from exc


def rank_signals(source):
    """One signal snapshot per decision and horizon. Best score ranks first."""
    reader = csv.DictReader(source)
    if reader.fieldnames != COLUMNS:
        raise ValueError('Expected exact schema without label or return fields')
    groups = defaultdict(dict)
    snapshot = {}
    for row in reader:
        if None in row or None in row.values():
            raise ValueError('Wrong column count')
        asof, ready, decision = map(timestamp, (row[k] for k in COLUMNS[:3]))
        if not asof <= ready <= decision:
            raise ValueError('Signal time is inconsistent with decision time')
        asset, h, score = row['asset_id'], int(row['horizon']), float(row['score'])
        if h not in HORIZONS or not math.isfinite(score):
            raise ValueError('Invalid horizon or score')
        if not asset.isascii() or not asset.isalnum():
            raise ValueError('Expected an alphanumeric identifier')
        if snapshot.setdefault((decision, h), asof) != asof:
            raise ValueError('Mixed signal snapshots at one decision and horizon')
        book = groups[decision, h]
        if asset in book:
            raise ValueError('Duplicate asset at decision and horizon')
        book[asset] = score
    if not groups:
        raise ValueError('Empty signals')
    output = []
    for (decision, h), book in sorted(groups.items()):
        ordered = sorted(book, key=lambda asset: (-book[asset], asset))
        i = 0
        while i < len(ordered):
            j = i + 1
            while j < len(ordered) and book[ordered[i]] == book[ordered[j]]:
                j += 1
            for asset in ordered[i:j]:
                output.append((decision.isoformat(), h, asset, (i + 1 + j) / 2))
            i = j
    return output


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python rank_signals.py synthetic.csv')
    with open(sys.argv[1], encoding='utf-8-sig', newline='') as source:
        rows = rank_signals(source)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['decision_utc', 'horizon', 'asset_id', 'rank'])
    writer.writerows(rows)
