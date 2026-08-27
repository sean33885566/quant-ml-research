"""Fail-closed public-release scan that never prints matched values."""

from __future__ import annotations

import argparse
from pathlib import Path
import re


FORBIDDEN_SUFFIXES = {
    ".pkl", ".pickle", ".parquet", ".feather", ".joblib", ".h5", ".hdf5",
    ".xlsx", ".xls", ".zip", ".7z",
}
SKIP_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "artifacts"}
SKIP_FILES = {"publication_guard.py"}
RULES = {
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "github_token": re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    "generic_secret_assignment": re.compile(
        r"(?i)(api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*['\"][^'\"]{8,}"
    ),
    "windows_user_path": re.compile(r"(?i)[A-Z]:\\Users\\"),
    "email_address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
}


def scan(root: Path) -> list[tuple[str, str]]:
    findings: list[tuple[str, str]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or SKIP_PARTS.intersection(path.parts) or path.name in SKIP_FILES:
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append((relative, "forbidden_binary_or_data_suffix"))
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            findings.append((relative, "non_utf8_or_unreadable_file"))
            continue
        for rule_name, pattern in RULES.items():
            if pattern.search(text):
                findings.append((relative, rule_name))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    findings = scan(root)
    if findings:
        for relative, rule_name in findings:
            print(f"BLOCKED path={relative} rule={rule_name}")
        print(f"PUBLICATION_GUARD_BLOCKED count={len(findings)}")
        return 2
    print("PASS_PUBLICATION_GUARD_NO_MATCHES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

