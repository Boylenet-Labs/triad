#!/usr/bin/env python3
"""OPSEC and repository hygiene scanner for Boylenet Triad.

Fails with exit code 1 if any tracked or workspace file contains:
- RFC 1918 private IPv4 addresses (10.x.x.x, 172.16-31.x.x, 192.168.x.x)
- Internal lab hostnames (e.g. numbered cluster nodes or mesh hostnames)
- Developer home or scratch paths (/home/<user>, /var/tmp)
- Credential/token patterns
- Symlinks (absolute or broken)
- Non-RFC-8259 JSON tokens (NaN / Infinity) inside benchmark receipts
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "dist", "build"}
TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".txt",
    ".sh",
    ".cfg",
    ".ini",
    "",
}

RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "private_ipv4_10",
        re.compile(r"\b10(?:\.\d{1,3}){3}\b"),
    ),
    (
        "private_ipv4_172",
        re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}\b"),
    ),
    (
        "private_ipv4_192_168",
        re.compile(r"\b192\.168(?:\.\d{1,3}){2}\b"),
    ),
    (
        "internal_hostname",
        re.compile(r"\b(?:node\d+|bm-[a-z0-9-]+|hub-[a-z0-9-]+)\b", re.IGNORECASE),
    ),
    (
        "home_path",
        re.compile(r"/home/[a-zA-Z0-9._-]+"),
    ),
    (
        "var_tmp_path",
        re.compile(r"/var/tmp(?:/|\b)"),
    ),
    (
        "github_token",
        re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b"),
    ),
    (
        "openai_or_api_key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    ),
    (
        "aws_access_key",
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    ),
    (
        "private_key_block",
        re.compile(r"BEGIN [A-Z0-9 ]*PRIVATE KEY"),
    ),
]

# Lines that intentionally define regex checks in this scanner itself are excluded
# from path/pattern self-matches via file-name allowlist ONLY for its docstring.
SELF_NAME = "opsec_hygiene_check.py"


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        dp = Path(dirpath)
        for d in list(dirnames):
            full = dp / d
            if full.is_symlink():
                files.append(full)
        for name in sorted(filenames):
            files.append(dp / name)
    return files


def scan_repo(root: Path) -> list[str]:
    findings: list[str] = []
    for path in _iter_files(root):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            target = os.readlink(path)
            findings.append(f"{rel}: symlink not allowed (-> {target})")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if rel == f"scripts/{SELF_NAME}":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for rule_name, pattern in RULES:
                m = pattern.search(line)
                if m:
                    findings.append(f"{rel}:{lineno}: [{rule_name}] matched {m.group(0)!r}")
        if rel.startswith("benchmarks/") and path.suffix.lower() == ".json":
            try:
                json.loads(
                    text,
                    parse_constant=lambda c: (_ for _ in ()).throw(
                        ValueError(f"forbidden JSON constant {c!r}")
                    ),
                )
            except ValueError as exc:
                findings.append(f"{rel}: invalid strict RFC 8259 JSON: {exc}")
    return findings


def main() -> int:
    root = (
        Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    )
    findings = scan_repo(root)
    if findings:
        for item in findings:
            print(f"OPSEC-FAIL: {item}", file=sys.stderr)
        return 1
    print("OPSEC-PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
