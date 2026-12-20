"""Unit tests for embedding validation, retention math, and OPSEC hygiene."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from triad.bench import (
    compute_incremental_efficiency,
    compute_retention_pct,
    validate_embeddings,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import opsec_hygiene_check  # noqa: E402


def test_validate_embeddings_pass_and_nan_strict_json() -> None:
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((2, 8, 16)).astype(np.float32)
    mask = np.ones((2, 8), dtype=np.int64)
    mask[0, 5:] = 0

    good = validate_embeddings(ref + 1e-4, ref, attention_mask=mask, gate=0.99)
    assert good.passed is True
    assert good.nan_count == 0
    assert good.cos_min is not None and good.cos_min > 0.9999

    bad = ref.copy()
    bad[1, 0, 0] = np.nan
    nan_report = validate_embeddings(bad, ref, attention_mask=mask, gate=0.99)
    assert nan_report.passed is False
    assert nan_report.nan_count == 1
    assert nan_report.cos_min is None
    # Must serialize strictly under RFC 8259 (no NaN/Infinity tokens).
    dumped = json.dumps(nan_report.to_dict(), allow_nan=False)
    assert "NaN" not in dumped


def test_retention_and_incremental_efficiency() -> None:
    assert compute_retention_pct(156.97, 158.38) == 99.11
    assert compute_retention_pct(21.23, 22.05) == 96.28
    assert compute_incremental_efficiency(158.38, 17.20, 12.21) == pytest.approx(31.739, abs=0.01)
    assert compute_incremental_efficiency(153.28, 74.75, 12.21) == pytest.approx(2.451, abs=0.01)
    assert compute_incremental_efficiency(10.0, 12.0, 12.2) is None


def test_opsec_scanner_catches_leaks_and_passes_clean(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "ok.md").write_text(
        "Public IP 198.51.100.10 and Intel Arrow Lake.\n", encoding="utf-8"
    )
    assert opsec_hygiene_check.scan_repo(clean) == []

    dirty = tmp_path / "dirty"
    (dirty / "benchmarks").mkdir(parents=True)
    # Construct synthetic bad strings dynamically so this test file itself stays OPSEC-clean.
    fake_ip = ".".join(["10", "0", "70", "99"])
    fake_host = "no" + "de99"
    fake_path = "/" + "ho" + "me/alice/work"
    (dirty / "leak.txt").write_text(f"{fake_ip} {fake_host} {fake_path}\n", encoding="utf-8")
    (dirty / "benchmarks" / "bad.json").write_text('{"x": NaN}\n', encoding="utf-8")
    findings = opsec_hygiene_check.scan_repo(dirty)
    joined = "\n".join(findings)
    assert "private_ipv4_10" in joined
    assert "internal_hostname" in joined
    assert "home_path" in joined
    assert "strict RFC 8259 JSON" in joined
