"""Static and hygiene checks for the standalone MatMulInteger f16 NaN reproducer."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPRO = ROOT / "scripts" / "repro_openvino_matmul_int32_f16_nan.py"


def test_repro_script_is_under_60_lines_and_self_contained() -> None:
    text = REPRO.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) < 60, f"expected <60 lines, got {len(lines)}"
    tree = ast.parse(text)
    ops = {
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert "MatMulInteger" in ops
    assert "INFERENCE_PRECISION_HINT" in ops
    assert "EXECUTION_MODE_HINT" in ops
    lowered = text.lower()
    assert "http://" not in lowered
    assert "https://" not in lowered
    assert "huggingface" not in lowered
