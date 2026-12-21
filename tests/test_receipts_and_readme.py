"""Consistency checks between JSON receipts, README claims, and repository hygiene."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "benchmarks" / "receipts"
README = ROOT / "README.md"


def _load_strict_json(path: Path) -> dict:
    def _reject_constant(token: str) -> None:
        raise ValueError(f"Non-RFC-8259 JSON token {token!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def test_all_receipts_are_strict_rfc8259_json() -> None:
    files = sorted(RECEIPTS.glob("*.json"))
    assert len(files) == 5
    for path in files:
        data = _load_strict_json(path)
        assert data["schema_version"] == 1


def test_readme_matches_receipt_metrics_and_methodology() -> None:
    readme = README.read_text(encoding="utf-8")
    triad = _load_strict_json(RECEIPTS / "arrow_lake_triad_benchmark.json")
    triad3 = _load_strict_json(RECEIPTS / "triad_3node_scaling.json")
    npu = _load_strict_json(RECEIPTS / "arrow_lake_npu_40411.json")
    triage = _load_strict_json(RECEIPTS / "arc_f16_nan_triage.json")

    # Branding and mission statement (preserved verbatim from PR #1)
    assert "# Boylenet Triad" in readme
    assert "*Three compute engines. One system.*" in readme
    assert "How much useful computation can we extract from hardware people already own?" in readme

    # Explicit RAPL vs external wall-meter labeling
    assert "Intel RAPL `pkg` and `psys`" in readme
    assert "NOT external wall-meter measurements" in readme

    # Defensible NPU #40411 wording (never overclaim "100% safe" or "100% immune")
    assert "cos_min = 0.999996" in readme
    assert "max_abs_diff = 0.1354" in readme
    assert "0 FakeQuantize" in readme
    lowered = readme.lower()
    assert "100% safe" not in lowered
    assert "100% immune" not in lowered

    # Numeric consistency vs arrow_lake_triad_benchmark.json
    phases = triad["phases"]
    assert f"{phases['idle_baseline']['rapl_power']['pkg_w']:.2f}" in readme
    assert f"{phases['solo_cpu']['cpu_result']['sent_per_s']:.2f}" in readme
    assert f"{phases['solo_cpu']['rapl_power']['pkg_w']:.2f}" in readme
    assert f"{phases['solo_npu_3720']['npu_result']['sent_per_s']:.2f}" in readme
    assert f"{phases['solo_npu_3720']['rapl_power']['pkg_w']:.2f}" in readme
    assert f"{phases['pair_npu_plus_arc_vulkan']['rapl_power']['pkg_w']:.2f}" in readme
    agg = triad["derived_comparisons"]["triad_interference_and_aggregate"][
        "aggregate_embed_sent_per_s"
    ]
    assert f"{agg:.2f}" in readme

    # Numeric consistency vs arrow_lake_npu_40411.json
    npu_b1 = next(c for c in npu["cells"] if c["tag"] == "npu_default_fp32_b1")
    assert f"{npu_b1['cos_min']:.6f}" in readme

    # Attribution verdict consistency vs arc_f16_nan_triage.json
    verdict = triage["attribution_verdict"]
    assert verdict["is_compute_runtime_neo_driver_bug"] is False
    assert verdict["is_openvino_40715_shared_constant_noclamp"] is False
    assert verdict["is_same_family_as_openvino_41305_f16_overflow"] is True
    assert "107,629" in readme
    assert "228,606" in readme

    # Numeric consistency vs triad_3node_scaling.json
    s3 = triad3["summary"]
    assert f"{s3['three_node_sync_triad']['embed_win_sent_per_s']['mean']:.2f}" in readme
    assert f"{s3['three_node_sync_triad']['llm_win_tok_per_s']['mean']:.2f}" in readme
    assert f"{s3['three_node_sync_triad']['llm_eval_tok_per_s_kernel']['mean']:.2f}" in readme
    eff_pct = s3["scaling_vs_same_session_1node_mean"]["embed_efficiency_pct_of_3x"]
    assert f"{eff_pct:.2f}%" in readme
    assert f"{s3['three_node_sync_triad']['combined_rapl_pkg_w']['mean']:.2f}" in readme
    assert f"{s3['three_node_sync_triad']['combined_rapl_psys_w']['mean']:.2f}" in readme
    assert f"{s3['correctness']['npu_vs_cpu_fp32_cos_min_across_all_nodes']:.6f}" in readme
    assert s3["correctness"]["all_nodes_passed"] is True
    assert "repro_openvino_matmul_int32_f16_nan.py" in readme
    assert "same-SKU" in readme
    assert "25/25 tensors (24/24 transformer layers)" in readme
    assert "0.4167" in readme and "0.2083" in readme
    assert "54.324" in readme and "54.652" in readme
    assert "12/12 per-node measurements" in readme

    # Recompute per-node sums and verify PL1/PROCHOT flags across all 12 measurements
    meas_count = 0
    for trial in triad3["counterbalanced_trials"].values():
        for grp_name in ("single_node", "three_node_sync"):
            grp = trial[grp_name]
            per_node = grp["per_node"].values()
            meas_count += len(per_node)
            sum_embed = sum(v["embed_win_sent_per_s"] for v in per_node)
            sum_pkg = sum(v["rapl_pkg_w"] for v in per_node)
            assert abs(sum_embed - grp["sum_embed_win_sent_per_s"]) <= 0.02
            assert abs(sum_pkg - grp["combined_rapl_pkg_w"]) <= 0.02
            assert all(v["throttle_pl1_any"] is True for v in per_node)
            assert all(v["throttle_prochot_any"] is False for v in per_node)
    assert meas_count == 12


def test_charts_present_and_no_symlinks_anywhere() -> None:
    for chart_name in (
        "triad_throughput_power.png",
        "triad_retention_and_additivity.png",
        "npu_40411_and_f16_matrix.png",
        "triad_3node_scaling.png",
    ):
        chart = ROOT / "charts" / chart_name
        assert chart.is_file()
        assert chart.stat().st_size > 10_000

    symlinks = []
    for dirpath, dirnames, filenames in os.walk(ROOT, followlinks=False):
        if ".git" in dirnames:
            dirnames.remove(".git")
        for entry in dirnames + filenames:
            p = Path(dirpath) / entry
            if p.is_symlink():
                symlinks.append(p.relative_to(ROOT).as_posix())
    assert symlinks == [], f"Unexpected symlinks found: {symlinks}"
