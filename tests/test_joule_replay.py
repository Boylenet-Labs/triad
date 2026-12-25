"""Unit and adversarial tests for Joule-aware placement scoring and replay verification."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from triad.joule_replay import (
    REPLAY_SCHEMA_VERSION,
    SCORER_VERSION,
    CandidateNode,
    ComputeTier,
    MeterSource,
    NodeTelemetry,
    RejectionCode,
    ScoringObjective,
    ScoringPolicy,
    WorkloadRequest,
    build_replay_record,
    build_synthetic_fleet,
    compute_jobs_per_kwh,
    compute_mJ_per_tok,
    require_zero_speculative_credit,
    score_placement,
    verify_replay_json,
    verify_replay_record,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import opsec_hygiene_check  # type: ignore[import-not-found]  # noqa: E402


def _make_node(
    node_id: str,
    tier: ComputeTier = ComputeTier.CPU,
    *,
    measured_power_w: Any = 50.0,
    jobs_per_s: Any = 5.0,
    tokens_per_s: Any = 100.0,
    sample_timestamp_s: Any = 995.0,
    meter_source: Any = MeterSource.EXTERNAL_WALL_METER,
    includes_wall_overhead: Any = True,
    thermal_c: Any = 45.0,
    available_mem_gb: Any = 16.0,
    healthy: Any = True,
    speculative_credit_w: Any = 0.0,
) -> CandidateNode:
    return CandidateNode(
        node_id=node_id,
        tier=tier,
        telemetry=NodeTelemetry(
            measured_power_w=measured_power_w,
            jobs_per_s=jobs_per_s,
            tokens_per_s=tokens_per_s,
            sample_timestamp_s=sample_timestamp_s,
            meter_source=meter_source,
            includes_wall_overhead=includes_wall_overhead,
            thermal_c=thermal_c,
            available_mem_gb=available_mem_gb,
            healthy=healthy,
            speculative_credit_w=speculative_credit_w,
        ),
    )


def test_exact_energy_formulas() -> None:
    # 10 jobs/s at 100 W (0.1 kW) => 36,000 jobs / 0.1 kWh = 360,000 jobs/kWh.
    assert compute_jobs_per_kwh(10.0, 100.0) == pytest.approx(360_000.0)
    # 100 tok/s at 50 W (50,000 mJ/s) => 500.0 mJ/tok.
    assert compute_mJ_per_tok(100.0, 50.0) == pytest.approx(500.0)

    for bad_credit in (0.001, -0.001, -0.0, float("nan"), float("inf"), float("-inf"), False, "0"):
        with pytest.raises(ValueError):
            compute_jobs_per_kwh(10.0, 100.0, speculative_credit_w=bad_credit)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_mJ_per_tok(100.0, 50.0, speculative_credit_w=bad_credit)  # type: ignore[arg-type]

    for bad_rate in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            compute_jobs_per_kwh(bad_rate, 100.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_mJ_per_tok(bad_rate, 50.0)  # type: ignore[arg-type]

    for bad_power in (0.0, -10.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            compute_jobs_per_kwh(10.0, bad_power)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            compute_mJ_per_tok(100.0, bad_power)  # type: ignore[arg-type]

    # Float overflow / underflow fail closed.
    with pytest.raises(ValueError):
        compute_jobs_per_kwh(1e308, 1e-10)
    with pytest.raises(ValueError):
        compute_mJ_per_tok(1e-10, 1e308)
    with pytest.raises(ValueError):
        compute_jobs_per_kwh(1e-320, 1e100)


def test_multi_tier_ranking_both_objectives_and_permutation_invariance() -> None:
    fleet = build_synthetic_fleet(now_s=1_000.0)
    assert len(fleet) == 14
    ids = {c.node_id for c in fleet}
    assert {f"node-0{i}" for i in range(1, 9)} <= ids
    assert {f"gpu-0{i}" for i in range(1, 5)} <= ids
    assert {"igpu-01", "igpu-02"} <= ids

    req_jobs = WorkloadRequest(request_id="job-rank-1", objective=ScoringObjective.JOBS_PER_KWH)
    res_jobs = score_placement(req_jobs, fleet, now_s=1_000.0)
    assert res_jobs.admitted is True
    assert res_jobs.rejected == ()
    # igpu-01: 3.6 / 34 W * 3.6e6 = 381,176.47 jobs/kWh beats gpu-04 (316,000) and node-03 (170,181)
    assert res_jobs.selected_node_id == "igpu-01"
    assert res_jobs.selected_tier == ComputeTier.IGPU
    assert res_jobs.speculative_credit_w_enforced == 0.0
    assert res_jobs.meter_scope == "external_wall_meter|includes_wall_overhead=true"
    j_vals = [c.jobs_per_kwh for c in res_jobs.ranked]
    assert all(v is not None for v in j_vals)
    assert j_vals == sorted((v for v in j_vals if v is not None), reverse=True)

    req_tok = WorkloadRequest(request_id="tok-rank-1", objective=ScoringObjective.MJ_PER_TOK)
    res_tok = score_placement(req_tok, fleet, now_s=1_000.0)
    assert res_tok.admitted is True
    # gpu-04: 180,000 / 375 = 480.0 mJ/tok beats gpu-01/gpu-02 (500.0 mJ/tok) and igpu-01 (708.33)
    assert res_tok.selected_node_id == "gpu-04"
    assert res_tok.selected_tier == ComputeTier.GPU
    assert res_tok.ranked[0].mJ_per_tok == pytest.approx(480.0)
    m_vals = [c.mJ_per_tok for c in res_tok.ranked]
    assert m_vals == sorted(v for v in m_vals if v is not None)

    # Shuffling input order must yield identical ranking and identical replay digest.
    rng = random.Random(42)
    base_record = build_replay_record(req_tok, fleet, now_s=1_000.0)
    for _ in range(10):
        shuffled = list(fleet)
        rng.shuffle(shuffled)
        rec = build_replay_record(req_tok, shuffled, now_s=1_000.0)
        assert rec.replay_digest_sha256 == base_record.replay_digest_sha256
        assert rec.input_digest_sha256 == base_record.input_digest_sha256
        assert rec.output_digest_sha256 == base_record.output_digest_sha256


def test_deterministic_tie_breaking_uses_tier_priority_and_node_id() -> None:
    nodes = [
        _make_node("node-02", ComputeTier.CPU, measured_power_w=100.0, jobs_per_s=10.0),
        _make_node("node-01", ComputeTier.CPU, measured_power_w=100.0, jobs_per_s=10.0),
        _make_node("gpu-01", ComputeTier.GPU, measured_power_w=100.0, jobs_per_s=10.0),
        _make_node("igpu-01", ComputeTier.IGPU, measured_power_w=100.0, jobs_per_s=10.0),
    ]
    req = WorkloadRequest(request_id="tie-1", objective=ScoringObjective.JOBS_PER_KWH)
    policy = ScoringPolicy(tier_priority=(ComputeTier.CPU, ComputeTier.IGPU, ComputeTier.GPU))
    res = score_placement(req, nodes, policy=policy, now_s=1_000.0)
    assert [c.node_id for c in res.ranked] == ["node-01", "node-02", "igpu-01", "gpu-01"]


def test_fail_closed_missing_stale_future_nan_inf_bool_and_credit() -> None:
    candidates = [
        _make_node("node-01", ComputeTier.CPU, measured_power_w=80.0, jobs_per_s=4.0),
        CandidateNode(node_id="node-02", tier=ComputeTier.CPU, telemetry=None),
        _make_node("node-03", ComputeTier.CPU, measured_power_w=None),
        _make_node("node-04", ComputeTier.CPU, sample_timestamp_s=960.0),  # age=40 > 30
        _make_node("node-05", ComputeTier.CPU, sample_timestamp_s=1_001.0),  # future
        _make_node("node-06", ComputeTier.CPU, measured_power_w=float("nan")),
        _make_node("node-07", ComputeTier.CPU, jobs_per_s=float("inf")),
        _make_node("node-08", ComputeTier.CPU, tokens_per_s=float("-inf")),
        _make_node("gpu-01", ComputeTier.GPU, speculative_credit_w=12.5),
        _make_node("gpu-02", ComputeTier.GPU, speculative_credit_w=-0.0),
        _make_node("gpu-03", ComputeTier.GPU, measured_power_w=True),
        _make_node("gpu-04", ComputeTier.GPU, speculative_credit_w=False),
        _make_node("igpu-01", ComputeTier.IGPU, measured_power_w=0.0),
        _make_node("igpu-02", ComputeTier.IGPU, healthy=False),
    ]
    req = WorkloadRequest(request_id="adv-1", objective=ScoringObjective.JOBS_PER_KWH)
    res = score_placement(req, candidates, now_s=1_000.0)
    assert res.admitted is True
    assert [c.node_id for c in res.ranked] == ["node-01"]

    by_id = {r.node_id: set(r.codes) for r in res.rejected}
    assert RejectionCode.MISSING_TELEMETRY in by_id["node-02"]
    assert RejectionCode.MISSING_FIELD in by_id["node-03"]
    assert RejectionCode.STALE_TELEMETRY in by_id["node-04"]
    assert RejectionCode.FUTURE_TIMESTAMP in by_id["node-05"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-06"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-07"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-08"]
    assert RejectionCode.NONZERO_SPECULATIVE_CREDIT in by_id["gpu-01"]
    assert RejectionCode.NEGATIVE_ZERO_SPECULATIVE_CREDIT in by_id["gpu-02"]
    assert RejectionCode.INVALID_TYPE in by_id["gpu-03"]
    assert RejectionCode.INVALID_TYPE in by_id["gpu-04"]
    assert RejectionCode.NON_POSITIVE_POWER in by_id["igpu-01"]
    assert RejectionCode.UNHEALTHY_NODE in by_id["igpu-02"]

    # Replay record must still serialize as strict RFC 8259 JSON and verify identically.
    rec = build_replay_record(req, candidates, now_s=1_000.0)
    raw = rec.to_json()
    assert "NaN" not in raw and "Infinity" not in raw
    verification = verify_replay_json(raw)
    assert verification.verified is True, verification.reasons


def test_optional_unused_metric_allowed_when_none_but_rejected_if_nan() -> None:
    nodes = [
        _make_node("node-01", ComputeTier.CPU, jobs_per_s=8.0, tokens_per_s=None),
        _make_node("node-02", ComputeTier.CPU, jobs_per_s=12.0, tokens_per_s=float("nan")),
    ]
    req = WorkloadRequest(request_id="jobs-only", objective=ScoringObjective.JOBS_PER_KWH)
    res = score_placement(req, nodes, now_s=1_000.0)
    assert res.admitted is True
    assert res.selected_node_id == "node-01"
    assert res.ranked[0].mJ_per_tok is None
    assert res.rejected[0].node_id == "node-02"
    assert RejectionCode.NON_FINITE_VALUE in res.rejected[0].codes

    req_tok = WorkloadRequest(request_id="tok-only", objective=ScoringObjective.MJ_PER_TOK)
    res_tok = score_placement(req_tok, nodes[:1], now_s=1_000.0)
    assert res_tok.admitted is False
    assert RejectionCode.MISSING_FIELD in res_tok.rejected[0].codes


def test_thermal_memory_tier_power_and_throughput_guards() -> None:
    nodes = [
        _make_node("node-01", ComputeTier.CPU, thermal_c=85.0),
        _make_node("node-02", ComputeTier.CPU, available_mem_gb=2.4),  # need 0.5 + 2.0
        _make_node("node-03", ComputeTier.CPU, measured_power_w=120.0),  # > 100
        _make_node("node-04", ComputeTier.CPU, jobs_per_s=1.0),  # < 2.0
        _make_node("gpu-01", ComputeTier.GPU, tokens_per_s=50.0),  # tier disallowed
        _make_node("igpu-01", ComputeTier.IGPU, measured_power_w=40.0, jobs_per_s=3.0),
    ]
    req = WorkloadRequest(
        request_id="guarded",
        objective=ScoringObjective.JOBS_PER_KWH,
        allowed_tiers=(ComputeTier.CPU, ComputeTier.IGPU),
        required_mem_gb=0.5,
        min_jobs_per_s=2.0,
        max_power_w=100.0,
    )
    res = score_placement(req, nodes, now_s=1_000.0)
    assert res.admitted is True
    assert res.selected_node_id == "igpu-01"
    by_id = {r.node_id: set(r.codes) for r in res.rejected}
    assert RejectionCode.THERMAL_LIMIT_EXCEEDED in by_id["node-01"]
    assert RejectionCode.INSUFFICIENT_MEMORY in by_id["node-02"]
    assert RejectionCode.POWER_BUDGET_EXCEEDED in by_id["node-03"]
    assert RejectionCode.THROUGHPUT_FLOOR_UNMET in by_id["node-04"]
    assert RejectionCode.TIER_NOT_ALLOWED in by_id["gpu-01"]


def test_meter_scope_contradiction_and_heterogeneity_fail_closed() -> None:
    contradiction = [
        _make_node(
            "node-01",
            ComputeTier.CPU,
            meter_source=MeterSource.RAPL_PKG,
            includes_wall_overhead=True,
        ),
        _make_node(
            "gpu-01",
            ComputeTier.GPU,
            meter_source=MeterSource.EXTERNAL_WALL_METER,
            includes_wall_overhead=False,
        ),
    ]
    req = WorkloadRequest(request_id="meter-check", objective=ScoringObjective.JOBS_PER_KWH)
    res_contra = score_placement(req, contradiction, now_s=1_000.0)
    assert res_contra.admitted is False
    for rej in res_contra.rejected:
        assert RejectionCode.METER_SCOPE_CONTRADICTION in rej.codes

    mixed = [
        _make_node(
            "node-01",
            ComputeTier.CPU,
            meter_source=MeterSource.RAPL_PKG,
            includes_wall_overhead=False,
        ),
        _make_node(
            "gpu-01",
            ComputeTier.GPU,
            meter_source=MeterSource.EXTERNAL_WALL_METER,
            includes_wall_overhead=True,
        ),
    ]
    res_mixed = score_placement(req, mixed, now_s=1_000.0)
    assert res_mixed.admitted is False
    assert res_mixed.meter_scope == "heterogeneous"
    assert res_mixed.selected_node_id is None
    assert all(RejectionCode.HETEROGENEOUS_METER_SCOPE in r.codes for r in res_mixed.rejected)
    assert verify_replay_json(build_replay_record(req, mixed, now_s=1_000.0).to_json()).verified

    res_opt_in = score_placement(
        req, mixed, policy=ScoringPolicy(require_homogeneous_meter_scope=False), now_s=1_000.0
    )
    assert res_opt_in.admitted is True
    assert res_opt_in.meter_scope == "mixed"


def test_invalid_policy_request_and_duplicates_raise_value_error() -> None:
    req = WorkloadRequest(request_id="ok", objective=ScoringObjective.JOBS_PER_KWH)
    fleet = build_synthetic_fleet(now_s=1_000.0)

    with pytest.raises(ValueError):
        score_placement(req, fleet, policy=ScoringPolicy(speculative_credit_w=1.0), now_s=1_000.0)
    with pytest.raises(ValueError):
        score_placement(req, fleet, policy=ScoringPolicy(speculative_credit_w=-0.0), now_s=1_000.0)
    with pytest.raises(ValueError):
        score_placement(req, fleet, policy=ScoringPolicy(max_staleness_s=-1.0), now_s=1_000.0)
    with pytest.raises(ValueError):
        score_placement(
            req,
            fleet,
            policy=ScoringPolicy(tier_priority=(ComputeTier.CPU, ComputeTier.GPU)),
            now_s=1_000.0,
        )
    with pytest.raises(ValueError):
        score_placement(req, fleet, now_s=float("nan"))
    with pytest.raises(ValueError):
        score_placement(
            WorkloadRequest(request_id=" ", objective=ScoringObjective.JOBS_PER_KWH),
            fleet,
            now_s=1_000.0,
        )
    dup = [fleet[0], fleet[0]]
    with pytest.raises(ValueError, match="duplicate"):
        score_placement(req, dup, now_s=1_000.0)
    with pytest.raises(ValueError):
        require_zero_speculative_credit(None)


def test_replay_verifier_rejects_every_tamper_vector() -> None:
    fleet = build_synthetic_fleet(now_s=1_000.0)
    req = WorkloadRequest(request_id="replay-1", objective=ScoringObjective.MJ_PER_TOK)
    record = build_replay_record(req, fleet, now_s=1_000.0)
    base_json = record.to_json()
    ok = verify_replay_json(base_json)
    assert ok.verified is True
    assert ok.reasons == ()
    assert ok.expected_replay_digest_sha256 == record.replay_digest_sha256

    base_dict = record.to_dict()

    # 1. Tamper selected_node_id without updating digests.
    t1 = copy.deepcopy(base_dict)
    t1["result"]["selected_node_id"] = "node-01"
    v1 = verify_replay_record(t1)
    assert v1.verified is False
    assert "RECORDED_OUTPUT_DIGEST_MISMATCH" in v1.reasons
    assert "RESULT_MISMATCH" in v1.reasons

    # 2. Tamper candidate power reading.
    t2 = copy.deepcopy(base_dict)
    t2["candidates"][0]["telemetry"]["measured_power_w"] = 1.0
    v2 = verify_replay_record(t2)
    assert v2.verified is False
    assert "INPUT_DIGEST_MISMATCH" in v2.reasons

    # 3. Inject speculative credit into policy or ranked entry.
    t3 = copy.deepcopy(base_dict)
    t3["policy"]["speculative_credit_w"] = 5.0
    v3 = verify_replay_record(t3)
    assert v3.verified is False
    assert any("SPECULATIVE_CREDIT" in r for r in v3.reasons)

    t4 = copy.deepcopy(base_dict)
    t4["result"]["ranked"][0]["speculative_credit_w"] = 2.0
    v4 = verify_replay_record(t4)
    assert v4.verified is False
    assert any("SPECULATIVE_CREDIT_VIOLATION" in r for r in v4.reasons)

    # 4. Schema smuggling (extra key) and missing key.
    t5 = copy.deepcopy(base_dict)
    t5["extra_field"] = 123
    assert verify_replay_record(t5).verified is False

    t6 = copy.deepcopy(base_dict)
    del t6["output_digest_sha256"]
    assert verify_replay_record(t6).verified is False

    # 5. Unsorted candidates list.
    t7 = copy.deepcopy(base_dict)
    t7["candidates"] = list(reversed(t7["candidates"]))
    v7 = verify_replay_record(t7)
    assert v7.verified is False
    assert any("UNSORTED_CANDIDATES" in r for r in v7.reasons)

    # 6. Version mismatch.
    t8 = copy.deepcopy(base_dict)
    t8["schema_version"] = REPLAY_SCHEMA_VERSION + ".tampered"
    t8["scorer_version"] = SCORER_VERSION + ".0"
    v8 = verify_replay_record(t8)
    assert v8.verified is False
    assert any("SCHEMA_VERSION_MISMATCH" in r for r in v8.reasons)
    assert any("SCORER_VERSION_MISMATCH" in r for r in v8.reasons)

    # 7. Raw NaN / duplicate JSON keys / truncated JSON rejected strictly.
    nan_json = base_json.replace("1000.0", "NaN", 1)
    assert verify_replay_json(nan_json).verified is False
    dup_json = '{"schema_version":"triad.joule_replay.v1","schema_version":"x"}'
    v_dup = verify_replay_json(dup_json)
    assert v_dup.verified is False
    assert any("DUPLICATE_JSON_KEY" in r for r in v_dup.reasons)
    assert verify_replay_json("{not valid").verified is False

    # 8. In-memory non-finite float / negative zero injection.
    t9 = copy.deepcopy(base_dict)
    t9["now_s"] = math.nan
    assert verify_replay_record(t9).verified is False
    t10 = copy.deepcopy(base_dict)
    t10["result"]["speculative_credit_w_enforced"] = -0.0
    assert verify_replay_record(t10).verified is False

    # 9. Tamper digest string directly.
    t11 = copy.deepcopy(base_dict)
    t11["replay_digest_sha256"] = "0" * 64
    v11 = verify_replay_record(t11)
    assert v11.verified is False
    assert "REPLAY_DIGEST_MISMATCH" in v11.reasons

    # 10. Attacker recomputes all three SHA-256 digests after injecting speculative credit
    #     into an admitted candidate; verifier must still reject by replaying the scorer.
    t12 = copy.deepcopy(base_dict)
    target = next(c for c in t12["candidates"] if c["node_id"] == "gpu-04")
    target["telemetry"]["speculative_credit_w"] = 5.0
    in_payload = {
        "schema_version": t12["schema_version"],
        "scorer_version": t12["scorer_version"],
        "now_s": t12["now_s"],
        "policy": t12["policy"],
        "request": t12["request"],
        "candidates": t12["candidates"],
    }
    in_sha = hashlib.sha256(
        json.dumps(in_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    out_sha = hashlib.sha256(
        json.dumps(t12["result"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    rep_sha = hashlib.sha256(
        json.dumps(
            {"input_digest_sha256": in_sha, "output_digest_sha256": out_sha},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()
    t12["input_digest_sha256"] = in_sha
    t12["output_digest_sha256"] = out_sha
    t12["replay_digest_sha256"] = rep_sha
    v12 = verify_replay_record(t12)
    assert v12.verified is False
    assert "OUTPUT_DIGEST_MISMATCH" in v12.reasons
    assert "RESULT_MISMATCH" in v12.reasons

    # 11. Duplicate node_ids and invalid special-float markers fail verification.
    t13 = copy.deepcopy(base_dict)
    t13["candidates"].append(copy.deepcopy(t13["candidates"][0]))
    assert verify_replay_record(t13).verified is False
    t14 = copy.deepcopy(base_dict)
    t14["candidates"][0]["telemetry"]["measured_power_w"] = {"__triad_float__": "bogus"}
    assert verify_replay_record(t14).verified is False
    assert verify_replay_record("not-a-mapping").verified is False  # type: ignore[arg-type]
    assert verify_replay_json(123).verified is False  # type: ignore[arg-type]


def test_boundary_conditions_non_json_types_empty_and_mutation_isolation() -> None:
    nodes = [
        _make_node(
            "node-01",
            sample_timestamp_s=970.0,  # exact max_staleness_s = 30.0 -> admitted
            thermal_c=84.999,
            available_mem_gb=2.5,  # exact required 0.5 + reserve 2.0 -> admitted
        ),
        _make_node("node-02", sample_timestamp_s=969.9999),  # stale
        _make_node("node-03", sample_timestamp_s=1_000.0),  # exact now_s -> admitted
        _make_node("node-04", sample_timestamp_s=1_000.0001),  # future
        _make_node("node-05", available_mem_gb=2.4999),  # below reserve
        _make_node("node-06", measured_power_w=complex(1.0, 2.0)),  # non-JSON type
        _make_node("node-07", measured_power_w={"__triad_float__": "nan"}),  # spoofed sentinel
    ]
    req = WorkloadRequest(request_id="bounds-1", objective=ScoringObjective.JOBS_PER_KWH)
    res = score_placement(req, nodes, now_s=1_000.0)
    assert res.admitted is True
    assert {c.node_id for c in res.ranked} == {"node-01", "node-03"}
    by_id = {r.node_id: set(r.codes) for r in res.rejected}
    assert RejectionCode.STALE_TELEMETRY in by_id["node-02"]
    assert RejectionCode.FUTURE_TIMESTAMP in by_id["node-04"]
    assert RejectionCode.INSUFFICIENT_MEMORY in by_id["node-05"]
    assert RejectionCode.INVALID_TYPE in by_id["node-06"]
    assert RejectionCode.INVALID_TYPE in by_id["node-07"]

    # Non-JSON adversarial fields still serialize cleanly and verify on replay.
    rec = build_replay_record(req, nodes, now_s=1_000.0)
    assert verify_replay_json(rec.to_json()).verified is True

    # Mutating to_dict() output must not mutate ReplayRecord state.
    mutated = rec.to_dict()
    mutated["result"]["selected_node_id"] = "tampered"
    assert rec.result["selected_node_id"] != "tampered"
    assert verify_replay_record(rec).verified is True

    # Empty candidate set fails closed cleanly and verifies on replay.
    empty_rec = build_replay_record(req, (), now_s=1_000.0)
    assert empty_rec.result["admitted"] is False
    assert empty_rec.result["selected_node_id"] is None
    assert verify_replay_json(empty_rec.to_json()).verified is True

    # Silicon fleet with expected_meter_source filter rejects mismatched silicon domains.
    psys_fleet = [
        c
        for c in build_synthetic_fleet(now_s=1_000.0, meter_source=MeterSource.RAPL_PSYS)
        if c.node_id != "node-08"
    ]
    pkg_node = _make_node(
        "node-08",
        meter_source=MeterSource.RAPL_PKG,
        includes_wall_overhead=False,
    )
    filtered = score_placement(
        req,
        [*psys_fleet, pkg_node],
        policy=ScoringPolicy(
            expected_meter_source=MeterSource.RAPL_PSYS,
            expected_includes_wall_overhead=False,
        ),
        now_s=1_000.0,
    )
    assert filtered.admitted is True
    assert filtered.meter_scope == "rapl_psys|includes_wall_overhead=false"
    assert [r.node_id for r in filtered.rejected] == ["node-08"]
    assert RejectionCode.METER_SCOPE_MISMATCH in filtered.rejected[0].codes


def test_module_pure_stdlib_no_asserts_and_python_dash_o(tmp_path: Path) -> None:
    mod_path = REPO_ROOT / "triad" / "joule_replay.py"
    source = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(mod_path))

    # Zero assert statements: fail-closed checks must survive python3 -O.
    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert asserts == []

    # Pure stdlib imports only.
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots <= {
        "__future__",
        "collections",
        "dataclasses",
        "enum",
        "hashlib",
        "json",
        "math",
        "typing",
    }

    # Verify standalone execution under `python3 -I -O` without third-party packages.
    script = (
        "import json, sys\n"
        "from importlib.abc import MetaPathFinder\n"
        "BLOCKED = {'numpy', 'openvino', 'matplotlib', 'tokenizers', 'yaml'}\n"
        "class Blocker(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from triad.joule_replay import (\n"
        "    ScoringObjective, WorkloadRequest, build_replay_record,\n"
        "    build_synthetic_fleet, require_zero_speculative_credit, verify_replay_json,\n"
        ")\n"
        "try:\n"
        "    require_zero_speculative_credit(1.0)\n"
        "    raise RuntimeError('should have rejected nonzero speculative_credit_w')\n"
        "except ValueError:\n"
        "    pass\n"
        "fleet = build_synthetic_fleet(now_s=1000.0)\n"
        "req = WorkloadRequest(request_id='opt-check', objective=ScoringObjective.JOBS_PER_KWH)\n"
        "rec = build_replay_record(req, fleet, now_s=1000.0)\n"
        "ver = verify_replay_json(rec.to_json())\n"
        "if not ver.verified:\n"
        "    raise RuntimeError(f'replay failed under -O: {ver.reasons}')\n"
        "out = {'selected': rec.result['selected_node_id'], 'verified': ver.verified}\n"
        "print(json.dumps(out))\n"
    )
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-I", "-O", "-c", script, str(REPO_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    payload = json.loads(proc.stdout)
    assert payload == {"selected": "igpu-01", "verified": True}


def test_huge_rfc8259_integers_fail_closed_without_overflow_error() -> None:
    huge = 10**400
    neg_huge = -(10**400)
    extreme = 10**5000
    req = WorkloadRequest(request_id="huge-int-check", objective=ScoringObjective.JOBS_PER_KWH)
    fleet = build_synthetic_fleet(now_s=1_000.0)
    base_dict = build_replay_record(req, fleet, now_s=1_000.0).to_dict()

    # 1. Direct helper / caller-argument entry points raise ValueError (never OverflowError).
    for bad_int in (huge, neg_huge, extreme):
        with pytest.raises(ValueError):
            require_zero_speculative_credit(bad_int)
        with pytest.raises(ValueError):
            compute_jobs_per_kwh(bad_int, 100.0)
        with pytest.raises(ValueError):
            compute_mJ_per_tok(100.0, bad_int)
        with pytest.raises(ValueError):
            score_placement(req, fleet, now_s=bad_int)
        with pytest.raises(ValueError):
            score_placement(req, fleet, policy=ScoringPolicy(max_staleness_s=bad_int), now_s=1000.0)
        with pytest.raises(ValueError):
            score_placement(
                req,
                fleet,
                policy=ScoringPolicy(speculative_credit_w=bad_int),
                now_s=1_000.0,
            )
        with pytest.raises(ValueError):
            score_placement(
                WorkloadRequest(
                    request_id="huge-req",
                    objective=ScoringObjective.JOBS_PER_KWH,
                    required_mem_gb=bad_int,
                ),
                fleet,
                now_s=1_000.0,
            )

    # 2. Valid RFC 8259 JSON with huge integers fails closed cleanly in verify_replay_json.
    for mutator in (
        lambda d: d.__setitem__("now_s", huge),
        lambda d: d.__setitem__("now_s", neg_huge),
        lambda d: d["policy"].__setitem__("max_staleness_s", huge),
        lambda d: d["policy"].__setitem__("speculative_credit_w", huge),
        lambda d: d["request"].__setitem__("required_mem_gb", huge),
        lambda d: d["candidates"][0]["telemetry"].__setitem__("measured_power_w", huge),
        lambda d: d["candidates"][0]["telemetry"].__setitem__("speculative_credit_w", huge),
        lambda d: d["result"]["ranked"][0].__setitem__("measured_power_w", huge),
    ):
        tampered = copy.deepcopy(base_dict)
        mutator(tampered)
        ver_mem = verify_replay_record(tampered)
        assert ver_mem.verified is False
        assert any("NON_FINITE_VALUE" in r for r in ver_mem.reasons)
        ver_json = verify_replay_json(json.dumps(tampered))
        assert ver_json.verified is False
        assert any("NON_FINITE_VALUE" in r for r in ver_json.reasons)

    # 3. Huge integers inside candidate telemetry produce clean RejectionRecords and replay cleanly.
    candidates = [
        _make_node("node-01", measured_power_w=huge),
        _make_node("node-02", jobs_per_s=neg_huge),
        _make_node("node-03", speculative_credit_w=huge),
        _make_node("node-04", speculative_credit_w=neg_huge),
        _make_node("node-05", measured_power_w=extreme),
        _make_node("node-06", healthy=huge),
        _make_node("node-07", meter_source=huge),
        CandidateNode(node_id="node-08", tier=huge, telemetry=fleet[0].telemetry),  # type: ignore[arg-type]
        CandidateNode(node_id="node-09", tier=ComputeTier.CPU, telemetry=huge),  # type: ignore[arg-type]
    ]
    res = score_placement(req, candidates, now_s=1_000.0)
    assert res.admitted is False
    by_id = {r.node_id: set(r.codes) for r in res.rejected}
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-01"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-02"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-03"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-04"]
    assert RejectionCode.NON_FINITE_VALUE in by_id["node-05"]
    assert RejectionCode.INVALID_TYPE in by_id["node-06"]
    assert RejectionCode.INVALID_METER_SOURCE in by_id["node-07"]
    assert RejectionCode.INVALID_TIER in by_id["node-08"]
    assert RejectionCode.INVALID_TYPE in by_id["node-09"]

    rec = build_replay_record(req, candidates, now_s=1_000.0)
    ver = verify_replay_json(rec.to_json())
    assert ver.verified is True, ver.reasons


def test_invalid_enum_strings_and_nonfinite_telemetry_round_trip() -> None:
    req = WorkloadRequest(request_id="roundtrip-invalid", objective=ScoringObjective.JOBS_PER_KWH)
    candidates: list[CandidateNode] = [
        _make_node("node-01", tier="CPU"),  # type: ignore[arg-type]
        _make_node("node-02", tier="GPU"),  # type: ignore[arg-type]
        _make_node("node-03", tier="BOGUS"),  # type: ignore[arg-type]
        _make_node("node-04", tier=MeterSource.EXTERNAL_WALL_METER),  # type: ignore[arg-type]
        _make_node("node-05", tier=None),  # type: ignore[arg-type]
        _make_node("node-06", tier=complex(1.0, 2.0)),  # type: ignore[arg-type]
        _make_node("node-07", meter_source="external_wall_meter"),
        _make_node("node-08", meter_source="rapl_pkg", includes_wall_overhead=False),
        _make_node("node-09", meter_source="bogus_meter"),
        _make_node("node-10", meter_source=ComputeTier.CPU),
        _make_node("node-11", meter_source=complex(1.0, 2.0)),
        CandidateNode(node_id="node-12", tier=ComputeTier.CPU, telemetry=float("nan")),  # type: ignore[arg-type]
        CandidateNode(node_id="node-13", tier=ComputeTier.CPU, telemetry=float("inf")),  # type: ignore[arg-type]
        CandidateNode(node_id="node-14", tier=ComputeTier.CPU, telemetry=float("-inf")),  # type: ignore[arg-type]
        CandidateNode(node_id="node-15", tier=ComputeTier.CPU, telemetry=-0.0),  # type: ignore[arg-type]
        CandidateNode(node_id="node-16", tier=ComputeTier.CPU, telemetry=ComputeTier.CPU),  # type: ignore[arg-type]
        _make_node("node-17", measured_power_w=ComputeTier.CPU),
    ]
    res = score_placement(req, candidates, now_s=1_000.0)
    assert res.admitted is False
    by_id = {r.node_id: set(r.codes) for r in res.rejected}
    for nid in ("node-01", "node-02", "node-03", "node-04", "node-05", "node-06"):
        assert RejectionCode.INVALID_TIER in by_id[nid]
    for nid in ("node-07", "node-08", "node-09", "node-10", "node-11"):
        assert RejectionCode.INVALID_METER_SOURCE in by_id[nid]
    for nid in ("node-12", "node-13", "node-14", "node-15", "node-16", "node-17"):
        assert RejectionCode.INVALID_TYPE in by_id[nid]

    rec = build_replay_record(req, candidates, now_s=1_000.0)
    by_cand = {c["node_id"]: c for c in rec.candidates}
    # Plain strings matching enum values must retain invalid-type markers, never bare enum strings.
    assert by_cand["node-01"]["tier"] == {"__triad_invalid_type__": "str"}
    assert by_cand["node-07"]["telemetry"]["meter_source"] == {"__triad_invalid_type__": "str"}
    assert by_cand["node-12"]["telemetry"] == {"__triad_float__": "nan"}
    assert by_cand["node-13"]["telemetry"] == {"__triad_float__": "inf"}
    assert by_cand["node-14"]["telemetry"] == {"__triad_float__": "-inf"}
    assert by_cand["node-15"]["telemetry"] == {"__triad_float__": "-0.0"}

    raw_json = rec.to_json()
    assert "NaN" not in raw_json and "Infinity" not in raw_json
    ver = verify_replay_json(raw_json)
    assert ver.verified is True, ver.reasons

    # Tampering serialized invalid-type tag back to bare enum string must fail verification.
    tampered_tier = rec.to_dict()
    next(c for c in tampered_tier["candidates"] if c["node_id"] == "node-01")["tier"] = "CPU"
    assert verify_replay_record(tampered_tier).verified is False

    tampered_meter = rec.to_dict()
    next(c for c in tampered_meter["candidates"] if c["node_id"] == "node-07")["telemetry"][
        "meter_source"
    ] = "external_wall_meter"
    assert verify_replay_record(tampered_meter).verified is False

    tampered_tel = rec.to_dict()
    next(c for c in tampered_tel["candidates"] if c["node_id"] == "node-12")["telemetry"] = {
        "__triad_float__": "bogus"
    }
    assert verify_replay_record(tampered_tel).verified is False


def test_required_plus_reserve_mem_overflow_consistent_for_empty_and_nonempty_candidates() -> None:
    req = WorkloadRequest(
        request_id="mem-overflow",
        objective=ScoringObjective.JOBS_PER_KWH,
        required_mem_gb=1e308,
    )
    policy = ScoringPolicy(min_reserve_mem_gb=1e308)
    valid_node = _make_node("node-01")
    none_tel_node = CandidateNode(node_id="node-02", tier=ComputeTier.CPU, telemetry=None)

    for candidate_list in ((), [none_tel_node], [valid_node]):
        with pytest.raises(ValueError, match="must be finite"):
            score_placement(req, candidate_list, policy=policy, now_s=1_000.0)
        with pytest.raises(ValueError, match="must be finite"):
            build_replay_record(req, candidate_list, policy=policy, now_s=1_000.0)

    # Tampered replay JSON with overflowing required_mem_gb + min_reserve_mem_gb fails cleanly.
    valid_rec = build_replay_record(
        WorkloadRequest(request_id="ok", objective=ScoringObjective.JOBS_PER_KWH),
        [valid_node],
        now_s=1_000.0,
    ).to_dict()
    valid_rec["request"]["required_mem_gb"] = 1e308
    valid_rec["policy"]["min_reserve_mem_gb"] = 1e308
    ver = verify_replay_json(json.dumps(valid_rec))
    assert ver.verified is False
    assert any("must be finite" in r for r in ver.reasons)


def test_new_files_opsec_clean() -> None:
    assert opsec_hygiene_check.scan_repo(REPO_ROOT) == []
