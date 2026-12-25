"""Joule-aware multi-tier placement scorer and deterministic replay verifier.

Pure standard-library module that ranks candidate hosts across CPU, GPU, and
iGPU tiers by ``jobs_per_kwh`` (higher is better) or ``mJ_per_tok`` (lower is
better; capital ``J`` denotes SI millijoules per token, never megajoules).

Core safety invariants (fail-closed, zero reliance on ``assert`` so behavior
is identical under ``python3 -O``):
- Missing, wrong-type (including ``bool`` masquerading as a number), ``NaN``,
  ``+Inf``, ``-Inf``, stale, future-dated, or non-positive telemetry is
  explicitly rejected rather than coerced.
- ``speculative_credit_w == 0.0`` (strictly positive zero; rejects non-zero
  values and IEEE-754 ``-0.0``) is enforced on both scoring policy and every
  candidate telemetry reading.
- Power meter provenance (``meter_source`` and ``includes_wall_overhead``) is
  validated for internal consistency and never silently mixed between
  on-package silicon counters and external wall-meter measurements.
- Deterministic canonical JSON serialization (RFC 8259, sorted keys, no
  duplicate keys, no bare ``NaN``/``Infinity``) and SHA-256 input, output, and
  combined replay digests let any auditor independently replay a decision.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

REPLAY_SCHEMA_VERSION: Final[str] = "triad.joule_replay.v1"
SCORER_VERSION: Final[str] = "1.0.0"
JOULES_PER_KWH: Final[float] = 3_600_000.0
MILLIJOULES_PER_JOULE: Final[float] = 1_000.0

_NONFINITE_TAG: Final[str] = "__triad_float__"
_INVALID_TYPE_TAG: Final[str] = "__triad_invalid_type__"
_SPECIAL_FLOAT_TOKENS: Final[frozenset[str]] = frozenset({"nan", "inf", "-inf", "-0.0"})

_TOP_LEVEL_REPLAY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "scorer_version",
        "now_s",
        "policy",
        "request",
        "candidates",
        "result",
        "input_digest_sha256",
        "output_digest_sha256",
        "replay_digest_sha256",
    }
)
_POLICY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "max_staleness_s",
        "max_future_skew_s",
        "max_thermal_c",
        "min_reserve_mem_gb",
        "speculative_credit_w",
        "expected_meter_source",
        "expected_includes_wall_overhead",
        "require_homogeneous_meter_scope",
        "tier_priority",
    }
)
_REQUEST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "request_id",
        "objective",
        "allowed_tiers",
        "required_mem_gb",
        "min_jobs_per_s",
        "min_tokens_per_s",
        "max_power_w",
    }
)
_CANDIDATE_KEYS: Final[frozenset[str]] = frozenset({"node_id", "tier", "telemetry"})
_TELEMETRY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "measured_power_w",
        "jobs_per_s",
        "tokens_per_s",
        "sample_timestamp_s",
        "meter_source",
        "includes_wall_overhead",
        "thermal_c",
        "available_mem_gb",
        "healthy",
        "speculative_credit_w",
    }
)
_RESULT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "admitted",
        "objective",
        "selected_node_id",
        "selected_tier",
        "speculative_credit_w_enforced",
        "meter_scope",
        "ranked",
        "rejected",
        "notes",
    }
)
_RANKED_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "rank",
        "node_id",
        "tier",
        "jobs_per_kwh",
        "mJ_per_tok",
        "measured_power_w",
        "speculative_credit_w",
        "meter_source",
        "includes_wall_overhead",
        "jobs_per_s",
        "tokens_per_s",
        "sample_age_s",
        "thermal_c",
        "available_mem_gb",
    }
)
_REJECTED_ENTRY_KEYS: Final[frozenset[str]] = frozenset({"node_id", "tier", "codes", "details"})


class ComputeTier(str, Enum):
    """Supported synthetic and live compute tiers."""

    CPU = "CPU"
    GPU = "GPU"
    IGPU = "IGPU"


class MeterSource(str, Enum):
    """Explicit power telemetry origin matching Triad meter-honesty conventions."""

    RAPL_PKG = "rapl_pkg"
    RAPL_PSYS = "rapl_psys"
    NVML_BOARD = "nvml_board"
    EXTERNAL_WALL_METER = "external_wall_meter"


SILICON_METER_SOURCES: Final[frozenset[MeterSource]] = frozenset(
    {MeterSource.RAPL_PKG, MeterSource.RAPL_PSYS, MeterSource.NVML_BOARD}
)
WALL_METER_SOURCES: Final[frozenset[MeterSource]] = frozenset({MeterSource.EXTERNAL_WALL_METER})


class ScoringObjective(str, Enum):
    """Optimization objective for energy-aware placement."""

    JOBS_PER_KWH = "jobs_per_kwh"
    MJ_PER_TOK = "mJ_per_tok"


class RejectionCode(str, Enum):
    """Machine-readable fail-closed rejection reasons."""

    INVALID_NODE_ID = "INVALID_NODE_ID"
    INVALID_TIER = "INVALID_TIER"
    INVALID_METER_SOURCE = "INVALID_METER_SOURCE"
    METER_SCOPE_CONTRADICTION = "METER_SCOPE_CONTRADICTION"
    HETEROGENEOUS_METER_SCOPE = "HETEROGENEOUS_METER_SCOPE"
    METER_SCOPE_MISMATCH = "METER_SCOPE_MISMATCH"
    MISSING_TELEMETRY = "MISSING_TELEMETRY"
    MISSING_FIELD = "MISSING_FIELD"
    INVALID_TYPE = "INVALID_TYPE"
    NON_FINITE_VALUE = "NON_FINITE_VALUE"
    NONZERO_SPECULATIVE_CREDIT = "NONZERO_SPECULATIVE_CREDIT"
    NEGATIVE_ZERO_SPECULATIVE_CREDIT = "NEGATIVE_ZERO_SPECULATIVE_CREDIT"
    STALE_TELEMETRY = "STALE_TELEMETRY"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    NON_POSITIVE_POWER = "NON_POSITIVE_POWER"
    NON_POSITIVE_THROUGHPUT = "NON_POSITIVE_THROUGHPUT"
    NEGATIVE_VALUE = "NEGATIVE_VALUE"
    UNHEALTHY_NODE = "UNHEALTHY_NODE"
    THERMAL_LIMIT_EXCEEDED = "THERMAL_LIMIT_EXCEEDED"
    INSUFFICIENT_MEMORY = "INSUFFICIENT_MEMORY"
    TIER_NOT_ALLOWED = "TIER_NOT_ALLOWED"
    POWER_BUDGET_EXCEEDED = "POWER_BUDGET_EXCEEDED"
    THROUGHPUT_FLOOR_UNMET = "THROUGHPUT_FLOOR_UNMET"


@dataclass(frozen=True)
class NodeTelemetry:
    """Point-in-time power, throughput, thermal, and capacity telemetry for one node."""

    measured_power_w: float | None
    jobs_per_s: float | None
    tokens_per_s: float | None
    sample_timestamp_s: float | None
    meter_source: MeterSource | None
    includes_wall_overhead: bool | None
    thermal_c: float | None
    available_mem_gb: float | None
    healthy: bool | None = True
    speculative_credit_w: float | None = 0.0


@dataclass(frozen=True)
class CandidateNode:
    """Candidate host and its latest telemetry snapshot."""

    node_id: str
    tier: ComputeTier
    telemetry: NodeTelemetry | None


@dataclass(frozen=True)
class ScoringPolicy:
    """Fail-closed freshness, thermal, memory, meter, and credit-enforcement policy."""

    max_staleness_s: float = 30.0
    max_future_skew_s: float = 0.0
    max_thermal_c: float = 85.0
    min_reserve_mem_gb: float = 2.0
    speculative_credit_w: float = 0.0
    expected_meter_source: MeterSource | None = None
    expected_includes_wall_overhead: bool | None = None
    require_homogeneous_meter_scope: bool = True
    tier_priority: tuple[ComputeTier, ...] = (
        ComputeTier.IGPU,
        ComputeTier.GPU,
        ComputeTier.CPU,
    )


@dataclass(frozen=True)
class WorkloadRequest:
    """Placement request and optional power/throughput floors."""

    request_id: str
    objective: ScoringObjective
    allowed_tiers: tuple[ComputeTier, ...] = (
        ComputeTier.CPU,
        ComputeTier.GPU,
        ComputeTier.IGPU,
    )
    required_mem_gb: float = 0.5
    min_jobs_per_s: float | None = None
    min_tokens_per_s: float | None = None
    max_power_w: float | None = None


@dataclass(frozen=True)
class RejectionRecord:
    """Explicit fail-closed rejection record for one candidate node."""

    node_id: str
    tier: str | None
    codes: tuple[RejectionCode, ...]
    details: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "tier": self.tier,
            "codes": [code.value for code in self.codes],
            "details": list(self.details),
        }


@dataclass(frozen=True)
class ScoredCandidate:
    """Admitted, ranked candidate with energy-efficiency metrics."""

    rank: int
    node_id: str
    tier: ComputeTier
    jobs_per_kwh: float | None
    mJ_per_tok: float | None
    measured_power_w: float
    speculative_credit_w: float
    meter_source: MeterSource
    includes_wall_overhead: bool
    jobs_per_s: float | None
    tokens_per_s: float | None
    sample_age_s: float
    thermal_c: float
    available_mem_gb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "node_id": self.node_id,
            "tier": self.tier.value,
            "jobs_per_kwh": self.jobs_per_kwh,
            "mJ_per_tok": self.mJ_per_tok,
            "measured_power_w": self.measured_power_w,
            "speculative_credit_w": self.speculative_credit_w,
            "meter_source": self.meter_source.value,
            "includes_wall_overhead": self.includes_wall_overhead,
            "jobs_per_s": self.jobs_per_s,
            "tokens_per_s": self.tokens_per_s,
            "sample_age_s": self.sample_age_s,
            "thermal_c": self.thermal_c,
            "available_mem_gb": self.available_mem_gb,
        }


@dataclass(frozen=True)
class PlacementScoreResult:
    """Complete deterministic placement scoring outcome."""

    admitted: bool
    objective: ScoringObjective
    selected_node_id: str | None
    selected_tier: ComputeTier | None
    speculative_credit_w_enforced: float
    meter_scope: str | None
    ranked: tuple[ScoredCandidate, ...]
    rejected: tuple[RejectionRecord, ...]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "admitted": self.admitted,
            "objective": self.objective.value,
            "selected_node_id": self.selected_node_id,
            "selected_tier": self.selected_tier.value if self.selected_tier is not None else None,
            "speculative_credit_w_enforced": self.speculative_credit_w_enforced,
            "meter_scope": self.meter_scope,
            "ranked": [entry.to_dict() for entry in self.ranked],
            "rejected": [entry.to_dict() for entry in self.rejected],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ReplayRecord:
    """Self-contained RFC-8259-safe replay artifact with SHA-256 digests."""

    schema_version: str
    scorer_version: str
    now_s: float
    policy: dict[str, Any]
    request: dict[str, Any]
    candidates: tuple[dict[str, Any], ...]
    result: dict[str, Any]
    input_digest_sha256: str
    output_digest_sha256: str
    replay_digest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        loaded = json.loads(self.to_json())
        if not isinstance(loaded, dict):
            raise RuntimeError("serialized ReplayRecord must decode to a JSON object")
        return loaded

    def to_json(self, indent: int | None = None) -> str:
        payload = {
            "schema_version": self.schema_version,
            "scorer_version": self.scorer_version,
            "now_s": self.now_s,
            "policy": self.policy,
            "request": self.request,
            "candidates": list(self.candidates),
            "result": self.result,
            "input_digest_sha256": self.input_digest_sha256,
            "output_digest_sha256": self.output_digest_sha256,
            "replay_digest_sha256": self.replay_digest_sha256,
        }
        return json.dumps(
            payload,
            sort_keys=True,
            indent=indent,
            separators=None if indent is not None else (",", ":"),
            allow_nan=False,
        )


@dataclass(frozen=True)
class ReplayVerification:
    """Result of deterministically replaying and verifying a ``ReplayRecord``."""

    verified: bool
    reasons: tuple[str, ...]
    input_digest_sha256: str | None
    output_digest_sha256: str | None
    replay_digest_sha256: str | None
    expected_replay_digest_sha256: str | None


@dataclass(frozen=True)
class _InvalidTypeMarker:
    type_name: str


def _is_negative_zero(value: float) -> bool:
    return value == 0.0 and math.copysign(1.0, value) < 0.0


def _normalize_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _is_real_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _to_finite_float(value: object, *, field_name: str) -> float:
    if not _is_real_number(value):
        raise ValueError(f"{field_name} must be a real number (not bool), got {type(value)!r}")
    try:
        num = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise ValueError(f"{field_name} overflows finite IEEE-754 float") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return num


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _format_meter_scope(meter_source: MeterSource, includes_wall_overhead: bool) -> str:
    wall_flag = "true" if includes_wall_overhead else "false"
    return f"{meter_source.value}|includes_wall_overhead={wall_flag}"


def _is_valid_sha256_hex(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def _display_type_name(value: object) -> str:
    if isinstance(value, _InvalidTypeMarker):
        return value.type_name
    return type(value).__name__


def _encode_telemetry_field(value: Any) -> Any:
    if value is None or type(value) is bool or type(value) is str:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            as_float = float(value)
        except OverflowError:
            return {_NONFINITE_TAG: "inf" if value > 0 else "-inf"}
        if not math.isfinite(as_float):
            return {_NONFINITE_TAG: "inf" if value > 0 else "-inf"}
        return int(value)
    if isinstance(value, float):
        if math.isnan(value):
            return {_NONFINITE_TAG: "nan"}
        if math.isinf(value):
            return {_NONFINITE_TAG: "inf" if value > 0.0 else "-inf"}
        if _is_negative_zero(value):
            return {_NONFINITE_TAG: "-0.0"}
        return float(value)
    if isinstance(value, _InvalidTypeMarker):
        return {_INVALID_TYPE_TAG: value.type_name}
    return {_INVALID_TYPE_TAG: type(value).__name__}


def _encode_enum_field(value: Any, *, enum_cls: type[Enum], allow_none: bool) -> Any:
    if isinstance(value, enum_cls):
        return value.value
    if allow_none and value is None:
        return None
    return {_INVALID_TYPE_TAG: _display_type_name(value)}


def _encode_bool_field(value: Any) -> Any:
    if value is None or type(value) is bool:
        return value
    return {_INVALID_TYPE_TAG: _display_type_name(value)}


def _encode_invalid_telemetry(value: Any) -> Any:
    if type(value) is bool or type(value) is str:
        return value
    if type(value) is int:
        try:
            as_float = float(value)
        except OverflowError:
            return {_INVALID_TYPE_TAG: "int"}
        if not math.isfinite(as_float):
            return {_INVALID_TYPE_TAG: "int"}
        return value
    if type(value) is float:
        return _encode_telemetry_field(value)
    return {_INVALID_TYPE_TAG: _display_type_name(value)}


def _decode_telemetry_field(value: Any) -> Any:
    if isinstance(value, dict):
        if len(value) == 1 and _NONFINITE_TAG in value:
            token = value[_NONFINITE_TAG]
            if isinstance(token, str) and token in _SPECIAL_FLOAT_TOKENS:
                return float(token)
            raise ValueError(f"invalid non-finite float marker: {token!r}")
        if len(value) == 1 and _INVALID_TYPE_TAG in value:
            type_name = value[_INVALID_TYPE_TAG]
            if isinstance(type_name, str) and type_name:
                return _InvalidTypeMarker(type_name)
            raise ValueError(f"invalid type marker: {type_name!r}")
        return _InvalidTypeMarker("dict")
    if isinstance(value, list):
        return _InvalidTypeMarker("list")
    return value


def _check_json_tree_clean(value: Any, *, path: str) -> None:
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        try:
            as_float = float(value)
        except OverflowError as exc:
            raise ValueError(f"NON_FINITE_VALUE: integer overflows finite float at {path}") from exc
        if not math.isfinite(as_float):
            raise ValueError(f"NON_FINITE_VALUE: integer overflows finite float at {path}")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"NON_FINITE_VALUE: non-finite float at {path}")
        if _is_negative_zero(value):
            raise ValueError(f"NEGATIVE_ZERO_VALUE: negative zero float at {path}")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _check_json_tree_clean(item, path=f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"INVALID_TYPE: non-string dict key at {path}")
            _check_json_tree_clean(item, path=f"{path}.{key}")
        return
    raise ValueError(f"INVALID_TYPE: unsupported JSON value type {type(value).__name__} at {path}")


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"DUPLICATE_JSON_KEY: duplicate key {key!r}")
        out[key] = value
    return out


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"NON_FINITE_VALUE: forbidden RFC 8259 constant {token!r}")


def require_zero_speculative_credit(
    value: object,
    *,
    field_name: str = "speculative_credit_w",
) -> float:
    """Enforce that ``speculative_credit_w`` is strictly positive ``0.0``.

    Rejects ``None``, booleans, strings, ``NaN``, ``+Inf``, ``-Inf``, non-zero
    values (positive or negative), and IEEE-754 ``-0.0``.
    """
    if value is None:
        raise ValueError(f"{RejectionCode.MISSING_FIELD.value}: {field_name} is missing")
    if not _is_real_number(value):
        raise ValueError(
            f"{RejectionCode.INVALID_TYPE.value}: {field_name} must be a real number, "
            f"got {_display_type_name(value)}"
        )
    try:
        credit = float(value)  # type: ignore[arg-type]
    except OverflowError as exc:
        raise ValueError(
            f"{RejectionCode.NON_FINITE_VALUE.value}: {field_name} must be finite"
        ) from exc
    if not math.isfinite(credit):
        raise ValueError(f"{RejectionCode.NON_FINITE_VALUE.value}: {field_name} must be finite")
    if _is_negative_zero(credit):
        raise ValueError(
            f"{RejectionCode.NEGATIVE_ZERO_SPECULATIVE_CREDIT.value}: "
            f"{field_name} must be +0.0, not -0.0"
        )
    if credit != 0.0:
        raise ValueError(
            f"{RejectionCode.NONZERO_SPECULATIVE_CREDIT.value}: "
            f"{field_name} must be exactly 0.0, got {credit!r}"
        )
    return 0.0


def compute_jobs_per_kwh(
    jobs_per_s: float,
    measured_power_w: float,
    *,
    speculative_credit_w: float = 0.0,
) -> float:
    """Compute ``jobs_per_kwh`` from strictly measured power and throughput.

    Formula: ``(jobs_per_s * 3_600_000.0) / measured_power_w``.
    """
    require_zero_speculative_credit(speculative_credit_w)
    rate = _to_finite_float(jobs_per_s, field_name="jobs_per_s")
    power_w = _to_finite_float(measured_power_w, field_name="measured_power_w")
    if rate <= 0.0:
        raise ValueError(f"jobs_per_s must be positive, got {rate!r}")
    if power_w <= 0.0:
        raise ValueError(f"measured_power_w must be positive, got {power_w!r}")
    result = (rate / power_w) * JOULES_PER_KWH
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"computed jobs_per_kwh is not positive finite: {result!r}")
    return result


def compute_mJ_per_tok(
    tokens_per_s: float,
    measured_power_w: float,
    *,
    speculative_credit_w: float = 0.0,
) -> float:
    """Compute SI ``mJ_per_tok`` (millijoules per token) from measured power.

    Formula: ``(measured_power_w * 1_000.0) / tokens_per_s``.
    """
    require_zero_speculative_credit(speculative_credit_w)
    rate = _to_finite_float(tokens_per_s, field_name="tokens_per_s")
    power_w = _to_finite_float(measured_power_w, field_name="measured_power_w")
    if rate <= 0.0:
        raise ValueError(f"tokens_per_s must be positive, got {rate!r}")
    if power_w <= 0.0:
        raise ValueError(f"measured_power_w must be positive, got {power_w!r}")
    result = (power_w / rate) * MILLIJOULES_PER_JOULE
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"computed mJ_per_tok is not positive finite: {result!r}")
    return result


def _validate_meter_enum(value: object, *, field_name: str) -> MeterSource:
    if isinstance(value, MeterSource):
        return value
    raise ValueError(f"{field_name} must be a MeterSource, got {value!r}")


def _validate_policy(policy: ScoringPolicy) -> ScoringPolicy:
    require_zero_speculative_credit(
        policy.speculative_credit_w, field_name="policy.speculative_credit_w"
    )
    max_staleness = _to_finite_float(policy.max_staleness_s, field_name="policy.max_staleness_s")
    if max_staleness < 0.0:
        raise ValueError(f"policy.max_staleness_s must be >= 0.0, got {max_staleness!r}")
    max_future = _to_finite_float(policy.max_future_skew_s, field_name="policy.max_future_skew_s")
    if max_future < 0.0:
        raise ValueError(f"policy.max_future_skew_s must be >= 0.0, got {max_future!r}")
    max_thermal = _to_finite_float(policy.max_thermal_c, field_name="policy.max_thermal_c")
    min_reserve = _to_finite_float(
        policy.min_reserve_mem_gb, field_name="policy.min_reserve_mem_gb"
    )
    if min_reserve < 0.0:
        raise ValueError(f"policy.min_reserve_mem_gb must be >= 0.0, got {min_reserve!r}")
    if type(policy.require_homogeneous_meter_scope) is not bool:
        raise ValueError("policy.require_homogeneous_meter_scope must be a strict bool")
    if policy.expected_meter_source is not None:
        _validate_meter_enum(
            policy.expected_meter_source, field_name="policy.expected_meter_source"
        )
    if (
        policy.expected_includes_wall_overhead is not None
        and type(policy.expected_includes_wall_overhead) is not bool
    ):
        raise ValueError("policy.expected_includes_wall_overhead must be a strict bool or None")
    if (
        policy.expected_meter_source is not None
        and policy.expected_includes_wall_overhead is not None
    ):
        expected_wall = policy.expected_meter_source in WALL_METER_SOURCES
        if policy.expected_includes_wall_overhead is not expected_wall:
            raise ValueError(
                "policy expected_meter_source contradicts expected_includes_wall_overhead"
            )
    if not isinstance(policy.tier_priority, tuple):
        raise ValueError("policy.tier_priority must be a tuple of ComputeTier")
    if len(policy.tier_priority) != len(ComputeTier) or set(policy.tier_priority) != set(
        ComputeTier
    ):
        raise ValueError("policy.tier_priority must contain every ComputeTier exactly once")
    if any(not isinstance(tier, ComputeTier) for tier in policy.tier_priority):
        raise ValueError("policy.tier_priority entries must be ComputeTier values")
    return ScoringPolicy(
        max_staleness_s=_normalize_zero(max_staleness),
        max_future_skew_s=_normalize_zero(max_future),
        max_thermal_c=_normalize_zero(max_thermal),
        min_reserve_mem_gb=_normalize_zero(min_reserve),
        speculative_credit_w=0.0,
        expected_meter_source=policy.expected_meter_source,
        expected_includes_wall_overhead=policy.expected_includes_wall_overhead,
        require_homogeneous_meter_scope=policy.require_homogeneous_meter_scope,
        tier_priority=policy.tier_priority,
    )


def _validate_request(request: WorkloadRequest) -> WorkloadRequest:
    if not isinstance(request.request_id, str) or not request.request_id.strip():
        raise ValueError("request.request_id must be a non-empty string")
    if not isinstance(request.objective, ScoringObjective):
        raise ValueError(f"request.objective must be a ScoringObjective, got {request.objective!r}")
    if not isinstance(request.allowed_tiers, tuple) or not request.allowed_tiers:
        raise ValueError("request.allowed_tiers must be a non-empty tuple of ComputeTier")
    if any(not isinstance(t, ComputeTier) for t in request.allowed_tiers):
        raise ValueError("request.allowed_tiers entries must be ComputeTier values")
    if len(set(request.allowed_tiers)) != len(request.allowed_tiers):
        raise ValueError("request.allowed_tiers must not contain duplicates")
    req_mem = _to_finite_float(request.required_mem_gb, field_name="request.required_mem_gb")
    if req_mem < 0.0:
        raise ValueError(f"request.required_mem_gb must be >= 0.0, got {req_mem!r}")
    min_jobs: float | None = None
    if request.min_jobs_per_s is not None:
        min_jobs = _to_finite_float(request.min_jobs_per_s, field_name="request.min_jobs_per_s")
        if min_jobs <= 0.0:
            raise ValueError(f"request.min_jobs_per_s must be positive, got {min_jobs!r}")
    min_toks: float | None = None
    if request.min_tokens_per_s is not None:
        min_toks = _to_finite_float(request.min_tokens_per_s, field_name="request.min_tokens_per_s")
        if min_toks <= 0.0:
            raise ValueError(f"request.min_tokens_per_s must be positive, got {min_toks!r}")
    max_power: float | None = None
    if request.max_power_w is not None:
        max_power = _to_finite_float(request.max_power_w, field_name="request.max_power_w")
        if max_power <= 0.0:
            raise ValueError(f"request.max_power_w must be positive, got {max_power!r}")
    return WorkloadRequest(
        request_id=request.request_id,
        objective=request.objective,
        allowed_tiers=request.allowed_tiers,
        required_mem_gb=_normalize_zero(req_mem),
        min_jobs_per_s=min_jobs,
        min_tokens_per_s=min_toks,
        max_power_w=max_power,
    )


def _validate_now_s(now_s: float) -> float:
    ts = _to_finite_float(now_s, field_name="now_s")
    if ts < 0.0:
        raise ValueError(f"now_s must be >= 0.0, got {ts!r}")
    return _normalize_zero(ts)


def _validate_min_required_mem_gb(request: WorkloadRequest, policy: ScoringPolicy) -> float:
    min_required_mem = request.required_mem_gb + policy.min_reserve_mem_gb
    if not math.isfinite(min_required_mem):
        raise ValueError("request.required_mem_gb + policy.min_reserve_mem_gb must be finite")
    return min_required_mem


def _check_unique_candidates(candidates: Sequence[CandidateNode]) -> None:
    seen: set[str] = set()
    for cand in candidates:
        if not isinstance(cand.node_id, str):
            raise ValueError(f"candidate.node_id must be a str, got {type(cand.node_id).__name__}")
        if cand.node_id in seen:
            raise ValueError(f"duplicate candidate node_id: {cand.node_id!r}")
        seen.add(cand.node_id)


def _validate_numeric_field(
    value: object,
    *,
    field_name: str,
    required: bool,
    codes: list[RejectionCode],
    details: list[str],
    require_positive: bool = False,
    require_non_negative: bool = False,
) -> float | None:
    if value is None:
        if required:
            codes.append(RejectionCode.MISSING_FIELD)
            details.append(f"{field_name} is missing")
        return None
    if not _is_real_number(value):
        codes.append(RejectionCode.INVALID_TYPE)
        details.append(f"{field_name} must be a real number, got {_display_type_name(value)}")
        return None
    try:
        num = float(value)  # type: ignore[arg-type]
    except OverflowError:
        sign_label = "-inf" if isinstance(value, int) and value < 0 else "inf"
        codes.append(RejectionCode.NON_FINITE_VALUE)
        details.append(f"{field_name} must be finite, got {sign_label}")
        return None
    if not math.isfinite(num):
        codes.append(RejectionCode.NON_FINITE_VALUE)
        details.append(f"{field_name} must be finite, got {value!r}")
        return None
    if require_positive and num <= 0.0:
        code = (
            RejectionCode.NON_POSITIVE_POWER
            if field_name == "measured_power_w"
            else RejectionCode.NON_POSITIVE_THROUGHPUT
        )
        codes.append(code)
        details.append(f"{field_name} must be > 0.0, got {num!r}")
        return None
    if require_non_negative and num < 0.0:
        codes.append(RejectionCode.NEGATIVE_VALUE)
        details.append(f"{field_name} must be >= 0.0, got {num!r}")
        return None
    return _normalize_zero(num)


def _evaluate_candidate(
    candidate: CandidateNode,
    *,
    request: WorkloadRequest,
    policy: ScoringPolicy,
    now_s: float,
) -> tuple[ScoredCandidate | None, RejectionRecord | None]:
    codes: list[RejectionCode] = []
    details: list[str] = []

    node_id = candidate.node_id
    tier_raw: object = candidate.tier
    tier_label: str | None = tier_raw.value if isinstance(tier_raw, ComputeTier) else None
    if not isinstance(node_id, str) or not node_id.strip() or node_id != node_id.strip():
        codes.append(RejectionCode.INVALID_NODE_ID)
        details.append(f"invalid node_id: {node_id!r}")

    tier: ComputeTier | None = None
    if isinstance(tier_raw, ComputeTier):
        tier = tier_raw
    else:
        codes.append(RejectionCode.INVALID_TIER)
        details.append(
            f"invalid compute tier: expected ComputeTier, got {_display_type_name(tier_raw)}"
        )

    if tier is not None and tier not in request.allowed_tiers:
        codes.append(RejectionCode.TIER_NOT_ALLOWED)
        details.append(f"tier {tier.value} not in allowed_tiers")

    tel = candidate.telemetry
    if tel is None:
        codes.append(RejectionCode.MISSING_TELEMETRY)
        details.append("telemetry snapshot is missing")
        return None, RejectionRecord(
            node_id=node_id,
            tier=tier_label,
            codes=tuple(codes),
            details=tuple(details),
        )
    if not isinstance(tel, NodeTelemetry):
        codes.append(RejectionCode.INVALID_TYPE)
        details.append(f"telemetry must be NodeTelemetry, got {_display_type_name(tel)}")
        return None, RejectionRecord(
            node_id=node_id,
            tier=tier_label,
            codes=tuple(codes),
            details=tuple(details),
        )

    # Strict health boolean check.
    if tel.healthy is None:
        codes.append(RejectionCode.MISSING_FIELD)
        details.append("healthy is missing")
    elif type(tel.healthy) is not bool:
        codes.append(RejectionCode.INVALID_TYPE)
        details.append(f"healthy must be a strict bool, got {_display_type_name(tel.healthy)}")
    elif not tel.healthy:
        codes.append(RejectionCode.UNHEALTHY_NODE)
        details.append("node reported unhealthy")

    # Strict speculative_credit_w == +0.0 enforcement.
    try:
        credit_w = require_zero_speculative_credit(tel.speculative_credit_w)
    except ValueError as exc:
        msg = str(exc)
        prefix = msg.split(":", 1)[0]
        try:
            code = RejectionCode(prefix)
        except ValueError:
            code = RejectionCode.NONZERO_SPECULATIVE_CREDIT
        codes.append(code)
        details.append(msg)
        credit_w = 0.0

    # Strict meter provenance and wall-overhead consistency.
    meter_source: MeterSource | None = None
    if tel.meter_source is None:
        codes.append(RejectionCode.MISSING_FIELD)
        details.append("meter_source is missing")
    elif isinstance(tel.meter_source, MeterSource):
        meter_source = tel.meter_source
    else:
        codes.append(RejectionCode.INVALID_METER_SOURCE)
        details.append(
            "invalid meter_source: expected MeterSource, "
            f"got {_display_type_name(tel.meter_source)}"
        )

    includes_wall: bool | None = None
    if tel.includes_wall_overhead is None:
        codes.append(RejectionCode.MISSING_FIELD)
        details.append("includes_wall_overhead is missing")
    elif type(tel.includes_wall_overhead) is not bool:
        codes.append(RejectionCode.INVALID_TYPE)
        details.append(
            "includes_wall_overhead must be a strict bool, "
            f"got {_display_type_name(tel.includes_wall_overhead)}"
        )
    else:
        includes_wall = tel.includes_wall_overhead

    if meter_source is not None and includes_wall is not None:
        expected_wall = meter_source in WALL_METER_SOURCES
        if includes_wall is not expected_wall:
            codes.append(RejectionCode.METER_SCOPE_CONTRADICTION)
            details.append(
                f"meter_source={meter_source.value} contradicts "
                f"includes_wall_overhead={includes_wall}"
            )
        if (
            policy.expected_meter_source is not None
            and meter_source != policy.expected_meter_source
        ):
            codes.append(RejectionCode.METER_SCOPE_MISMATCH)
            details.append(
                f"meter_source={meter_source.value} != "
                f"expected={policy.expected_meter_source.value}"
            )
        if (
            policy.expected_includes_wall_overhead is not None
            and includes_wall is not policy.expected_includes_wall_overhead
        ):
            codes.append(RejectionCode.METER_SCOPE_MISMATCH)
            details.append(
                f"includes_wall_overhead={includes_wall} != "
                f"expected={policy.expected_includes_wall_overhead}"
            )

    # Strict numeric validations (even non-objective fields are validated if present).
    power_w = _validate_numeric_field(
        tel.measured_power_w,
        field_name="measured_power_w",
        required=True,
        codes=codes,
        details=details,
        require_positive=True,
    )
    jobs_per_s = _validate_numeric_field(
        tel.jobs_per_s,
        field_name="jobs_per_s",
        required=(
            request.objective == ScoringObjective.JOBS_PER_KWH or request.min_jobs_per_s is not None
        ),
        codes=codes,
        details=details,
        require_positive=True,
    )
    tokens_per_s = _validate_numeric_field(
        tel.tokens_per_s,
        field_name="tokens_per_s",
        required=(
            request.objective == ScoringObjective.MJ_PER_TOK or request.min_tokens_per_s is not None
        ),
        codes=codes,
        details=details,
        require_positive=True,
    )
    sample_ts = _validate_numeric_field(
        tel.sample_timestamp_s,
        field_name="sample_timestamp_s",
        required=True,
        codes=codes,
        details=details,
        require_non_negative=True,
    )
    thermal_c = _validate_numeric_field(
        tel.thermal_c,
        field_name="thermal_c",
        required=True,
        codes=codes,
        details=details,
    )
    avail_mem_gb = _validate_numeric_field(
        tel.available_mem_gb,
        field_name="available_mem_gb",
        required=True,
        codes=codes,
        details=details,
        require_non_negative=True,
    )

    sample_age_s: float | None = None
    if sample_ts is not None:
        raw_age = now_s - sample_ts
        if not math.isfinite(raw_age):
            codes.append(RejectionCode.NON_FINITE_VALUE)
            details.append("sample age calculation overflowed to non-finite value")
        elif raw_age < -policy.max_future_skew_s:
            codes.append(RejectionCode.FUTURE_TIMESTAMP)
            details.append(
                f"sample_timestamp_s={sample_ts!r} exceeds now_s={now_s!r} "
                f"+ max_future_skew_s={policy.max_future_skew_s!r}"
            )
        elif raw_age > policy.max_staleness_s:
            codes.append(RejectionCode.STALE_TELEMETRY)
            details.append(
                f"sample_age_s={raw_age!r} exceeds max_staleness_s={policy.max_staleness_s!r}"
            )
        else:
            sample_age_s = _normalize_zero(raw_age)

    if thermal_c is not None and thermal_c >= policy.max_thermal_c:
        codes.append(RejectionCode.THERMAL_LIMIT_EXCEEDED)
        details.append(f"thermal_c={thermal_c!r} >= max_thermal_c={policy.max_thermal_c!r}")

    min_required_mem = _validate_min_required_mem_gb(request, policy)
    if avail_mem_gb is not None and avail_mem_gb < min_required_mem:
        codes.append(RejectionCode.INSUFFICIENT_MEMORY)
        details.append(f"available_mem_gb={avail_mem_gb!r} < required+reserve={min_required_mem!r}")

    if power_w is not None and request.max_power_w is not None and power_w > request.max_power_w:
        codes.append(RejectionCode.POWER_BUDGET_EXCEEDED)
        details.append(f"measured_power_w={power_w!r} > max_power_w={request.max_power_w!r}")

    if (
        jobs_per_s is not None
        and request.min_jobs_per_s is not None
        and jobs_per_s < request.min_jobs_per_s
    ):
        codes.append(RejectionCode.THROUGHPUT_FLOOR_UNMET)
        details.append(f"jobs_per_s={jobs_per_s!r} < min_jobs_per_s={request.min_jobs_per_s!r}")

    if (
        tokens_per_s is not None
        and request.min_tokens_per_s is not None
        and tokens_per_s < request.min_tokens_per_s
    ):
        codes.append(RejectionCode.THROUGHPUT_FLOOR_UNMET)
        details.append(
            f"tokens_per_s={tokens_per_s!r} < min_tokens_per_s={request.min_tokens_per_s!r}"
        )

    jobs_per_kwh: float | None = None
    mj_per_tok: float | None = None
    if power_w is not None:
        if jobs_per_s is not None:
            try:
                jobs_per_kwh = compute_jobs_per_kwh(
                    jobs_per_s, power_w, speculative_credit_w=credit_w
                )
            except ValueError as exc:
                codes.append(RejectionCode.NON_FINITE_VALUE)
                details.append(f"jobs_per_kwh overflow/invalid: {exc}")
        if tokens_per_s is not None:
            try:
                mj_per_tok = compute_mJ_per_tok(
                    tokens_per_s, power_w, speculative_credit_w=credit_w
                )
            except ValueError as exc:
                codes.append(RejectionCode.NON_FINITE_VALUE)
                details.append(f"mJ_per_tok overflow/invalid: {exc}")

    if codes:
        return None, RejectionRecord(
            node_id=node_id,
            tier=tier_label,
            codes=tuple(codes),
            details=tuple(details),
        )

    # All required fields are proven present and valid above; guard explicitly for -O safety.
    if (
        tier is None
        or power_w is None
        or meter_source is None
        or includes_wall is None
        or sample_age_s is None
        or thermal_c is None
        or avail_mem_gb is None
    ):
        return None, RejectionRecord(
            node_id=node_id,
            tier=tier_label,
            codes=(RejectionCode.MISSING_FIELD,),
            details=("internal fail-closed guard: required validated field missing",),
        )

    if request.objective == ScoringObjective.JOBS_PER_KWH and jobs_per_kwh is None:
        return None, RejectionRecord(
            node_id=node_id,
            tier=tier_label,
            codes=(RejectionCode.MISSING_FIELD,),
            details=("jobs_per_kwh unavailable",),
        )
    if request.objective == ScoringObjective.MJ_PER_TOK and mj_per_tok is None:
        return None, RejectionRecord(
            node_id=node_id,
            tier=tier_label,
            codes=(RejectionCode.MISSING_FIELD,),
            details=("mJ_per_tok unavailable",),
        )

    return (
        ScoredCandidate(
            rank=0,
            node_id=node_id,
            tier=tier,
            jobs_per_kwh=jobs_per_kwh,
            mJ_per_tok=mj_per_tok,
            measured_power_w=power_w,
            speculative_credit_w=0.0,
            meter_source=meter_source,
            includes_wall_overhead=includes_wall,
            jobs_per_s=jobs_per_s,
            tokens_per_s=tokens_per_s,
            sample_age_s=sample_age_s,
            thermal_c=thermal_c,
            available_mem_gb=avail_mem_gb,
        ),
        None,
    )


def _rank_key(
    candidate: ScoredCandidate,
    *,
    objective: ScoringObjective,
    tier_rank: Mapping[ComputeTier, int],
) -> tuple[Any, ...]:
    if objective == ScoringObjective.JOBS_PER_KWH:
        primary = -(candidate.jobs_per_kwh if candidate.jobs_per_kwh is not None else 0.0)
        secondary = (0, candidate.mJ_per_tok) if candidate.mJ_per_tok is not None else (1, 0.0)
    else:
        primary = candidate.mJ_per_tok if candidate.mJ_per_tok is not None else 0.0
        secondary = (0, -candidate.jobs_per_kwh) if candidate.jobs_per_kwh is not None else (1, 0.0)
    return (
        primary,
        secondary,
        candidate.measured_power_w,
        tier_rank[candidate.tier],
        candidate.node_id,
    )


def score_placement(
    request: WorkloadRequest,
    candidates: Sequence[CandidateNode],
    *,
    policy: ScoringPolicy | None = None,
    now_s: float,
) -> PlacementScoreResult:
    """Rank candidate nodes by energy efficiency with strict fail-closed guards.

    Raises ``ValueError`` only for invalid caller arguments (policy, request,
    ``now_s``, or duplicate ``node_id``). Invalid node telemetry produces an
    explicit ``RejectionRecord`` and never enters ``ranked``.
    """
    active_policy = _validate_policy(policy if policy is not None else ScoringPolicy())
    active_request = _validate_request(request)
    _validate_min_required_mem_gb(active_request, active_policy)
    active_now_s = _validate_now_s(now_s)
    _check_unique_candidates(candidates)

    eligible: list[ScoredCandidate] = []
    rejected: list[RejectionRecord] = []
    notes: list[str] = []

    for cand in candidates:
        scored, rej = _evaluate_candidate(
            cand, request=active_request, policy=active_policy, now_s=active_now_s
        )
        if scored is not None:
            eligible.append(scored)
        elif rej is not None:
            rejected.append(rej)

    if not eligible:
        rejected.sort(key=lambda r: r.node_id)
        notes.append("no eligible candidates after fail-closed telemetry and policy guards")
        return PlacementScoreResult(
            admitted=False,
            objective=active_request.objective,
            selected_node_id=None,
            selected_tier=None,
            speculative_credit_w_enforced=0.0,
            meter_scope=None,
            ranked=(),
            rejected=tuple(rejected),
            notes=tuple(notes),
        )

    distinct_scopes = sorted(
        {_format_meter_scope(c.meter_source, c.includes_wall_overhead) for c in eligible}
    )
    meter_scope: str
    if len(distinct_scopes) > 1:
        if active_policy.require_homogeneous_meter_scope:
            joined = ", ".join(distinct_scopes)
            for c in eligible:
                rejected.append(
                    RejectionRecord(
                        node_id=c.node_id,
                        tier=c.tier.value,
                        codes=(RejectionCode.HETEROGENEOUS_METER_SCOPE,),
                        details=(
                            "mixed power meter scopes cannot be ranked together "
                            f"under require_homogeneous_meter_scope=True ({joined})",
                        ),
                    )
                )
            rejected.sort(key=lambda r: r.node_id)
            notes.append(f"rejected heterogeneous meter scopes: {joined}")
            return PlacementScoreResult(
                admitted=False,
                objective=active_request.objective,
                selected_node_id=None,
                selected_tier=None,
                speculative_credit_w_enforced=0.0,
                meter_scope="heterogeneous",
                ranked=(),
                rejected=tuple(rejected),
                notes=tuple(notes),
            )
        meter_scope = "mixed"
        notes.append(
            "heterogeneous meter scopes ranked explicitly (require_homogeneous_meter_scope=False): "
            + ", ".join(distinct_scopes)
        )
    else:
        meter_scope = distinct_scopes[0]

    tier_rank = {tier: idx for idx, tier in enumerate(active_policy.tier_priority)}
    eligible.sort(
        key=lambda c: _rank_key(c, objective=active_request.objective, tier_rank=tier_rank)
    )
    ranked = tuple(
        ScoredCandidate(
            rank=idx,
            node_id=c.node_id,
            tier=c.tier,
            jobs_per_kwh=c.jobs_per_kwh,
            mJ_per_tok=c.mJ_per_tok,
            measured_power_w=c.measured_power_w,
            speculative_credit_w=0.0,
            meter_source=c.meter_source,
            includes_wall_overhead=c.includes_wall_overhead,
            jobs_per_s=c.jobs_per_s,
            tokens_per_s=c.tokens_per_s,
            sample_age_s=c.sample_age_s,
            thermal_c=c.thermal_c,
            available_mem_gb=c.available_mem_gb,
        )
        for idx, c in enumerate(eligible, start=1)
    )
    rejected.sort(key=lambda r: r.node_id)

    best = ranked[0]
    return PlacementScoreResult(
        admitted=True,
        objective=active_request.objective,
        selected_node_id=best.node_id,
        selected_tier=best.tier,
        speculative_credit_w_enforced=0.0,
        meter_scope=meter_scope,
        ranked=ranked,
        rejected=tuple(rejected),
        notes=tuple(notes),
    )


def _serialize_policy(policy: ScoringPolicy) -> dict[str, Any]:
    return {
        "max_staleness_s": policy.max_staleness_s,
        "max_future_skew_s": policy.max_future_skew_s,
        "max_thermal_c": policy.max_thermal_c,
        "min_reserve_mem_gb": policy.min_reserve_mem_gb,
        "speculative_credit_w": policy.speculative_credit_w,
        "expected_meter_source": (
            policy.expected_meter_source.value if policy.expected_meter_source is not None else None
        ),
        "expected_includes_wall_overhead": policy.expected_includes_wall_overhead,
        "require_homogeneous_meter_scope": policy.require_homogeneous_meter_scope,
        "tier_priority": [tier.value for tier in policy.tier_priority],
    }


def _serialize_request(request: WorkloadRequest) -> dict[str, Any]:
    return {
        "request_id": request.request_id,
        "objective": request.objective.value,
        "allowed_tiers": [tier.value for tier in request.allowed_tiers],
        "required_mem_gb": request.required_mem_gb,
        "min_jobs_per_s": request.min_jobs_per_s,
        "min_tokens_per_s": request.min_tokens_per_s,
        "max_power_w": request.max_power_w,
    }


def _serialize_candidate(candidate: CandidateNode) -> dict[str, Any]:
    encoded_tier = _encode_enum_field(candidate.tier, enum_cls=ComputeTier, allow_none=False)
    if candidate.telemetry is None:
        return {
            "node_id": candidate.node_id,
            "tier": encoded_tier,
            "telemetry": None,
        }
    if isinstance(candidate.telemetry, NodeTelemetry):
        tel = candidate.telemetry
        tel_dict: dict[str, Any] = {
            "measured_power_w": _encode_telemetry_field(tel.measured_power_w),
            "jobs_per_s": _encode_telemetry_field(tel.jobs_per_s),
            "tokens_per_s": _encode_telemetry_field(tel.tokens_per_s),
            "sample_timestamp_s": _encode_telemetry_field(tel.sample_timestamp_s),
            "meter_source": _encode_enum_field(
                tel.meter_source, enum_cls=MeterSource, allow_none=True
            ),
            "includes_wall_overhead": _encode_bool_field(tel.includes_wall_overhead),
            "thermal_c": _encode_telemetry_field(tel.thermal_c),
            "available_mem_gb": _encode_telemetry_field(tel.available_mem_gb),
            "healthy": _encode_bool_field(tel.healthy),
            "speculative_credit_w": _encode_telemetry_field(tel.speculative_credit_w),
        }
        return {
            "node_id": candidate.node_id,
            "tier": encoded_tier,
            "telemetry": tel_dict,
        }
    return {
        "node_id": candidate.node_id,
        "tier": encoded_tier,
        "telemetry": _encode_invalid_telemetry(candidate.telemetry),
    }


def _compute_digests(
    *,
    schema_version: str,
    scorer_version: str,
    now_s: float,
    policy_dict: Mapping[str, Any],
    request_dict: Mapping[str, Any],
    candidates_list: Sequence[Mapping[str, Any]],
    result_dict: Mapping[str, Any],
) -> tuple[str, str, str]:
    input_payload = {
        "schema_version": schema_version,
        "scorer_version": scorer_version,
        "now_s": now_s,
        "policy": policy_dict,
        "request": request_dict,
        "candidates": list(candidates_list),
    }
    input_digest = _sha256_json(input_payload)
    output_digest = _sha256_json(result_dict)
    replay_digest = _sha256_json(
        {
            "input_digest_sha256": input_digest,
            "output_digest_sha256": output_digest,
        }
    )
    return input_digest, output_digest, replay_digest


def build_replay_record(
    request: WorkloadRequest,
    candidates: Sequence[CandidateNode],
    *,
    policy: ScoringPolicy | None = None,
    now_s: float,
) -> ReplayRecord:
    """Score placement and emit a deterministic, SHA-256-sealed ``ReplayRecord``."""
    active_policy = _validate_policy(policy if policy is not None else ScoringPolicy())
    active_request = _validate_request(request)
    _validate_min_required_mem_gb(active_request, active_policy)
    active_now_s = _validate_now_s(now_s)
    _check_unique_candidates(candidates)

    result = score_placement(
        active_request,
        candidates,
        policy=active_policy,
        now_s=active_now_s,
    )
    policy_dict = _serialize_policy(active_policy)
    request_dict = _serialize_request(active_request)
    sorted_candidates = tuple(
        _serialize_candidate(cand) for cand in sorted(candidates, key=lambda c: c.node_id)
    )
    result_dict = result.to_dict()
    input_digest, output_digest, replay_digest = _compute_digests(
        schema_version=REPLAY_SCHEMA_VERSION,
        scorer_version=SCORER_VERSION,
        now_s=active_now_s,
        policy_dict=policy_dict,
        request_dict=request_dict,
        candidates_list=sorted_candidates,
        result_dict=result_dict,
    )
    return ReplayRecord(
        schema_version=REPLAY_SCHEMA_VERSION,
        scorer_version=SCORER_VERSION,
        now_s=active_now_s,
        policy=policy_dict,
        request=request_dict,
        candidates=sorted_candidates,
        result=result_dict,
        input_digest_sha256=input_digest,
        output_digest_sha256=output_digest,
        replay_digest_sha256=replay_digest,
    )


def _check_exact_keys(
    mapping: Mapping[str, Any],
    expected: frozenset[str],
    *,
    label: str,
) -> None:
    keys = frozenset(mapping.keys())
    missing = sorted(expected - keys)
    extra = sorted(keys - expected)
    if missing:
        raise ValueError(f"MISSING_FIELDS: {label} missing keys {missing}")
    if extra:
        raise ValueError(f"UNKNOWN_FIELDS: {label} has unexpected keys {extra}")


def _parse_meter_source_str(value: Any, *, field_name: str) -> MeterSource:
    if not isinstance(value, str):
        raise ValueError(f"INVALID_TYPE: {field_name} must be str")
    try:
        return MeterSource(value)
    except ValueError as exc:
        raise ValueError(f"INVALID_METER_SOURCE: {field_name}={value!r}") from exc


def _parse_tier_str(value: Any, *, field_name: str) -> ComputeTier:
    if not isinstance(value, str):
        raise ValueError(f"INVALID_TYPE: {field_name} must be str")
    try:
        return ComputeTier(value)
    except ValueError as exc:
        raise ValueError(f"INVALID_TIER: {field_name}={value!r}") from exc


def _parse_policy_dict(data: Any) -> ScoringPolicy:
    if not isinstance(data, Mapping):
        raise ValueError("INVALID_TYPE: policy must be an object")
    _check_exact_keys(data, _POLICY_KEYS, label="policy")
    require_zero_speculative_credit(
        data["speculative_credit_w"], field_name="policy.speculative_credit_w"
    )
    expected_meter = (
        _parse_meter_source_str(
            data["expected_meter_source"], field_name="policy.expected_meter_source"
        )
        if data["expected_meter_source"] is not None
        else None
    )
    tier_priority_raw = data["tier_priority"]
    if not isinstance(tier_priority_raw, list):
        raise ValueError("INVALID_TYPE: policy.tier_priority must be a list")
    tier_priority = tuple(
        _parse_tier_str(item, field_name="policy.tier_priority") for item in tier_priority_raw
    )
    return _validate_policy(
        ScoringPolicy(
            max_staleness_s=data["max_staleness_s"],
            max_future_skew_s=data["max_future_skew_s"],
            max_thermal_c=data["max_thermal_c"],
            min_reserve_mem_gb=data["min_reserve_mem_gb"],
            speculative_credit_w=data["speculative_credit_w"],
            expected_meter_source=expected_meter,
            expected_includes_wall_overhead=data["expected_includes_wall_overhead"],
            require_homogeneous_meter_scope=data["require_homogeneous_meter_scope"],
            tier_priority=tier_priority,
        )
    )


def _parse_request_dict(data: Any) -> WorkloadRequest:
    if not isinstance(data, Mapping):
        raise ValueError("INVALID_TYPE: request must be an object")
    _check_exact_keys(data, _REQUEST_KEYS, label="request")
    objective_raw = data["objective"]
    if not isinstance(objective_raw, str):
        raise ValueError("INVALID_TYPE: request.objective must be str")
    try:
        objective = ScoringObjective(objective_raw)
    except ValueError as exc:
        raise ValueError(f"INVALID_OBJECTIVE: {objective_raw!r}") from exc
    tiers_raw = data["allowed_tiers"]
    if not isinstance(tiers_raw, list):
        raise ValueError("INVALID_TYPE: request.allowed_tiers must be a list")
    allowed_tiers = tuple(
        _parse_tier_str(item, field_name="request.allowed_tiers") for item in tiers_raw
    )
    return _validate_request(
        WorkloadRequest(
            request_id=data["request_id"],
            objective=objective,
            allowed_tiers=allowed_tiers,
            required_mem_gb=data["required_mem_gb"],
            min_jobs_per_s=data["min_jobs_per_s"],
            min_tokens_per_s=data["min_tokens_per_s"],
            max_power_w=data["max_power_w"],
        )
    )


def _parse_candidate_dict(data: Any) -> CandidateNode:
    if not isinstance(data, Mapping):
        raise ValueError("INVALID_TYPE: candidate must be an object")
    _check_exact_keys(data, _CANDIDATE_KEYS, label="candidate")
    node_id = data["node_id"]
    if not isinstance(node_id, str):
        raise ValueError("INVALID_TYPE: candidate.node_id must be str")
    raw_tier = _decode_telemetry_field(data["tier"])
    tier_val: Any = raw_tier
    if isinstance(raw_tier, str):
        try:
            tier_val = ComputeTier(raw_tier)
        except ValueError:
            tier_val = raw_tier
    raw_tel = data["telemetry"]
    if raw_tel is None:
        return CandidateNode(node_id=node_id, tier=tier_val, telemetry=None)
    if not isinstance(raw_tel, Mapping):
        decoded_tel = _decode_telemetry_field(raw_tel)
        return CandidateNode(node_id=node_id, tier=tier_val, telemetry=decoded_tel)
    if len(raw_tel) == 1 and (_INVALID_TYPE_TAG in raw_tel or _NONFINITE_TAG in raw_tel):
        return CandidateNode(
            node_id=node_id,
            tier=tier_val,
            telemetry=_decode_telemetry_field(dict(raw_tel)),
        )
    _check_exact_keys(raw_tel, _TELEMETRY_KEYS, label=f"candidate[{node_id}].telemetry")
    raw_meter = _decode_telemetry_field(raw_tel["meter_source"])
    meter_val: Any = raw_meter
    if isinstance(raw_meter, str):
        try:
            meter_val = MeterSource(raw_meter)
        except ValueError:
            meter_val = raw_meter
    tel = NodeTelemetry(
        measured_power_w=_decode_telemetry_field(raw_tel["measured_power_w"]),
        jobs_per_s=_decode_telemetry_field(raw_tel["jobs_per_s"]),
        tokens_per_s=_decode_telemetry_field(raw_tel["tokens_per_s"]),
        sample_timestamp_s=_decode_telemetry_field(raw_tel["sample_timestamp_s"]),
        meter_source=meter_val,
        includes_wall_overhead=_decode_telemetry_field(raw_tel["includes_wall_overhead"]),
        thermal_c=_decode_telemetry_field(raw_tel["thermal_c"]),
        available_mem_gb=_decode_telemetry_field(raw_tel["available_mem_gb"]),
        healthy=_decode_telemetry_field(raw_tel["healthy"]),
        speculative_credit_w=_decode_telemetry_field(raw_tel["speculative_credit_w"]),
    )
    return CandidateNode(node_id=node_id, tier=tier_val, telemetry=tel)


def _validate_recorded_result_invariants(result: Any) -> list[str]:
    reasons: list[str] = []
    if not isinstance(result, Mapping):
        return ["INVALID_TYPE: result must be an object"]
    try:
        _check_exact_keys(result, _RESULT_KEYS, label="result")
    except ValueError as exc:
        return [str(exc)]
    try:
        require_zero_speculative_credit(
            result["speculative_credit_w_enforced"],
            field_name="result.speculative_credit_w_enforced",
        )
    except ValueError as exc:
        reasons.append(f"SPECULATIVE_CREDIT_VIOLATION: {exc}")
    ranked = result["ranked"]
    if not isinstance(ranked, list):
        reasons.append("INVALID_TYPE: result.ranked must be a list")
    else:
        for idx, entry in enumerate(ranked):
            if not isinstance(entry, Mapping):
                reasons.append(f"INVALID_TYPE: result.ranked[{idx}] must be an object")
                continue
            try:
                _check_exact_keys(entry, _RANKED_ENTRY_KEYS, label=f"result.ranked[{idx}]")
            except ValueError as exc:
                reasons.append(str(exc))
                continue
            try:
                require_zero_speculative_credit(
                    entry["speculative_credit_w"],
                    field_name=f"result.ranked[{idx}].speculative_credit_w",
                )
            except ValueError as exc:
                reasons.append(f"SPECULATIVE_CREDIT_VIOLATION: {exc}")
    rejected = result["rejected"]
    if not isinstance(rejected, list):
        reasons.append("INVALID_TYPE: result.rejected must be a list")
    else:
        for idx, entry in enumerate(rejected):
            if not isinstance(entry, Mapping):
                reasons.append(f"INVALID_TYPE: result.rejected[{idx}] must be an object")
                continue
            try:
                _check_exact_keys(entry, _REJECTED_ENTRY_KEYS, label=f"result.rejected[{idx}]")
            except ValueError as exc:
                reasons.append(str(exc))
    return reasons


def verify_replay_record(record: ReplayRecord | Mapping[str, Any]) -> ReplayVerification:
    """Deterministically replay and verify a ``ReplayRecord`` or mapping."""
    payload: Any = record.to_dict() if isinstance(record, ReplayRecord) else record
    if not isinstance(payload, Mapping):
        return ReplayVerification(
            verified=False,
            reasons=("INVALID_TYPE: replay record must be a mapping",),
            input_digest_sha256=None,
            output_digest_sha256=None,
            replay_digest_sha256=None,
            expected_replay_digest_sha256=None,
        )

    reasons: list[str] = []
    # Convert recursively via plain dict/list checks while catching non-finite floats.
    try:
        _check_json_tree_clean(dict(payload), path="record")
    except ValueError as exc:
        return ReplayVerification(
            verified=False,
            reasons=(str(exc),),
            input_digest_sha256=None,
            output_digest_sha256=None,
            replay_digest_sha256=None,
            expected_replay_digest_sha256=None,
        )

    try:
        _check_exact_keys(payload, _TOP_LEVEL_REPLAY_KEYS, label="record")
    except ValueError as exc:
        return ReplayVerification(
            verified=False,
            reasons=(str(exc),),
            input_digest_sha256=None,
            output_digest_sha256=None,
            replay_digest_sha256=None,
            expected_replay_digest_sha256=None,
        )

    rec_input = payload["input_digest_sha256"]
    rec_output = payload["output_digest_sha256"]
    rec_replay = payload["replay_digest_sha256"]
    if not _is_valid_sha256_hex(rec_input):
        reasons.append("INVALID_INPUT_DIGEST_FORMAT")
    if not _is_valid_sha256_hex(rec_output):
        reasons.append("INVALID_OUTPUT_DIGEST_FORMAT")
    if not _is_valid_sha256_hex(rec_replay):
        reasons.append("INVALID_REPLAY_DIGEST_FORMAT")

    if payload["schema_version"] != REPLAY_SCHEMA_VERSION:
        reasons.append(f"SCHEMA_VERSION_MISMATCH: {payload['schema_version']!r}")
    if payload["scorer_version"] != SCORER_VERSION:
        reasons.append(f"SCORER_VERSION_MISMATCH: {payload['scorer_version']!r}")

    reasons.extend(_validate_recorded_result_invariants(payload["result"]))

    try:
        now_s = _validate_now_s(payload["now_s"])
        policy = _parse_policy_dict(payload["policy"])
        request = _parse_request_dict(payload["request"])
        _validate_min_required_mem_gb(request, policy)
        raw_candidates = payload["candidates"]
        if not isinstance(raw_candidates, list):
            raise ValueError("INVALID_TYPE: candidates must be a list")
        candidates = [_parse_candidate_dict(item) for item in raw_candidates]
        _check_unique_candidates(candidates)
    except ValueError as exc:
        reasons.append(str(exc))
        return ReplayVerification(
            verified=False,
            reasons=tuple(reasons),
            input_digest_sha256=rec_input if isinstance(rec_input, str) else None,
            output_digest_sha256=rec_output if isinstance(rec_output, str) else None,
            replay_digest_sha256=rec_replay if isinstance(rec_replay, str) else None,
            expected_replay_digest_sha256=None,
        )

    node_ids = [cand.node_id for cand in candidates]
    if node_ids != sorted(node_ids):
        reasons.append("UNSORTED_CANDIDATES: candidates must be sorted canonically by node_id")

    recomputed = score_placement(request, candidates, policy=policy, now_s=now_s)
    recomputed_result = recomputed.to_dict()
    recomputed_input_digest, recomputed_output_digest, recomputed_replay_digest = _compute_digests(
        schema_version=REPLAY_SCHEMA_VERSION,
        scorer_version=SCORER_VERSION,
        now_s=now_s,
        policy_dict=payload["policy"],
        request_dict=payload["request"],
        candidates_list=payload["candidates"],
        result_dict=recomputed_result,
    )

    recorded_output_digest = _sha256_json(payload["result"])
    if rec_output != recorded_output_digest:
        reasons.append("RECORDED_OUTPUT_DIGEST_MISMATCH")
    if rec_input != recomputed_input_digest:
        reasons.append("INPUT_DIGEST_MISMATCH")
    if rec_output != recomputed_output_digest:
        reasons.append("OUTPUT_DIGEST_MISMATCH")
    if rec_replay != recomputed_replay_digest:
        reasons.append("REPLAY_DIGEST_MISMATCH")
    if _canonical_json(payload["result"]) != _canonical_json(recomputed_result):
        reasons.append("RESULT_MISMATCH")

    return ReplayVerification(
        verified=not reasons,
        reasons=tuple(reasons),
        input_digest_sha256=rec_input if isinstance(rec_input, str) else None,
        output_digest_sha256=rec_output if isinstance(rec_output, str) else None,
        replay_digest_sha256=rec_replay if isinstance(rec_replay, str) else None,
        expected_replay_digest_sha256=recomputed_replay_digest,
    )


def verify_replay_json(raw_json: str) -> ReplayVerification:
    """Parse strict RFC 8259 JSON (no duplicates, no NaN/Inf) and verify replay."""
    if not isinstance(raw_json, str):
        return ReplayVerification(
            verified=False,
            reasons=("INVALID_TYPE: raw_json must be str",),
            input_digest_sha256=None,
            output_digest_sha256=None,
            replay_digest_sha256=None,
            expected_replay_digest_sha256=None,
        )
    try:
        parsed = json.loads(
            raw_json,
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_json_constant,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        return ReplayVerification(
            verified=False,
            reasons=(f"INVALID_JSON: {exc}",),
            input_digest_sha256=None,
            output_digest_sha256=None,
            replay_digest_sha256=None,
            expected_replay_digest_sha256=None,
        )
    return verify_replay_record(parsed)


def build_synthetic_fleet(
    *,
    now_s: float = 1_000.0,
    meter_source: MeterSource = MeterSource.EXTERNAL_WALL_METER,
) -> tuple[CandidateNode, ...]:
    """Return a generic synthetic CPU/GPU/iGPU fleet (``node-01..08``, ``gpu-01..04``).

    All labels, power figures, and throughput numbers are synthetic fixtures
    intended for deterministic unit tests and offline replay verification.
    """
    active_now = _validate_now_s(now_s)
    active_meter = _validate_meter_enum(meter_source, field_name="meter_source")
    includes_wall = active_meter in WALL_METER_SOURCES

    cpu_specs: tuple[tuple[str, float, float, float, float, float], ...] = (
        ("node-01", 62.0, 2.4, 18.0, 48.0, 32.0),
        ("node-02", 68.0, 2.2, 16.5, 51.0, 32.0),
        ("node-03", 55.0, 2.6, 20.0, 46.0, 24.0),
        ("node-04", 71.0, 2.1, 15.0, 54.0, 24.0),
        ("node-05", 64.0, 2.3, 17.2, 49.0, 16.0),
        ("node-06", 74.0, 2.0, 14.5, 57.0, 16.0),
        ("node-07", 59.0, 2.5, 19.0, 47.0, 32.0),
        ("node-08", 66.0, 2.25, 16.8, 50.0, 32.0),
    )
    gpu_specs: tuple[tuple[str, float, float, float, float, float], ...] = (
        ("gpu-01", 210.0, 18.0, 420.0, 62.0, 24.0),
        ("gpu-02", 195.0, 16.5, 390.0, 60.0, 24.0),
        ("gpu-03", 230.0, 17.5, 410.0, 67.0, 16.0),
        ("gpu-04", 180.0, 15.8, 375.0, 58.0, 16.0),
    )
    igpu_specs: tuple[tuple[str, float, float, float, float, float], ...] = (
        ("igpu-01", 34.0, 3.6, 48.0, 44.0, 16.0),
        ("igpu-02", 38.0, 3.4, 44.0, 46.0, 16.0),
    )

    nodes: list[CandidateNode] = []
    for tier, specs in (
        (ComputeTier.CPU, cpu_specs),
        (ComputeTier.GPU, gpu_specs),
        (ComputeTier.IGPU, igpu_specs),
    ):
        for offset, (node_id, power_w, jobs_s, toks_s, thermal_c, mem_gb) in enumerate(specs):
            nodes.append(
                CandidateNode(
                    node_id=node_id,
                    tier=tier,
                    telemetry=NodeTelemetry(
                        measured_power_w=power_w,
                        jobs_per_s=jobs_s,
                        tokens_per_s=toks_s,
                        sample_timestamp_s=max(0.0, active_now - float(offset + 1)),
                        meter_source=active_meter,
                        includes_wall_overhead=includes_wall,
                        thermal_c=thermal_c,
                        available_mem_gb=mem_gb,
                        healthy=True,
                        speculative_credit_w=0.0,
                    ),
                )
            )
    return tuple(nodes)


__all__ = [
    "ComputeTier",
    "JOULES_PER_KWH",
    "MILLIJOULES_PER_JOULE",
    "MeterSource",
    "NodeTelemetry",
    "PlacementScoreResult",
    "REPLAY_SCHEMA_VERSION",
    "RejectionCode",
    "RejectionRecord",
    "ReplayRecord",
    "ReplayVerification",
    "SCORER_VERSION",
    "SILICON_METER_SOURCES",
    "ScoredCandidate",
    "ScoringObjective",
    "ScoringPolicy",
    "WALL_METER_SOURCES",
    "WorkloadRequest",
    "build_replay_record",
    "build_synthetic_fleet",
    "compute_jobs_per_kwh",
    "compute_mJ_per_tok",
    "require_zero_speculative_credit",
    "score_placement",
    "verify_replay_json",
    "verify_replay_record",
]
