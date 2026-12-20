"""Heterogeneous CPU, iGPU, and NPU workload placement with correctness and thermal guards."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from triad.discovery import HardwareInventory


class Engine(str, Enum):
    CPU = "CPU"
    IGPU = "IGPU"
    NPU = "NPU"


@dataclass(frozen=True)
class WorkloadSpec:
    """Description of an inference workload for Triad placement."""

    name: str
    kind: str  # "embedding" | "llm" | "rerank" | "generic"
    batch_size: int = 1
    precision: str = "fp32"  # "fp32" | "fp16" | "int8_weights_only" | "int8_qdq"
    fake_quantize_ops: int = 0
    has_constants_over_fp16_max: bool = False
    estimated_mem_gb: float = 0.5
    preferred_engine: Engine | None = None
    require_static_batch1_npu: bool = True


@dataclass(frozen=True)
class ThermalMemoryGuard:
    """Runtime guard thresholds preventing thermal runaway or OOM."""

    max_pkg_temp_c: float = 85.0
    warn_pkg_temp_c: float = 72.0
    min_available_mem_gb: float = 4.0
    enforce_npu_40411_guard: bool = True
    enforce_f16_overflow_guard: bool = True


@dataclass(frozen=True)
class PlacementDecision:
    """Selected device, OpenVINO/Vulkan hints, and safety notes for one workload."""

    workload: str
    engine: Engine
    batch_size: int
    async_jobs: int
    openvino_config: dict[str, str] = field(default_factory=dict)
    fallback_applied: bool = False
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PlacementPlan:
    """Complete placement plan across CPU, iGPU, and NPU."""

    admitted: bool
    decisions: list[PlacementDecision]
    reserved_mem_gb: float
    total_estimated_mem_gb: float
    guard_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _check_thermal_memory(
    guard: ThermalMemoryGuard,
    pkg_temp_c: float | None,
    available_mem_gb: float | None,
    total_mem_gb: float,
) -> tuple[bool, list[str]]:
    notes: list[str] = []
    if pkg_temp_c is not None:
        if pkg_temp_c >= guard.max_pkg_temp_c:
            notes.append(
                f"BLOCKED: package temperature {pkg_temp_c:.1f}C >= hard limit "
                f"{guard.max_pkg_temp_c:.1f}C"
            )
            return False, notes
        if pkg_temp_c >= guard.warn_pkg_temp_c:
            notes.append(
                f"WARN: package temperature {pkg_temp_c:.1f}C >= soft limit "
                f"{guard.warn_pkg_temp_c:.1f}C; expect PL/thermal throttling"
            )
    if available_mem_gb is not None:
        remaining = available_mem_gb - total_mem_gb
        if remaining < guard.min_available_mem_gb:
            notes.append(
                f"BLOCKED: projected free memory {remaining:.2f} GiB < reserve "
                f"{guard.min_available_mem_gb:.2f} GiB "
                f"(available={available_mem_gb:.2f}, required={total_mem_gb:.2f})"
            )
            return False, notes
    return True, notes


def _has_qdq(spec: WorkloadSpec) -> bool:
    return spec.precision == "int8_qdq" or spec.fake_quantize_ops > 0


def build_triad_plan(
    inventory: HardwareInventory,
    workloads: list[WorkloadSpec],
    guard: ThermalMemoryGuard | None = None,
    pkg_temp_c: float | None = None,
    available_mem_gb: float | None = None,
) -> PlacementPlan:
    """Place workloads across NPU, iGPU, and CPU with correctness and resource guards.

    Default preference order for Arrow Lake-class Triad hosts:
    - Embeddings / rerankers: NPU (static ``batch=1`` concurrency) -> iGPU -> CPU
    - Autoregressive LLMs: iGPU (Vulkan backend) -> CPU
    - Overflow-sensitive QDQ models: never placed on NPU when ``enforce_npu_40411_guard``
      is enabled; forced to ``INFERENCE_PRECISION_HINT=f32`` on GPU/CPU when
      ``enforce_f16_overflow_guard`` is enabled.
    """
    active_guard = guard or ThermalMemoryGuard()
    total_mem = round(sum(w.estimated_mem_gb for w in workloads), 3)
    admitted, guard_notes = _check_thermal_memory(
        active_guard, pkg_temp_c, available_mem_gb, total_mem
    )
    if not admitted:
        return PlacementPlan(
            admitted=False,
            decisions=[],
            reserved_mem_gb=active_guard.min_available_mem_gb,
            total_estimated_mem_gb=total_mem,
            guard_notes=guard_notes,
        )

    has_npu = bool(inventory.npus) and (
        not inventory.openvino_devices or "NPU" in inventory.openvino_devices
    )
    has_igpu = bool(inventory.igpus)

    engine_load: dict[Engine, int] = {Engine.CPU: 0, Engine.IGPU: 0, Engine.NPU: 0}
    decisions: list[PlacementDecision] = []

    for w in workloads:
        reasons: list[str] = []
        warnings: list[str] = []
        ov_cfg: dict[str, str] = {}
        fallback = False
        chosen: Engine
        effective_batch = w.batch_size
        async_jobs = 1

        qdq = _has_qdq(w)

        def _can_use_npu(spec: WorkloadSpec = w, is_qdq: bool = qdq) -> tuple[bool, str]:
            if not has_npu:
                return False, "no NPU available"
            if spec.kind == "llm":
                return False, "LLM decode is routed to iGPU/CPU"
            if active_guard.enforce_npu_40411_guard and is_qdq:
                return (
                    False,
                    "QDQ/FakeQuantize model excluded from NPU (openvino#40411 Regime 2)",
                )
            return True, "eligible for NPU"

        if w.preferred_engine is not None:
            if w.preferred_engine == Engine.NPU:
                ok, why = _can_use_npu()
                if ok:
                    chosen = Engine.NPU
                    reasons.append(f"honored preferred engine NPU ({why})")
                else:
                    chosen = Engine.IGPU if has_igpu else Engine.CPU
                    fallback = True
                    reasons.append(f"NPU rejected: {why}; fell back to {chosen.value}")
            elif w.preferred_engine == Engine.IGPU:
                if has_igpu:
                    chosen = Engine.IGPU
                    reasons.append("honored preferred engine IGPU")
                else:
                    chosen = Engine.CPU
                    fallback = True
                    reasons.append("no iGPU available; fell back to CPU")
            else:
                chosen = Engine.CPU
                reasons.append("honored preferred engine CPU")
        elif w.kind in ("embedding", "rerank"):
            ok, why = _can_use_npu()
            if ok and engine_load[Engine.NPU] == 0:
                chosen = Engine.NPU
                reasons.append("embeddings/rerank prioritized on NPU for low incremental pkg power")
            elif engine_load[Engine.CPU] == 0:
                chosen = Engine.CPU
                reasons.append(
                    "second embedding stream placed on CPU" if ok else f"NPU skipped ({why})"
                )
            elif has_igpu:
                chosen = Engine.IGPU
                reasons.append("overflow embedding stream placed on iGPU")
            else:
                chosen = Engine.CPU
                reasons.append("placed on CPU")
        elif w.kind == "llm":
            if has_igpu:
                chosen = Engine.IGPU
                reasons.append("LLM decode placed on iGPU (Vulkan backend)")
            else:
                chosen = Engine.CPU
                fallback = True
                reasons.append("no iGPU available; LLM placed on CPU")
        else:
            chosen = Engine.CPU
            reasons.append("generic workload defaulted to CPU")

        if chosen == Engine.NPU:
            ov_cfg["PERFORMANCE_HINT"] = "THROUGHPUT"
            if (
                active_guard.enforce_npu_40411_guard
                and w.require_static_batch1_npu
                and effective_batch != 1
            ):
                async_jobs = min(max(effective_batch, 1), 4)
                warnings.append(
                    f"rewrote NPU batch_size={effective_batch} -> static batch=1 with "
                    f"AsyncInferQueue(jobs={async_jobs}) (openvino#40411 Regime 1 workaround)"
                )
                effective_batch = 1
            else:
                async_jobs = 4
            if w.precision == "int8_weights_only" and w.fake_quantize_ops == 0:
                warnings.append(
                    "weights-only INT8 (0 FakeQuantize) with static batch=1 avoided observed "
                    "#40411 failure modes in evaluated inputs; validate cosine similarity on "
                    "target model and inputs before deployment"
                )
        elif chosen == Engine.IGPU:
            if active_guard.enforce_f16_overflow_guard and (qdq or w.has_constants_over_fp16_max):
                ov_cfg["INFERENCE_PRECISION_HINT"] = "f32"
                warnings.append(
                    "forced INFERENCE_PRECISION_HINT=f32 on GPU to prevent FP16 "
                    "compression NaN/Inf overflow"
                )
        elif chosen == Engine.CPU:
            if active_guard.enforce_f16_overflow_guard and (qdq or w.has_constants_over_fp16_max):
                ov_cfg["INFERENCE_PRECISION_HINT"] = "f32"
                warnings.append(
                    "forced INFERENCE_PRECISION_HINT=f32 on CPU to prevent FP16 "
                    "compression NaN/Inf overflow"
                )
            if w.kind in ("embedding", "rerank"):
                ov_cfg["PERFORMANCE_HINT"] = "THROUGHPUT"
                async_jobs = 4

        engine_load[chosen] += 1
        decisions.append(
            PlacementDecision(
                workload=w.name,
                engine=chosen,
                batch_size=effective_batch,
                async_jobs=async_jobs,
                openvino_config=ov_cfg,
                fallback_applied=fallback,
                reasons=reasons,
                warnings=warnings,
            )
        )

    if len([e for e, c in engine_load.items() if c > 0]) == 3:
        guard_notes.append(
            "All three engines active (CPU+iGPU+NPU): monitor Intel RAPL pkg PL1/PL2 "
            "throttling flags and shared DDR5 contention"
        )
    return PlacementPlan(
        admitted=True,
        decisions=decisions,
        reserved_mem_gb=active_guard.min_available_mem_gb,
        total_estimated_mem_gb=total_mem,
        guard_notes=guard_notes,
    )
