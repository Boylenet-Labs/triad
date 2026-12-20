"""Boylenet Triad: heterogeneous CPU, iGPU, and NPU orchestration and RAPL benchmarking."""

from triad.discovery import (
    CpuTopology,
    GpuDevice,
    HardwareInventory,
    NpuDevice,
    RaplZoneInfo,
    discover_hardware,
)
from triad.rapl import RaplDelta, RaplDomainReading, RaplSampler, compute_rapl_delta
from triad.scheduler import (
    Engine,
    PlacementDecision,
    PlacementPlan,
    ThermalMemoryGuard,
    WorkloadSpec,
    build_triad_plan,
)

__version__ = "0.1.0"

__all__ = [
    "CpuTopology",
    "Engine",
    "GpuDevice",
    "HardwareInventory",
    "NpuDevice",
    "PlacementDecision",
    "PlacementPlan",
    "RaplDelta",
    "RaplDomainReading",
    "RaplSampler",
    "RaplZoneInfo",
    "ThermalMemoryGuard",
    "WorkloadSpec",
    "__version__",
    "build_triad_plan",
    "compute_rapl_delta",
    "discover_hardware",
]
