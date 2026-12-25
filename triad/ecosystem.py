"""Optional ``boylenet.ecosystem.v1`` capability declaration (pure stdlib).

Exposes ``get_capability()`` for optional entry-point discovery without adding any
runtime dependency on sibling repositories or ``boylenet-ecosystem``.
"""

from __future__ import annotations

from typing import Any, Final

from triad import __version__

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
PROJECT_ID: Final[str] = "triad"
ROLE: Final[str] = "workload_runtime"
EXECUTION_MODE: Final[str] = "live_optional"
CONSUMES_SCHEMAS: Final[tuple[str, ...]] = ()
PRODUCES_SCHEMAS: Final[tuple[str, ...]] = ("triad.v1",)
POWER_METER_SOURCES: Final[tuple[str, ...]] = ("rapl_pkg", "rapl_psys")
LEGACY_ADAPTED: Final[bool] = False
SOURCE_SCHEMA: Final[str] = "triad.v1"
NOTES: Final[str] = (
    "Concurrent CPU, Vulkan iGPU, and NPU workload orchestration with on-package "
    "Intel RAPL pkg/psys silicon-only telemetry (includes_wall_overhead=false; "
    "not external wall-meter measurements). Receipts use integer schema_version: 1 "
    "(mapped to triad.v1). Live discovery runs vulkaninfo; optional bench calls a "
    "configured Ollama HTTP endpoint."
)


def get_capability() -> dict[str, Any]:
    """Return a fresh ``boylenet.ecosystem.capability.v1`` manifest dict.

    Returns newly allocated containers on every call so callers cannot mutate
    module-level constants. Power telemetry covers on-package Intel RAPL ``pkg``
    and ``psys`` silicon domains only, never external wall-meter measurements.
    """
    return {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "version": __version__,
        "role": ROLE,
        "execution_mode": EXECUTION_MODE,
        "side_effects": {
            "network_egress": True,
            "live_hardware_mutation": False,
            "subprocess_execution": True,
        },
        "consumes_schemas": list(CONSUMES_SCHEMAS),
        "produces_schemas": list(PRODUCES_SCHEMAS),
        "power_meter_sources": list(POWER_METER_SOURCES),
        "legacy_adapted": LEGACY_ADAPTED,
        "source_schema": SOURCE_SCHEMA,
        "notes": NOTES,
    }
