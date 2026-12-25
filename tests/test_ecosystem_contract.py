"""Contract tests for optional ``boylenet.ecosystem.v1`` capability discovery."""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from triad import __version__
from triad.ecosystem import get_capability

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import opsec_hygiene_check  # noqa: E402

CAPABILITY_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "project_id",
        "version",
        "role",
        "execution_mode",
        "side_effects",
        "consumes_schemas",
        "produces_schemas",
        "power_meter_sources",
        "legacy_adapted",
        "source_schema",
        "notes",
    }
)
SIDE_EFFECT_KEYS = frozenset(
    {"network_egress", "live_hardware_mutation", "subprocess_execution"}
)
ALLOWED_ROLES = frozenset(
    {
        "topology",
        "power_admission",
        "workload_runtime",
        "benchmark_verifier",
        "public_observatory",
        "adapter",
    }
)
ALLOWED_EXECUTION_MODES = frozenset({"simulation_only", "offline_analysis", "live_optional"})
SILICON_POWER_SOURCES = frozenset({"rapl_pkg", "rapl_psys", "nvml_board"})
WALL_POWER_SOURCES = frozenset(
    {"wall_ups", "pdu_outlet", "redfish_psu", "external_wall_meter"}
)
ALLOWED_POWER_SOURCES = SILICON_POWER_SOURCES | WALL_POWER_SOURCES

PROJECT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")
IPV4_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IPV4_RE = re.compile(
    rf"(?<![\d.]){IPV4_OCTET}\.{IPV4_OCTET}\.{IPV4_OCTET}\.{IPV4_OCTET}(?!\d|\.\d)"
)
PRIVATE_IPV4_RANGES = (
    (0x0A000000, 0x0AFFFFFF),
    (0x64400000, 0x647FFFFF),
    (0x7F000000, 0x7FFFFFFF),
    (0xA9FE0000, 0xA9FEFFFF),
    (0xAC100000, 0xAC1FFFFF),
    (0xC0A80000, 0xC0A8FFFF),
)
MAC_RE = re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])")
INTERNAL_DNS_RE = re.compile(r"(?i)\b[a-z0-9-]+\.(?:local|lan|home\.arpa|internal|corp)\b")
FORBIDDEN_KEY_NAMES = frozenset(
    {
        "api_key",
        "access_token",
        "private_key",
        "password",
        "secret",
        "ssh_key",
        "mac_address",
        "bmc_ip",
        "mgmt_ip",
        "host_ip",
        "internal_ip",
    }
)


def _load_pyproject(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(raw)

    # Minimal Python 3.10 fallback for the fields checked by this contract test.
    version_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', raw)
    deps_match = re.search(r"(?m)^dependencies\s*=\s*\[(.*?)\]", raw, re.DOTALL)
    ep_match = re.search(
        r'\[project\.entry-points\."boylenet\.ecosystem\.v1"\][^\[]*?triad\s*=\s*"([^"]+)"',
        raw,
        re.DOTALL,
    )
    opt_section = re.search(r"\[project\.optional-dependencies\](.*?)(?:\n\[|\Z)", raw, re.DOTALL)
    return {
        "project": {
            "version": version_match.group(1) if version_match else "",
            "dependencies": re.findall(r'"([^"]+)"', deps_match.group(1)) if deps_match else [],
            "optional-dependencies": (
                {"_raw": re.findall(r'"([^"]+)"', opt_section.group(1))} if opt_section else {}
            ),
            "entry-points": (
                {"boylenet.ecosystem.v1": {"triad": ep_match.group(1)}} if ep_match else {}
            ),
        }
    }


def _check_string_array(value: Any, *, field: str) -> list[str]:
    assert isinstance(value, list), f"{field} must be a list"
    for item in value:
        assert isinstance(item, str) and 1 <= len(item) <= 128, f"invalid {field} item: {item!r}"
    assert len(set(value)) == len(value), f"{field} contains duplicate entries"
    return value


def _assert_no_private_or_internal_leaks(text: str) -> None:
    for rule_name, pattern in opsec_hygiene_check.RULES:
        match = pattern.search(text)
        assert match is None, f"OPSEC rule {rule_name} matched {match.group(0)!r}"
    for match in IPV4_RE.finditer(text):
        a, b, c, d = (int(part) for part in match.group(0).split("."))
        ip_int = (a << 24) | (b << 16) | (c << 8) | d
        assert not any(lo <= ip_int <= hi for lo, hi in PRIVATE_IPV4_RANGES), (
            f"private IPv4 leaked: {match.group(0)!r}"
        )
    assert MAC_RE.search(text) is None
    assert INTERNAL_DNS_RE.search(text) is None


def test_get_capability_schema_v1_conformance() -> None:
    cap = get_capability()
    assert isinstance(cap, dict)
    assert frozenset(cap.keys()) == CAPABILITY_REQUIRED_KEYS

    assert cap["schema_version"] == "boylenet.ecosystem.capability.v1"
    assert isinstance(cap["project_id"], str)
    assert PROJECT_ID_RE.fullmatch(cap["project_id"])
    assert cap["project_id"] == "triad"

    pyproject = _load_pyproject(REPO_ROOT / "pyproject.toml")
    assert cap["version"] == __version__ == pyproject["project"]["version"]
    assert SEMVER_RE.fullmatch(cap["version"])

    assert cap["role"] in ALLOWED_ROLES
    assert cap["role"] == "workload_runtime"

    assert cap["execution_mode"] in ALLOWED_EXECUTION_MODES
    assert cap["execution_mode"] == "live_optional"

    side_effects = cap["side_effects"]
    assert isinstance(side_effects, dict)
    assert frozenset(side_effects.keys()) == SIDE_EFFECT_KEYS
    for key, val in side_effects.items():
        assert type(val) is bool, f"side_effects.{key} must be a strict bool"
    assert side_effects == {
        "network_egress": True,
        "live_hardware_mutation": False,
        "subprocess_execution": True,
    }

    consumes = _check_string_array(cap["consumes_schemas"], field="consumes_schemas")
    produces = _check_string_array(cap["produces_schemas"], field="produces_schemas")
    meters = _check_string_array(cap["power_meter_sources"], field="power_meter_sources")
    assert consumes == []
    assert produces == ["triad.v1"]

    assert set(meters) <= ALLOWED_POWER_SOURCES
    assert set(meters) == {"rapl_pkg", "rapl_psys"}
    assert set(meters).isdisjoint(WALL_POWER_SOURCES)

    assert type(cap["legacy_adapted"]) is bool
    assert cap["legacy_adapted"] is False

    assert cap["source_schema"] == "triad.v1"
    assert isinstance(cap["source_schema"], str) and len(cap["source_schema"]) <= 128

    notes = cap["notes"]
    assert isinstance(notes, str) and 0 < len(notes) <= 512
    notes_lower = notes.lower()
    assert "rapl" in notes_lower
    assert "pkg" in notes_lower
    assert "psys" in notes_lower
    assert "silicon-only" in notes_lower
    assert "includes_wall_overhead=false" in notes_lower
    assert "not external wall-meter" in notes_lower

    # Strict RFC 8259 JSON round-trip.
    encoded = json.dumps(cap, allow_nan=False)
    assert json.loads(encoded) == cap

    # Returned containers must be freshly allocated per call.
    cap["side_effects"]["live_hardware_mutation"] = True
    cap["produces_schemas"].append("mutated.v0")
    cap["consumes_schemas"].append("mutated.v0")
    cap["power_meter_sources"].append("external_wall_meter")
    fresh = get_capability()
    assert fresh["side_effects"]["live_hardware_mutation"] is False
    assert fresh["produces_schemas"] == ["triad.v1"]
    assert fresh["consumes_schemas"] == []
    assert fresh["power_meter_sources"] == ["rapl_pkg", "rapl_psys"]


def test_pyproject_registers_entry_point_without_ecosystem_dep() -> None:
    pyproject = _load_pyproject(REPO_ROOT / "pyproject.toml")
    project = pyproject["project"]

    ep_spec = project["entry-points"]["boylenet.ecosystem.v1"]["triad"]
    assert ep_spec == "triad.ecosystem:get_capability"

    deps: list[str] = list(project.get("dependencies", []))
    for opt_deps in project.get("optional-dependencies", {}).values():
        deps.extend(opt_deps)
    assert all("boylenet-ecosystem" not in d.lower() for d in deps)
    assert all("boylenet_ecosystem" not in d.lower() for d in deps)

    module_name, attr_name = ep_spec.split(":", 1)
    mod = importlib.import_module(module_name)
    fn = getattr(mod, attr_name)
    assert callable(fn)
    assert fn() == get_capability()


def test_ecosystem_module_pure_stdlib_and_standalone(tmp_path: Path) -> None:
    eco_path = REPO_ROOT / "triad" / "ecosystem.py"
    tree = ast.parse(eco_path.read_text(encoding="utf-8"), filename=str(eco_path))
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert "boylenet_ecosystem" not in imported_roots
    assert imported_roots <= {"__future__", "typing", "triad"}

    script = (
        "import json, sys\n"
        "from importlib.abc import MetaPathFinder\n"
        "BLOCKED = {'boylenet_ecosystem', 'numpy', 'openvino', 'matplotlib', 'tokenizers'}\n"
        "class Blocker(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from triad.ecosystem import get_capability\n"
        "print(json.dumps(get_capability(), allow_nan=False))\n"
    )
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-I", "-c", script, str(REPO_ROOT)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    payload = json.loads(proc.stdout)
    assert payload == get_capability()


def test_capability_and_files_opsec_clean() -> None:
    cap = get_capability()
    keys_lower = {k.lower() for k in cap} | {k.lower() for k in cap["side_effects"]}
    assert keys_lower.isdisjoint(FORBIDDEN_KEY_NAMES)

    serialized = json.dumps(cap, allow_nan=False)
    _assert_no_private_or_internal_leaks(serialized)
    _assert_no_private_or_internal_leaks((REPO_ROOT / "triad" / "ecosystem.py").read_text("utf-8"))
    _assert_no_private_or_internal_leaks((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert "NaN" not in serialized and "Infinity" not in serialized
