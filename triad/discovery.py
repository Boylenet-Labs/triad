"""Hardware discovery for CPU topology, Vulkan/DRM iGPUs, OpenVINO NPUs, and Intel RAPL."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from triad.rapl import DEFAULT_POWERCAP_ROOT, RaplSampler

CommandRunner = Callable[[list[str]], str | None]


@dataclass(frozen=True)
class CpuTopology:
    model_name: str
    logical_cpus: int
    physical_cores: int | None
    sockets: int | None
    max_mhz: float | None = None


@dataclass(frozen=True)
class GpuDevice:
    render_node: str | None
    card_node: str | None
    pci_slot: str | None
    vendor_id: str | None
    device_id: str | None
    driver: str | None
    vulkan_name: str | None = None
    vulkan_api_version: str | None = None
    is_integrated: bool = True


@dataclass(frozen=True)
class NpuDevice:
    accel_node: str | None
    pci_slot: str | None
    vendor_id: str | None
    device_id: str | None
    driver: str | None
    max_frequency_mhz: int | None = None
    openvino_name: str | None = None
    openvino_arch: str | None = None
    openvino_compiler_version: str | None = None
    openvino_available: bool = False


@dataclass(frozen=True)
class RaplZoneInfo:
    domain_id: str
    zone_name: str
    raw_name: str
    readable: bool
    max_energy_range_uj: int | None = None


@dataclass(frozen=True)
class HardwareInventory:
    cpu: CpuTopology
    igpus: list[GpuDevice] = field(default_factory=list)
    npus: list[NpuDevice] = field(default_factory=list)
    rapl_zones: list[RaplZoneInfo] = field(default_factory=list)
    openvino_devices: list[str] = field(default_factory=list)
    openvino_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    @property
    def triad_capable(self) -> bool:
        """True when CPU, at least one iGPU, and at least one NPU are present."""
        return self.cpu.logical_cpus > 0 and bool(self.igpus) and bool(self.npus)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def _default_run_cmd(cmd: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.stdout if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def discover_cpu(cpuinfo_path: Path = Path("/proc/cpuinfo")) -> CpuTopology:
    """Parse CPU model, core count, and socket count from ``/proc/cpuinfo``."""
    raw = _read_text(cpuinfo_path)
    if not raw:
        return CpuTopology(
            model_name="unknown",
            logical_cpus=os.cpu_count() or 0,
            physical_cores=None,
            sockets=None,
        )
    model_name = "unknown"
    logical = 0
    core_pairs: set[tuple[str, str]] = set()
    sockets: set[str] = set()
    mhz_values: list[float] = []

    phys_id = "0"
    core_id: str | None = None
    for line in raw.splitlines() + [""]:
        if not line.strip():
            if core_id is not None:
                core_pairs.add((phys_id, core_id))
            core_id = None
            continue
        if ":" not in line:
            continue
        key, val = (p.strip() for p in line.split(":", 1))
        if key == "processor":
            logical += 1
        elif key == "model name" and model_name == "unknown":
            model_name = val
        elif key == "physical id":
            phys_id = val
            sockets.add(val)
        elif key == "core id":
            core_id = val
        elif key == "cpu MHz":
            with contextlib.suppress(ValueError):
                mhz_values.append(float(val))

    return CpuTopology(
        model_name=model_name,
        logical_cpus=logical or (os.cpu_count() or 0),
        physical_cores=len(core_pairs) if core_pairs else None,
        sockets=len(sockets) if sockets else (1 if logical > 0 else None),
        max_mhz=round(max(mhz_values), 1) if mhz_values else None,
    )


def parse_vulkaninfo_summary(text: str | None) -> list[dict[str, str]]:
    """Extract GPU device name, type, API version, and PCI IDs from ``vulkaninfo --summary``."""
    if not text:
        return []
    devices: list[dict[str, str]] = []
    cur: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if re.match(r"^GPU\d+:$", s):
            if cur:
                devices.append(cur)
            cur = {}
            continue
        if "=" not in s:
            continue
        key, val = (p.strip() for p in s.split("=", 1))
        if key in ("apiVersion", "vendorID", "deviceID", "deviceType", "deviceName"):
            cur[key] = val
    if cur:
        devices.append(cur)
    return devices


def _resolve_driver(device_dir: Path) -> str | None:
    driver_link = device_dir / "driver"
    if driver_link.is_symlink():
        try:
            return driver_link.resolve().name
        except OSError:
            return None
    return None


def _resolve_pci_slot(device_dir: Path) -> str | None:
    try:
        name = device_dir.resolve().name
    except OSError:
        return None
    return (
        name
        if re.match(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$", name)
        else None
    )


def discover_igpus(
    drm_root: Path = Path("/sys/class/drm"),
    runner: CommandRunner = _default_run_cmd,
) -> list[GpuDevice]:
    """Discover DRM render nodes and enrich them with ``vulkaninfo --summary``."""
    vk_devs = parse_vulkaninfo_summary(runner(["vulkaninfo", "--summary"]))
    vk_by_pci_id: dict[tuple[str, str], dict[str, str]] = {}
    for d in vk_devs:
        v = d.get("vendorID", "").lower()
        dev = d.get("deviceID", "").lower()
        if v and dev:
            vk_by_pci_id[(v, dev)] = d

    if not drm_root.is_dir():
        return []

    card_by_slot: dict[str, str] = {}
    for entry in sorted(drm_root.iterdir()):
        if re.match(r"^card\d+$", entry.name):
            slot = _resolve_pci_slot(entry / "device")
            if slot:
                card_by_slot[slot] = f"/dev/dri/{entry.name}"

    gpus: list[GpuDevice] = []
    for entry in sorted(drm_root.iterdir()):
        if not re.match(r"^renderD\d+$", entry.name):
            continue
        dev_dir = entry / "device"
        slot = _resolve_pci_slot(dev_dir)
        vendor = (_read_text(dev_dir / "vendor") or "").lower() or None
        dev_id = (_read_text(dev_dir / "device") or "").lower() or None
        driver = _resolve_driver(dev_dir)
        vk = vk_by_pci_id.get((vendor or "", dev_id or ""))
        is_discrete_vk = bool(vk and "DISCRETE" in vk.get("deviceType", "").upper())
        is_discrete_pci = bool(
            slot and not slot.startswith("0000:00:") and driver in ("nvidia", "nouveau")
        )
        is_igpu = not (is_discrete_vk or is_discrete_pci)
        gpus.append(
            GpuDevice(
                render_node=f"/dev/dri/{entry.name}",
                card_node=card_by_slot.get(slot) if slot else None,
                pci_slot=slot,
                vendor_id=vendor,
                device_id=dev_id,
                driver=driver,
                vulkan_name=vk.get("deviceName") if vk else None,
                vulkan_api_version=vk.get("apiVersion") if vk else None,
                is_integrated=is_igpu,
            )
        )
    return gpus


def probe_openvino() -> tuple[str | None, list[str], dict[str, str]]:
    """Probe OpenVINO version, available devices, and NPU properties if installed."""
    try:
        import openvino as ov  # type: ignore[import-not-found]
    except ImportError:
        return None, [], {}
    try:
        core = ov.Core()
        devices = list(core.available_devices)
        npu_props: dict[str, str] = {}
        if "NPU" in devices:
            supported = set(core.get_property("NPU", "SUPPORTED_PROPERTIES"))
            for key in (
                "FULL_DEVICE_NAME",
                "DEVICE_ARCHITECTURE",
                "NPU_COMPILER_VERSION",
            ):
                if key in supported:
                    npu_props[key] = str(core.get_property("NPU", key))
        return str(ov.__version__), devices, npu_props
    except Exception:
        return str(getattr(ov, "__version__", "")), [], {}


def discover_npus(
    accel_root: Path = Path("/sys/class/accel"),
    ov_devices: list[str] | None = None,
    ov_npu_props: dict[str, str] | None = None,
) -> list[NpuDevice]:
    """Discover Linux ``/dev/accel/accel*`` NPU devices and OpenVINO metadata."""
    devices_list = ov_devices or []
    props = ov_npu_props or {}
    ov_has_npu = "NPU" in devices_list
    if not accel_root.is_dir():
        if ov_has_npu:
            return [
                NpuDevice(
                    accel_node=None,
                    pci_slot=None,
                    vendor_id=None,
                    device_id=None,
                    driver=None,
                    openvino_name=props.get("FULL_DEVICE_NAME"),
                    openvino_arch=props.get("DEVICE_ARCHITECTURE"),
                    openvino_compiler_version=props.get("NPU_COMPILER_VERSION"),
                    openvino_available=True,
                )
            ]
        return []

    npus: list[NpuDevice] = []
    for entry in sorted(accel_root.iterdir()):
        if not re.match(r"^accel\d+$", entry.name):
            continue
        dev_dir = entry / "device"
        npus.append(
            NpuDevice(
                accel_node=f"/dev/accel/{entry.name}",
                pci_slot=_resolve_pci_slot(dev_dir),
                vendor_id=(_read_text(dev_dir / "vendor") or "").lower() or None,
                device_id=(_read_text(dev_dir / "device") or "").lower() or None,
                driver=_resolve_driver(dev_dir),
                max_frequency_mhz=_read_int(dev_dir / "npu_max_frequency_mhz"),
                openvino_name=props.get("FULL_DEVICE_NAME"),
                openvino_arch=props.get("DEVICE_ARCHITECTURE"),
                openvino_compiler_version=props.get("NPU_COMPILER_VERSION"),
                openvino_available=ov_has_npu,
            )
        )
    return npus


def discover_rapl_zones(powercap_root: Path = DEFAULT_POWERCAP_ROOT) -> list[RaplZoneInfo]:
    """List Intel RAPL powercap domains and whether ``energy_uj`` is readable."""
    sampler = RaplSampler(powercap_root=powercap_root)
    zones: list[RaplZoneInfo] = []
    for domain_id, canon, raw_zone, path in sampler.discover_domains():
        val = _read_int(path / "energy_uj")
        max_range = _read_int(path / "max_energy_range_uj")
        zones.append(
            RaplZoneInfo(
                domain_id=domain_id,
                zone_name=canon,
                raw_name=raw_zone,
                readable=val is not None,
                max_energy_range_uj=max_range,
            )
        )
    return zones


def discover_hardware(
    cpuinfo_path: Path = Path("/proc/cpuinfo"),
    drm_root: Path = Path("/sys/class/drm"),
    accel_root: Path = Path("/sys/class/accel"),
    powercap_root: Path = DEFAULT_POWERCAP_ROOT,
    runner: CommandRunner = _default_run_cmd,
    enable_openvino_probe: bool = True,
) -> HardwareInventory:
    """Discover CPU, iGPU, NPU, RAPL, and OpenVINO capabilities on the current host."""
    ov_version: str | None = None
    ov_devices: list[str] = []
    ov_npu_props: dict[str, str] = {}
    if enable_openvino_probe:
        ov_version, ov_devices, ov_npu_props = probe_openvino()
    return HardwareInventory(
        cpu=discover_cpu(cpuinfo_path=cpuinfo_path),
        igpus=discover_igpus(drm_root=drm_root, runner=runner),
        npus=discover_npus(accel_root=accel_root, ov_devices=ov_devices, ov_npu_props=ov_npu_props),
        rapl_zones=discover_rapl_zones(powercap_root=powercap_root),
        openvino_devices=ov_devices,
        openvino_version=ov_version,
    )
