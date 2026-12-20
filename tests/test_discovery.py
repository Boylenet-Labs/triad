"""Unit tests for hardware discovery using synthetic sysfs and vulkaninfo fixtures."""

from __future__ import annotations

from pathlib import Path

from triad.discovery import (
    discover_cpu,
    discover_hardware,
    discover_igpus,
    discover_npus,
    parse_vulkaninfo_summary,
)

SAMPLE_CPUINFO = """\
processor\t: 0
model name\t: Intel(R) Core(TM) Ultra 5 235T
cpu MHz\t\t: 1105.000
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: Intel(R) Core(TM) Ultra 5 235T
cpu MHz\t\t: 4400.000
physical id\t: 0
core id\t\t: 1
"""

SAMPLE_VULKANINFO = """\
==========
VULKANINFO
==========
GPU0:
\tapiVersion         = 1.4.354
\tvendorID           = 0x8086
\tdeviceID           = 0x7d67
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = Intel(R) Graphics (ARL)
"""


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_discover_cpu(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    _write(cpuinfo, SAMPLE_CPUINFO)
    topo = discover_cpu(cpuinfo)
    assert topo.model_name == "Intel(R) Core(TM) Ultra 5 235T"
    assert topo.logical_cpus == 2
    assert topo.physical_cores == 2
    assert topo.sockets == 1
    assert topo.max_mhz == 4400.0


def test_parse_vulkaninfo_summary() -> None:
    parsed = parse_vulkaninfo_summary(SAMPLE_VULKANINFO)
    assert len(parsed) == 1
    assert parsed[0]["deviceName"] == "Intel(R) Graphics (ARL)"
    assert parsed[0]["apiVersion"] == "1.4.354"
    assert parsed[0]["vendorID"] == "0x8086"
    assert parsed[0]["deviceID"] == "0x7d67"


def test_discover_igpus_and_npus_and_rapl(tmp_path: Path) -> None:
    cpuinfo = tmp_path / "cpuinfo"
    _write(cpuinfo, SAMPLE_CPUINFO)

    pci_gpu = tmp_path / "pci" / "0000:00:02.0"
    _write(pci_gpu / "vendor", "0x8086\n")
    _write(pci_gpu / "device", "0x7d67\n")
    drv_i915 = tmp_path / "drivers" / "i915"
    drv_i915.mkdir(parents=True)
    (pci_gpu / "driver").symlink_to(drv_i915)

    drm = tmp_path / "drm"
    (drm / "renderD128").mkdir(parents=True)
    (drm / "renderD128" / "device").symlink_to(pci_gpu)
    (drm / "card1").mkdir(parents=True)
    (drm / "card1" / "device").symlink_to(pci_gpu)

    pci_npu = tmp_path / "pci" / "0000:00:0b.0"
    _write(pci_npu / "vendor", "0x8086\n")
    _write(pci_npu / "device", "0xad1d\n")
    _write(pci_npu / "npu_max_frequency_mhz", "1633\n")
    drv_vpu = tmp_path / "drivers" / "intel_vpu"
    drv_vpu.mkdir(parents=True)
    (pci_npu / "driver").symlink_to(drv_vpu)

    accel = tmp_path / "accel"
    (accel / "accel0").mkdir(parents=True)
    (accel / "accel0" / "device").symlink_to(pci_npu)

    powercap = tmp_path / "powercap"
    _write(powercap / "intel-rapl:0" / "name", "package-0\n")
    _write(powercap / "intel-rapl:0" / "energy_uj", "123456\n")
    _write(powercap / "intel-rapl:0" / "max_energy_range_uj", "262143328850\n")
    _write(powercap / "intel-rapl:1" / "name", "psys\n")
    _write(powercap / "intel-rapl:1" / "energy_uj", "789000\n")
    _write(powercap / "intel-rapl:1" / "max_energy_range_uj", "262143328850\n")

    inv = discover_hardware(
        cpuinfo_path=cpuinfo,
        drm_root=drm,
        accel_root=accel,
        powercap_root=powercap,
        runner=lambda _cmd: SAMPLE_VULKANINFO,
        enable_openvino_probe=False,
    )
    assert inv.triad_capable is True
    assert len(inv.igpus) == 1
    assert inv.igpus[0].driver == "i915"
    assert inv.igpus[0].card_node == "/dev/dri/card1"
    assert inv.igpus[0].vulkan_name == "Intel(R) Graphics (ARL)"
    assert inv.igpus[0].is_integrated is True
    assert len(inv.npus) == 1
    assert inv.npus[0].accel_node == "/dev/accel/accel0"
    assert inv.npus[0].driver == "intel_vpu"
    assert inv.npus[0].max_frequency_mhz == 1633
    assert {z.zone_name for z in inv.rapl_zones} == {"pkg", "psys"}


def test_discover_missing_dirs(tmp_path: Path) -> None:
    assert discover_igpus(drm_root=tmp_path / "missing", runner=lambda _c: None) == []
    assert discover_npus(accel_root=tmp_path / "missing") == []
