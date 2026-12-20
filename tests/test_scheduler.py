"""Unit tests for Triad workload placement and safety guards."""

from __future__ import annotations

from triad.discovery import CpuTopology, GpuDevice, HardwareInventory, NpuDevice
from triad.scheduler import Engine, ThermalMemoryGuard, WorkloadSpec, build_triad_plan


def _triad_inventory() -> HardwareInventory:
    return HardwareInventory(
        cpu=CpuTopology(
            model_name="Intel(R) Core(TM) Ultra 5 235T",
            logical_cpus=14,
            physical_cores=14,
            sockets=1,
        ),
        igpus=[
            GpuDevice(
                render_node="/dev/dri/renderD128",
                card_node="/dev/dri/card1",
                pci_slot="0000:00:02.0",
                vendor_id="0x8086",
                device_id="0x7d67",
                driver="i915",
                vulkan_name="Intel(R) Graphics (ARL)",
                vulkan_api_version="1.4.354",
            )
        ],
        npus=[
            NpuDevice(
                accel_node="/dev/accel/accel0",
                pci_slot="0000:00:0b.0",
                vendor_id="0x8086",
                device_id="0xad1d",
                driver="intel_vpu",
                max_frequency_mhz=1633,
                openvino_name="Intel(R) AI Boost",
                openvino_arch="3720",
                openvino_available=True,
            )
        ],
        openvino_devices=["CPU", "GPU", "NPU"],
    )


def test_triad_default_placement_and_batch1_rewrite() -> None:
    inv = _triad_inventory()
    plan = build_triad_plan(
        inv,
        [
            WorkloadSpec(name="embed_npu", kind="embedding", batch_size=6, precision="fp32"),
            WorkloadSpec(name="embed_cpu", kind="embedding", batch_size=6, precision="fp32"),
            WorkloadSpec(name="llm_main", kind="llm", estimated_mem_gb=1.0),
        ],
        pkg_temp_c=45.0,
        available_mem_gb=20.0,
    )
    assert plan.admitted is True
    by_name = {d.workload: d for d in plan.decisions}
    assert by_name["embed_npu"].engine == Engine.NPU
    assert by_name["embed_npu"].batch_size == 1
    assert by_name["embed_npu"].async_jobs == 4
    assert any("40411" in w for w in by_name["embed_npu"].warnings)
    assert by_name["embed_cpu"].engine == Engine.CPU
    assert by_name["embed_cpu"].batch_size == 6
    assert by_name["llm_main"].engine == Engine.IGPU
    assert any("PL1/PL2" in n for n in plan.guard_notes)


def test_qdq_model_excluded_from_npu_and_forced_f32_on_gpu() -> None:
    inv = _triad_inventory()
    plan = build_triad_plan(
        inv,
        [
            WorkloadSpec(
                name="embed_qdq",
                kind="embedding",
                batch_size=1,
                precision="int8_qdq",
                fake_quantize_ops=12,
                preferred_engine=Engine.NPU,
            )
        ],
    )
    assert plan.admitted is True
    d = plan.decisions[0]
    assert d.engine == Engine.IGPU
    assert d.fallback_applied is True
    assert d.openvino_config["INFERENCE_PRECISION_HINT"] == "f32"


def test_weights_only_int8_npu_uses_honest_caveat() -> None:
    inv = _triad_inventory()
    plan = build_triad_plan(
        inv,
        [
            WorkloadSpec(
                name="embed_wo_int8",
                kind="embedding",
                batch_size=1,
                precision="int8_weights_only",
                fake_quantize_ops=0,
            )
        ],
    )
    d = plan.decisions[0]
    assert d.engine == Engine.NPU
    assert any("avoided observed #40411 failure modes" in w for w in d.warnings)
    joined = " ".join(d.warnings).lower()
    assert "100% safe" not in joined
    assert "immune" not in joined


def test_thermal_and_memory_guards_block_admission() -> None:
    inv = _triad_inventory()
    guard = ThermalMemoryGuard(max_pkg_temp_c=80.0, min_available_mem_gb=6.0)
    hot_plan = build_triad_plan(
        inv,
        [WorkloadSpec(name="e", kind="embedding")],
        guard=guard,
        pkg_temp_c=82.5,
    )
    assert hot_plan.admitted is False
    assert any("temperature" in n for n in hot_plan.guard_notes)

    oom_plan = build_triad_plan(
        inv,
        [WorkloadSpec(name="big", kind="llm", estimated_mem_gb=5.0)],
        guard=guard,
        available_mem_gb=10.0,
    )
    assert oom_plan.admitted is False
    assert any("memory" in n for n in oom_plan.guard_notes)
