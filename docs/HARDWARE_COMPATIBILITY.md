# Hardware Compatibility Matrix — Boylenet Triad

Every entry is strictly grounded in `README.md` and JSON receipts under `benchmarks/receipts/`. Hardware without live receipts in this repository is explicitly marked **UNTESTED**.

## Verified Platform

| Component | Exact Measured Version / SKU | Status | Receipt Source |
| --- | --- | :---: | --- |
| CPU / Platform | 1x & 3x Intel Core Ultra 5 235T (`6P+8E`, 14 cores, Arrow Lake-S, 35W base TDP class), Ubuntu 26.04.1 LTS, Linux `7.0.0` | **VERIFIED** | `arrow_lake_triad_benchmark.json`, `triad_3node_scaling.json` |
| Integrated GPU | Intel Arc iGPU (48 EUs, `i915`, Mesa `26.2.4`, Vulkan `1.4.354`, `libze-intel-gpu1 26.05.37020.3-1`), Ollama `0.40.18` (Nodes A & B) / `0.40.12` (Node C) Vulkan backend (`25/25` tensors offloaded) | **VERIFIED (FP32 / Vulkan)** | `arrow_lake_triad_benchmark.json`, `triad_3node_scaling.json`, `arc_f16_nan_triage.json` |
| NPU | Intel NPU 3720 (AI Boost, `intel-level-zero-npu` / `intel-driver-compiler-npu` / `intel-fw-npu 1.39.1`, `NPU_COMPILER_VERSION=524293`) | **VERIFIED (FP32 static `b=1`)** | `arrow_lake_npu_40411.json`, `arrow_lake_triad_benchmark.json` |
| Telemetry | On-package Intel RAPL `pkg` and `psys` (`powercap` MSR domains; **not** external wall-meter watts) | **VERIFIED** | `arrow_lake_triad_benchmark.json` |
| OpenVINO Runtime | OpenVINO `2026.4.1-22982` | **VERIFIED (with guards below)** | `arrow_lake_npu_40411.json`, `arc_f16_nan_triage.json` |

## Known Failing / Guarded Configurations

| Engine & Model Config | Observed Behavior | Status | Workaround / Guard |
| --- | --- | :---: | --- |
| NPU 3720 FP32 `batch >= 2` (`b=2..6`) | `cos_min` `0.316-0.368` vs CPU FP32 (`odd(b)` identical-row corruption, `openvino#40411` Regime 1) | **FAIL (GUARDED)** | `triad/scheduler.py` rewrites `batch>=2` to static `batch=1` with `AsyncInferQueue(4)`. |
| NPU 3720 QDQ INT8 (`b=1, 2, 6`) | `cos_min` `0.238-0.245` (`0.238407` min) vs CPU FP32 (`openvino#40411` Regime 2) | **FAIL (GUARDED)** | Exclude QDQ INT8 from NPU; weights-only static `b=1` (`0 FakeQuantize`) passed structural check only (`OpenVINO/bge-m3-int8-ov`) — validate per model. |
| Arc iGPU & CPU `f16` on QDQ `MatMulInteger` | `100% NaN` (`int32 -> f16` narrowing overflow above `±65,504.0` before dequantization scale; same defect class as `openvino#41305`) | **FAIL (GUARDED)** | Pass `{"INFERENCE_PRECISION_HINT": "f32"}` or `{"EXECUTION_MODE_HINT": "ACCURACY"}`. |

## Untested Hardware (PRs Welcome)

| Platform / Component | Status | Notes |
| --- | :---: | --- |
| Intel Meteor Lake / Lunar Lake / Panther Lake / other Arrow Lake SKUs | **UNTESTED** | Verify driver compiler version and cosine similarity against CPU FP32 on your target SKU. |
| AMD Ryzen AI (XDNA / RDNA) & Qualcomm Snapdragon NPUs | **UNTESTED** | No receipts in this repository. |
| Discrete GPUs (NVIDIA / AMD / Intel Arc B-series) | **UNTESTED** | Outside the single-package Arrow Lake-S study scope. |
| Windows / macOS host environments | **UNTESTED** | RAPL and `/dev/accel` discovery target Linux. |
