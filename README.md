# Boylenet Triad

*Three compute engines. One system.*

> *"How much useful computation can we extract from hardware people already own?"*

**Triad** is a lightweight Python toolkit and reproducible hardware study for running **concurrent AI workloads across CPU, integrated GPU (Vulkan 1.4), and NPU** on a single consumer Intel Arrow Lake-S system while measuring **on-package Intel RAPL `pkg` and `psys` power** (never external wall-meter watts) and guarding against silent numerical corruption.

[![CI](https://github.com/Boylenet-Labs/triad/actions/workflows/ci.yml/badge.svg)](https://github.com/Boylenet-Labs/triad/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

---

## Key Results (Intel Core Ultra 5 235T, Arrow Lake-S, Linux 7.0.0)

1. **NPU 3720 beats 14-core CPU on MiniLM FP32 embeddings at a fraction of the power:**
   `158.38` vs `153.28 sent/s` (`1.033×` faster) at **`17.20 W`** vs **`74.75 W`** Intel RAPL `pkg` (`+4.99 W` vs `+62.54 W` incremental above `12.21 W` idle — **`12.95×` higher `sent/s` per incremental `pkg` watt**: `31.74` vs `2.45 sent/s/W`), `41.5°C` avg vs `59.0°C` avg, and `1.63%` CPU utilization.
2. **NPU 3720 + Arc iGPU Vulkan 1.4 run almost orthogonally:**
   `99.11%` NPU retention (`156.97 sent/s`) + `96.28%` Arc Vulkan decode retention (`21.23 tok/s`). Incremental Intel RAPL `pkg` power is additive: `+4.99 W + +9.52 W = +14.51 W` predicted vs **`+14.55 W`** measured (`26.76 W` total `pkg`, `43.3°C` avg).
3. **Full Triad (`CPU + Arc Vulkan 1.4 + NPU 3720`) executes concurrently inside `66.63 W` `pkg` / `57.7°C` avg (zero PROCHOT):**
   **`243.58 sent/s`** combined embeddings (`125.74` CPU + `117.84` NPU, **`+58.9%`** vs solo CPU) **plus `12.29 tok/s`** concurrent `qwen2.5-coder:0.5b` LLM decode. Slowdown in full Triad is driven by PL1/PL2 package power capping (NPU clock `1596 → 1233 MHz`, iGPU active clock `490 → 354 MHz`) and shared DDR5 bandwidth contention.
4. **Silent numerical corruption caught & attributed across all three engines:**
   - **NPU (`openvino#40411`):** Reproduced on Linux with newer driver compiler `524293` (both `batch>=2` FP32 corruption obeying the `odd(b)` identical-row law and QDQ quantized collapse).
   - **Arc iGPU & CPU `f16` (`MatMulInteger` `int32 → f16` overflow):** Attributed *away* from `intel/compute-runtime` (`neo 26.05`) and *away* from `openvino#40715`'s shared-constant `NoClamp` bug — caused by OpenVINO `f16` compression narrowing valid `int32` `MatMul_quant` accumulators exceeding `±65,504.0` before dequantization scaling.

---

## Architecture

```mermaid
flowchart LR
    subgraph Control["triad/ Python Package"]
        D["discovery.py<br/>CPU · DRM/Vulkan · /dev/accel · RAPL"]
        R["rapl.py<br/>Wrap-safe pkg & psys deltas"]
        S["scheduler.py<br/>Thermal, memory, #40411 & f16 guards"]
        B["bench.py<br/>Concurrent harness & cosine validator"]
    end

    D --> S
    R --> B
    S --> B

    subgraph Silicon["Single Arrow Lake-S Package (Core Ultra 5 235T)"]
        CPU["CPU (6P+8E, 14 cores)<br/>OpenVINO FP32 b=6<br/>AsyncInferQueue(4)"]
        IGPU["Arc iGPU (48 EUs, Vulkan 1.4)<br/>Ollama Vulkan backend<br/>25/25 tensors offloaded"]
        NPU["NPU 3720 (AI Boost)<br/>OpenVINO FP32 static b=1<br/>AsyncInferQueue(4)"]
    end

    B --> CPU
    B --> IGPU
    B --> NPU
```

- **`triad/discovery.py`** — Auto-detects CPU topology (`/proc/cpuinfo`), DRM render nodes enriched via `vulkaninfo --summary`, `/dev/accel/accel*` NPUs + OpenVINO properties, and Linux `powercap` RAPL domains.
- **`triad/rapl.py`** — Wrap-safe monotonic energy delta reader for `intel-rapl:*` (`pkg`, `psys`, `core`, `uncore`), preferring MSR domains over MMIO duplicates and explicitly tagging readings as *on-package Intel RAPL (not external wall meter)*.
- **`triad/scheduler.py`** — Heterogeneous placement planner with thermal/memory admission checks, automatic `batch>=2 → static batch=1` `AsyncInferQueue` rewrite for NPU (`openvino#40411` Regime 1), QDQ exclusion from NPU (Regime 2), and automatic `INFERENCE_PRECISION_HINT=f32` fallback when FP16 overflow risk is flagged.
- **`triad/bench.py`** — Concurrent idle/solo/pair/triad benchmark runner and masked cosine-similarity validator emitting strict RFC 8259 JSON (`allow_nan=False`).

---

## Simultaneous Triad Benchmark

All power figures below are **on-package Intel RAPL `pkg` and `psys` platform power** (12-second aligned interval averages from Linux `powercap`), **NOT external wall-meter measurements**.

![Arrow Lake Triad Throughput and RAPL Power](charts/triad_throughput_power.png)

| Phase | CPU FP32 (`b=6`, `sent/s`) | NPU 3720 FP32 (`b=1`, `sent/s`) | Arc Vulkan (`tok/s` dec / pref) | Pkg Temp (avg / max) | Intel RAPL `pkg` / `psys` (12s avg W) | Throttle Flags |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `idle_baseline` | — (1.45% util) | — (0.0% util) | — (0.0% act) | 38.5 / 41.0°C | **12.21 W / 34.46 W** | none |
| `solo_cpu` | **153.28** (85.88%) | — | — | 59.0 / 66.0°C | **74.75 W / 127.89 W** | PL1, PL2 |
| `solo_arc_vulkan` | — (13.47%) | — | **22.05 / 1343.15** | 44.8 / 46.0°C | **21.73 W / 49.89 W** | PL4 |
| `solo_npu_3720` | — (1.63%) | **158.38** (100.0%) | — | **41.5 / 45.0°C** | **17.20 W / 44.14 W** | none |
| `pair_npu_plus_arc_vulkan` | — (13.66%) | **156.97** (99.11%) | **21.23 / 1163.77** (96.28%) | 43.3 / 46.0°C | **26.76 W / 59.26 W** | PL4 |
| `triad_cpu_plus_arc_vulkan_plus_npu` | **125.74** (82.03%) | **117.84** (74.40%) | **12.29 / 653.13** (55.74%) | 57.7 / 64.0°C | **66.63 W / 118.21 W** | PL1, PL2 |

*Workloads:* CPU & NPU ran `Xenova/all-MiniLM-L6-v2` FP32 (`seq=256`, `AsyncInferQueue(jobs=4)`, `THROUGHPUT`); Arc iGPU ran Ollama `0.40.18` Vulkan backend (`Mesa 26.2.4`, `Vulkan 1.4.354`) serving `qwen2.5-coder:0.5b` (`num_predict=256`, `temperature=0`, 25/25 tensors / 24/24 layers offloaded to `Vulkan0: Intel(R) Graphics (ARL)`). Full machine-readable receipt: [`benchmarks/receipts/arrow_lake_triad_benchmark.json`](benchmarks/receipts/arrow_lake_triad_benchmark.json).

*Note on timing:* Kernel decode rates (`eval_tok_per_s_kernel`) are reported above alongside wall-clock rates inside the JSON receipt (`21.94`, `21.13`, `12.23 tok/s`). In the `solo_arc_vulkan` and `pair_npu_plus_arc_vulkan` phases, the final 256-token decode completed cleanly inside the inter-phase cooldown window with zero overlap.

![Triad Engine Retention and Incremental RAPL pkg Additivity](charts/triad_retention_and_additivity.png)

### Power Efficiency Ratios (Intel RAPL `pkg`, Denominator Stated)

| Metric | NPU 3720 FP32 (`b=1`) | 14-Core CPU FP32 (`b=6`) | Ratio |
| --- | ---: | ---: | ---: |
| Throughput (`sent/s`) | 158.38 | 153.28 | `1.033×` |
| Total `pkg` power (W, RAPL) | 17.20 | 74.75 | `0.230×` |
| Incremental `pkg` power above `12.21 W` idle (W, RAPL) | 4.99 | 62.54 | `0.080×` |
| `sent/s` per total `pkg` W | **9.21** | 2.05 | **`4.49×`** |
| `sent/s` per incremental `pkg` W | **31.74** | 2.45 | **`12.95×`** |

---

## 3-Node Concurrent Arrow Lake Triad Scaling (v1.1)

To test multi-node horizontal scaling with **zero cross-node shared-package PL1/PL2 contention** (each node still executes within its own per-package PL1 envelope), three same-SKU Intel Core Ultra 5 235T (Arrow Lake-S) systems (`arrow_lake_node_a`, `arrow_lake_node_b`, `arrow_lake_node_c`) ran the full concurrent Triad workload simultaneously across **3 counterbalanced trials** (`1→3`, `3→1`, `1→3`) inside NTP-aligned **32.0-second common wall-clock windows** (max `chrony` offset across all trials: **`0.0226 ms`**). Every node verified full Vulkan 1.4 offload (`25/25 tensors (24/24 transformer layers)`, `size_vram == size`) and NPU FP32 parity against CPU FP32 (**`cos_min = 0.999997`**, `max_abs_diff = 0.261539` across 6 deterministic samples on compiler `524293` on all three nodes, gate `>= 0.99`; differs from v1.0's `0.135443` due to different input sentences).

All power figures below are **combined on-package Intel RAPL `pkg` and `psys` MSR powercap readings**, **NOT external wall-meter measurements**.

![3-Node Concurrent Arrow Lake-S Triad Scaling](charts/triad_3node_scaling.png)

| Phase / Trial | Order | Sync Common-Window `sent/s` | Full-Run Sum `sent/s` | Sync Streamed `tok/s` | Kernel Eval `tok/s` | Combined Intel RAPL `pkg` / `psys` (W) | `sent/s` per Total `pkg` W |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `idle_baseline` (3 nodes) | simultaneous | — | — | — | — | **31.48 W / 95.22 W** | — |
| `t1_1node_a` (`node_a`) | `1 → 3` | 249.57 | 248.82 | 8.03 | 10.92 | 62.24 W / 110.64 W | 4.01 |
| `t2_1node_b` (`node_b`) | `3 → 1` | 222.22 | 224.94 | 7.78 | 10.82 | 54.43 W / 97.20 W | 4.08 |
| `t3_1node_c` (`node_c`) | `1 → 3` | 247.19 | 246.29 | 8.06 | 10.83 | 62.26 W / 111.24 W | 3.97 |
| **1-Node Mean (A/B/C)** | — | **239.66** | — | **7.96** | **10.86** | **59.64 W / 106.36 W** | **4.02** |
| `t1_3node_sync` | `1 → 3` | **722.65** | 722.96 | **24.12** | **32.71** | 180.07 W / 320.47 W | 4.01 |
| `t2_3node_sync` | `3 → 1` | **685.79** | 692.46 | **23.47** | **32.53** | 166.46 W / 300.88 W | 4.12 |
| `t3_3node_sync` | `1 → 3` | **720.10** | 720.57 | **24.10** | **32.63** | 179.02 W / 319.60 W | 4.02 |
| **3-Node Mean (3 trials)** | — | **709.51** | **712.00** | **23.90** | **32.62** | **175.18 W / 313.65 W** | **4.05** |

- **Scaling efficiency vs same-session 1-node mean (`3×` ideal):**
  - Embeddings (common-window): **`2.960×` (`98.68%` of `3×`)** (`stdev = 20.58 sent/s`; `97.10%` of `3×` vs the v1.0 single-node `243.58 sent/s` reference).
  - Arc Vulkan LLM decode: **`3.003×` (`100.11%` of `3×`)** streamed common-window / **`3.005×` (`100.16%` of `3×`)** kernel eval (slightly above `100%` is within run-to-run noise, `stdev = 0.37 tok/s`; `88.48%` of `3×` vs the v1.0 `12.29 tok/s` reference; note `stream=true` inter-request overhead/prompt eval accounts for part of the gap between streamed common-window `tok/s` and kernel `eval_tok/s`, GPU active 82–86%, with verified `chunk_to_eval_ratio = 1.0` on every request — not directly timed in the JSON).
- **Combined Intel RAPL aggregate efficiency (mean of 3 trials):**
  - **`4.050 sent/s/W`** total `pkg` (**`4.937 sent/s/W`** incremental `pkg` above `31.48 W` idle, `+143.70 W` delta).
  - **`2.262 sent/s/W`** total `psys` (**`3.248 sent/s/W`** incremental `psys` above `95.22 W` idle, `+218.43 W` delta).
- **Honest notes:** `throttle_pl1_any=True` (`throttle_pl2_any=False`, `throttle_pl4_any=False`, `PROCHOT=False`, max `63.0–65.0°C`) occurred on **all 12/12 per-node measurements across all 6 phases**. Back-to-back sustained PL1 soak reduced per-node power and embedding throughput from `~62–63 W / ~242–250 sent/s` to `~54–56 W / ~222–231 sent/s` on every node running consecutive active phases: `arrow_lake_node_a` in `t1_3node_sync` (`54.324 W`, `228.75 sent/s`), all three nodes in `t2_3node_sync` (`55.37–55.634 W`, `224.84–231.35 sent/s`) and `t2_1node_b` (`54.429 W`, `222.22 sent/s`), and `arrow_lake_node_c` in `t3_3node_sync` (`54.652 W`, `227.97 sent/s`). Nodes A and B ran Ollama `0.40.18` (`460,817,693` bytes) while Node C ran Ollama `0.40.12` (`460,062,719` bytes), all with `OLLAMA_VULKAN=1` + `OLLAMA_IGPU_ENABLE=1` so Arrow Lake iGPU is not dropped. Full receipt: [`benchmarks/receipts/triad_3node_scaling.json`](benchmarks/receipts/triad_3node_scaling.json).

---

## Correctness Findings: `openvino#40411` & Arc iGPU `f16 NaN` Triage

![OpenVINO 2026.4.1 Correctness Matrix and MatMulInteger int32 to f16 Overflow](charts/npu_40411_and_f16_matrix.png)

### 1. `openvino#40411` Linux Parity (NPU 3720, Compiler `524293`)

Tested with OpenVINO `2026.4.1-22982`, `intel-level-zero-npu` / `intel-driver-compiler-npu` / `intel-fw-npu` `1.39.1`, `NPU_COMPILER_VERSION=524293`, and SHA-256-verified `Xenova/all-MiniLM-L6-v2` (`seq=256`, gate `cos_min >= 0.99` vs CPU FP32):

| Cell | Device | Model | Batch | `cos_min` vs CPU FP32 | `max_abs_diff` | Verdict |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `cpu_fp32_b6` | CPU | FP32 | 6 | 1.000000 | 0.000000 | PASS |
| `gpu_fp32_b6` | GPU | FP32 | 6 | 0.999996 | 0.146738 | PASS |
| `npu_default_fp32_b1` | NPU | FP32 | 1 | **0.999996** | **0.135443** | PASS |
| `npu_concurrent_b1` (`AsyncInferQueue(4)`) | NPU | FP32 | 1×4 | **0.999996** | **0.135443** | PASS |
| `npu_default_fp32_b2` | NPU | FP32 | 2 | **0.320548** | 5.011270 | FAIL (Regime 1) |
| `npu_default_fp32_b3`..`b6` | NPU | FP32 | 3..6 | 0.316282..0.368286 | 5.077432..5.179971 | FAIL (Regime 1, `odd(b)` law) |
| `npu_default_quant_b1` / `b2` / `b6` | NPU | QDQ INT8 | 1 / 2 / 6 | 0.238512 / 0.238407 / 0.244643 | 6.197520..6.437732 | FAIL (Regime 2) |
| `gpu_quant_b1` / `b6` (default `f16`) | GPU | QDQ INT8 | 1 / 6 | `null` (`100% NaN`) | `null` | FAIL (see triage below) |

Full receipt: [`benchmarks/receipts/arrow_lake_npu_40411.json`](benchmarks/receipts/arrow_lake_npu_40411.json).

**Defensible deployment guidance:** tested static `batch=1`, weights-only INT8 (`0 FakeQuantize`) avoided both observed `#40411` failure modes across evaluated inputs, `cos_min = 0.999996`, `max_abs_diff = 0.1354` (exact FP32 `batch=1` / `AsyncInferQueue(4)` reference validation vs CPU FP32; structural check on `OpenVINO/bge-m3-int8-ov` confirmed static `[1, 256]`, weights-only `u8`, `group_size=-1`, `0 FakeQuantize` ops). Always validate cosine similarity on your own target model, driver, and input distribution rather than assuming general safety across unverified models.

### 2. Arc iGPU `f16 NaN` Attribution Triage (`neo 26.05` vs `#40715` vs `#41305`)

Initially, `model_quantized.onnx` on Linux Arrow Lake Arc iGPU (`libze-intel-gpu1 26.05.37020.3-1`, default `f16` precision) returned **100% `NaN`** (`98,304/98,304` at `batch=1`, `589,824/589,824` at `batch=6`) while `INFERENCE_PRECISION_HINT=f32` matched CPU quantized identically (`0` NaNs, pooled cosine `0.999999999999987`).

We ran controlled attribution experiments isolating OpenVINO's precision compression pass against the Intel `compute-runtime` driver and upstream issues `#40715` / `#41305` ([`benchmarks/receipts/arc_f16_nan_triage.json`](benchmarks/receipts/arc_f16_nan_triage.json)):

| Hypothesis | Verdict | Direct Evidence |
| --- | --- | --- |
| `intel/compute-runtime` (`neo 26.05`) Xe-LPG driver bug | **Ruled out** | `CPU` with `INFERENCE_PRECISION_HINT=f16` reproduces the exact same **100% NaN** (`98,304/98,304` at `b=1`, `589,824/589,824` at `b=6`). `GPU` with `INFERENCE_PRECISION_HINT=f32` or `EXECUTION_MODE_HINT=ACCURACY` yields **0 NaNs** and matches CPU quantized. |
| `openvino#40715` shared `>65,504` Constant `NoClamp` | **Ruled out for this model** | OpenVINO `2026.4.1` *does* reproduce `#40715`'s synthetic test (`16/16 NaN` on both `CPU f16` and `GPU f16` when `exp_branch=True`). However, `model_quantized.onnx` has only one constant `>65,504.0` (`/Constant_1 = -3.4028e38`, single consumer `/Mul`), `model.onnx` (FP32) has the identical constant and passes on both `GPU f16` and `CPU f16`, and clamping `/Constant_1` to `-65,504.0` **still returns 100% NaN** on both `GPU f16` and `CPU f16`. |
| Same defect class as `openvino#41305` (FP16 activation overflow `>65,504.0`) | **Confirmed (distinct op pattern)** | Under `f16` compression, OpenVINO narrows `Convert(int32 → f32)` `MatMulInteger` accumulators into `f16` *before* dequantization scaling (`output_scale`). Valid `CPU f32` values reach **`[-107,629, +120,880]`** in `layer.4/output/dense/MatMul_quant` and **`[-156,570, +228,606]`** in `layer.5/output/dense/MatMul_quant` — overflowing to `±Inf` (`inf=22` on `CPU f16`, `inf=21` on `GPU f16` after `layer.4` cast; `inf=12,288` on `GPU f16` after `layer.5` cast) and propagating through `LayerNorm` / `DynamicQuantizeLinear` into 100% `NaN`. |

**Causal intervention check:** clamping the 36 `Convert(int32 → f32)` `MatMul_quant` output cast inputs to `[-65504, 65504]` eliminates **100% of NaNs** on both `GPU f16` and `CPU f16` (`0/98,304` at `b=1`, `0/589,824` at `b=6`, `cos_min` vs CPU quant `0.9887` at `b=6` due to peak clipping). **Full-accuracy workaround:** pass `{"INFERENCE_PRECISION_HINT": "f32"}` (or `{"EXECUTION_MODE_HINT": "ACCURACY"}`) when running QDQ `MatMulInteger` models on OpenVINO `GPU` or `CPU f16`.

#### Minimal Self-Contained Reproducer (Zero External Downloads)

[`scripts/repro_openvino_matmul_int32_f16_nan.py`](scripts/repro_openvino_matmul_int32_f16_nan.py) (58 lines) constructs a synthetic 2-layer ONNX `MatMulInteger` (`int8 × int8 → int32 → Cast(f32) → Mul(scale)`) graph whose unscaled accumulator reaches `±122,880` (`>65,504.0`) while the scaled output is `±1.0`:

| Config | `y1` (Layer 1 scaled output) | `out` (2-layer output) |
| --- | --- | --- |
| `CPU f32` | `[[1.0, -1.0]]` | `[[1.0]]` |
| `CPU f16` (`INFERENCE_PRECISION_HINT=f16`) | `[[inf, -inf]]` | `[[nan]]` |
| `GPU` default (`f16`) | `[[inf, -inf]]` | `[[nan]]` |
| `GPU f32` (`INFERENCE_PRECISION_HINT=f32`) | `[[1.0, -1.0]]` | `[[1.0]]` |
| `GPU` `EXECUTION_MODE_HINT=ACCURACY` | `[[1.0, -1.0]]` | `[[1.0]]` |

Positive control with `x = 50` (unscaled `±51,200 <= 65,504`): with the shipped default `build_model(scale1=1.0 / 122880.0)`, `y1 ≈ ±0.4167` (`±0.416667` fp32 / `±0.417969` fp16), `q2 = Cast(y1, int8) = [0, 0]`, and `out ≈ 0.2083` (`0.208333` fp32 / `0.208984` fp16); in the live OpenVINO run overriding `build_model(scale1=1.0 / 51200.0)` so `y1 = ±1.0`, all five configurations stayed finite (`1.0`–`1.001953125`).

---

## Orchestra Multi-System Receipts (2026-12-21)

Sanitized, hash-verified multi-system follow-up results are documented in [`docs/orchestra_20261221_receipts.md`](docs/orchestra_20261221_receipts.md) with machine-readable summary [`benchmarks/receipts/orchestra_20261221_summary.json`](benchmarks/receipts/orchestra_20261221_summary.json) (all `Intel RAPL` figures remain on-package `pkg` / `psys`, NOT external wall-meter measurements):

- **Arrow Lake 3-Engine Unthrottling (`H4B` / `T5`, `EXPLORATION`, `N=2`, `16 s` windows):** `4.63×` LLM (`40.50` vs `8.75 tok/s`), `876.47 MHz` Arc (`2.56×`), `-9.86%` `psys` (`116.06` vs `128.76 W`), `-30.44%` `pkg`, `2.12×` utility/`psys` W, `RC6` idle `38.60% → 14.45–16.20%`; honest `1.045×` embed miss (`hypothesis_confirmed=false`), `t=2` E-core pinning observation (`+16.9%` embed with `19.59 vs 19.72 tok/s` LLM), and protocol deviation excluded from primary `T5` scoring.
- **Automatic Node Onboarding 4-Node `F59` Replication (`H4C` Gen 1–4, `BOARD`, prior-receipt-blocked):** Development hosts iterated Gen 1 (`208.85% PARTIAL`, Node 4) → Gen 2 (`11.92% FAIL`, Node 1) → Gen 3 (`10.73% PARTIAL`, Node 1) → Gen 4 (**`7.44%` mean / `7.91%` median MAPE**, **`3/4` overall `<10%` PASS** on real `O_DIRECT` NVMe); **truly unseen new-host replication `1/2`** (Node 2 `11.17% PARTIAL`, Node 3 `8.75% PASS`); dev host Node 4 improved `208.85% → 2.77%` (**`75.44×`** error cut in `0.430 s`, every metric `<=3.08%`).
- **ISA Reversal Replication (`H4A` / `F41`, `BOARD`, exploratory `n=2`):** Dual-Socket Xeon Skylake-SP (`Qwen3-Coder-30B-A3B Q4_K_M`, `-t 8`): `avx2_fma_256` beat `avx512_prefer512` by **`+7.28%` decode** (`16.3316` vs `15.2227 tok/s`) and **`+4.28%` prefill** (`70.0828` vs `67.2058 tok/s`), replicating prior `+8.33%` decode measurement.

---

## Quick Start & Reproduction

```bash
git clone https://github.com/Boylenet-Labs/triad.git
cd triad
python3 -m pip install -e ".[dev]"

# Discover CPU, Vulkan iGPU, /dev/accel NPU, and Intel RAPL domains
triad discover

# Sample on-package Intel RAPL pkg and psys power (not external wall meter)
triad power --duration 5

# Build a guarded Triad placement plan (rewrites NPU batch=6 -> static batch=1 x 4)
triad plan --embed-batch 6 --with-llm --with-cpu-embed --pkg-temp-c 45 --available-mem-gb 20

# Run verification tests, lint, and OPSEC hygiene checks
ruff check triad scripts tests
pytest -v
python3 scripts/opsec_hygiene_check.py
```

To regenerate the charts from the JSON receipts:

```bash
python3 -m pip install -e ".[charts]"
python3 scripts/generate_charts.py
```

---

## Documentation & Governance

- [Quick Start](docs/QUICKSTART.md)
- [Hardware Compatibility](docs/HARDWARE_COMPATIBILITY.md)
- [Changelog](CHANGELOG.md) · [Citation](CITATION.cff)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
