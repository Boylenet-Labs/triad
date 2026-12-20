# Quick Start — Boylenet Triad

Reproducible setup for CPU/mock verification, hardware discovery, Intel RAPL power sampling, and chart regeneration.

## Prerequisites

- Python `>= 3.10`.
- Optional live Arrow Lake-S execution: Linux with `powercap` Intel RAPL (`pkg`/`psys`), DRM/Vulkan 1.4 (`vulkaninfo`), `/dev/accel/accel*` NPU driver, `openvino>=2025.0`, and Ollama Vulkan backend.

## 1. Local Install

```bash
git clone https://github.com/Boylenet-Labs/triad.git
cd triad
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

## 2. Lint, Test, Receipt & OPSEC Verification (No Special Hardware Required)

```bash
.venv/bin/ruff check triad scripts tests
.venv/bin/pytest -v
.venv/bin/python scripts/opsec_hygiene_check.py
.venv/bin/python scripts/verify_benchmarks.py --self-test
.venv/bin/python scripts/verify_benchmarks.py
```

## 3. Discovery, RAPL Power & Guarded Placement Planning

```bash
# Discover CPU topology, Vulkan iGPU, /dev/accel NPU, and Intel RAPL domains
.venv/bin/triad discover

# Sample on-package Intel RAPL pkg and psys power (not external wall meter)
.venv/bin/triad power --duration 5

# Build a guarded Triad placement plan (rewrites NPU batch=6 -> static batch=1 x 4)
.venv/bin/triad plan --embed-batch 6 --with-llm --with-cpu-embed --pkg-temp-c 45 --available-mem-gb 20
```

## 4. Minimal `MatMulInteger` `int32 -> f16` `NaN` Reproducer & Chart Regeneration

```bash
# Minimal synthetic reproducer (zero external downloads; requires openvino and onnx)
.venv/bin/python -m pip install -e ".[ov]" onnx
.venv/bin/python scripts/repro_openvino_matmul_int32_f16_nan.py

# Regenerate charts from verified JSON receipts
.venv/bin/python -m pip install -e ".[charts]"
.venv/bin/python scripts/generate_charts.py
```

See [`docs/HARDWARE_COMPATIBILITY.md`](HARDWARE_COMPATIBILITY.md) for verified Arrow Lake-S versions and known `openvino#40411` / `f16 NaN` failure modes.
