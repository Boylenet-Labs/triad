"""Command-line interface for Boylenet Triad."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from triad.bench import run_triad_benchmark
from triad.discovery import discover_hardware
from triad.rapl import RaplSampler
from triad.scheduler import Engine, WorkloadSpec, build_triad_plan


def _cmd_discover(args: argparse.Namespace) -> int:
    inv = discover_hardware(enable_openvino_probe=not args.no_openvino)
    print(inv.to_json())
    return 0


def _cmd_power(args: argparse.Namespace) -> int:
    sampler = RaplSampler()
    deltas = sampler.measure_window(duration_s=args.duration)
    payload = {
        "meter_location": "on-package Intel RAPL (not external wall meter)",
        "duration_s": args.duration,
        "zones": {k: asdict(v) for k, v in deltas.items()},
    }
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    inv = discover_hardware(enable_openvino_probe=not args.no_openvino)
    workloads = [
        WorkloadSpec(
            name=args.embed_name,
            kind="embedding",
            batch_size=args.embed_batch,
            precision=args.embed_precision,
            fake_quantize_ops=args.fake_quantize_ops,
            preferred_engine=Engine.NPU if args.prefer_npu else None,
        )
    ]
    if args.with_llm:
        workloads.append(WorkloadSpec(name="llm_decode", kind="llm", estimated_mem_gb=1.0))
    if args.with_cpu_embed:
        workloads.append(
            WorkloadSpec(
                name="cpu_embed_stream",
                kind="embedding",
                batch_size=6,
                precision="fp32",
                preferred_engine=Engine.CPU,
            )
        )
    plan = build_triad_plan(
        inventory=inv,
        workloads=workloads,
        pkg_temp_c=args.pkg_temp_c,
        available_mem_gb=args.available_mem_gb,
    )
    print(json.dumps(plan.to_dict(), indent=2, allow_nan=False))
    return 0 if plan.admitted else 2


def _cmd_bench(args: argparse.Namespace) -> int:
    result = run_triad_benchmark(
        model_path=Path(args.model),
        tokenizer_path=Path(args.tokenizer),
        inputs_path=Path(args.inputs),
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        phase_duration_s=args.phase_duration,
        cpu_batch=args.cpu_batch,
        npu_batch=args.npu_batch,
        jobs=args.jobs,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triad",
        description="Heterogeneous CPU, iGPU, and NPU orchestration and RAPL benchmarking.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Inspect CPU, iGPU, NPU, and RAPL hardware.")
    p_disc.add_argument("--no-openvino", action="store_true", help="Skip OpenVINO device probe.")
    p_disc.set_defaults(func=_cmd_discover)

    p_pwr = sub.add_parser("power", help="Measure Intel RAPL pkg/psys power over a window.")
    p_pwr.add_argument("--duration", type=float, default=5.0, help="Sampling window in seconds.")
    p_pwr.set_defaults(func=_cmd_power)

    p_plan = sub.add_parser("plan", help="Generate a guarded Triad placement plan.")
    p_plan.add_argument("--no-openvino", action="store_true")
    p_plan.add_argument("--embed-name", default="embed_primary")
    p_plan.add_argument("--embed-batch", type=int, default=6)
    p_plan.add_argument(
        "--embed-precision",
        choices=("fp32", "fp16", "int8_weights_only", "int8_qdq"),
        default="fp32",
    )
    p_plan.add_argument("--fake-quantize-ops", type=int, default=0)
    p_plan.add_argument("--prefer-npu", action="store_true")
    p_plan.add_argument("--with-llm", action="store_true")
    p_plan.add_argument("--with-cpu-embed", action="store_true")
    p_plan.add_argument("--pkg-temp-c", type=float, default=None)
    p_plan.add_argument("--available-mem-gb", type=float, default=None)
    p_plan.set_defaults(func=_cmd_plan)

    p_bench = sub.add_parser("bench", help="Run the CPU+iGPU+NPU Triad benchmark.")
    p_bench.add_argument("--model", required=True, help="Path to FP32 ONNX embedding model.")
    p_bench.add_argument("--tokenizer", required=True, help="Path to tokenizer.json.")
    p_bench.add_argument("--inputs", required=True, help="Path to synthetic inputs JSON.")
    p_bench.add_argument("--ollama-url", default=None, help="Local Ollama endpoint URL.")
    p_bench.add_argument("--ollama-model", default="qwen2.5-coder:0.5b")
    p_bench.add_argument("--phase-duration", type=float, default=25.0)
    p_bench.add_argument("--cpu-batch", type=int, default=6)
    p_bench.add_argument("--npu-batch", type=int, default=1)
    p_bench.add_argument("--jobs", type=int, default=4)
    p_bench.add_argument("--cache-dir", default=None)
    p_bench.add_argument("--output", default=None)
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
