"""Concurrent CPU + iGPU + NPU Triad benchmark harness and cosine-similarity validator."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from triad.rapl import RaplDelta, RaplDomainReading, RaplSampler, compute_rapl_delta


@dataclass(frozen=True)
class ValidationReport:
    """Numerical fidelity report comparing candidate outputs to a CPU FP32 reference."""

    passed: bool
    gate: float
    batch_size: int
    nan_count: int
    inf_count: int
    total_elements: int
    cos_per_row: list[float | None]
    cos_min: float | None
    cos_mean: float | None
    max_abs_diff: float | None
    mean_abs_diff: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cosine_vector(a: np.ndarray, b: np.ndarray) -> float | None:
    af = np.asarray(a, dtype=np.float64).reshape(-1)
    bf = np.asarray(b, dtype=np.float64).reshape(-1)
    if not (np.all(np.isfinite(af)) and np.all(np.isfinite(bf))):
        return None
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 0.0
    return round(float(np.dot(af, bf) / denom), 6)


def validate_embeddings(
    candidate: np.ndarray,
    reference: np.ndarray,
    attention_mask: np.ndarray | None = None,
    gate: float = 0.99,
) -> ValidationReport:
    """Validate candidate token embeddings against a CPU FP32 reference tensor.

    Returns strict JSON-safe values (``None`` instead of ``NaN`` / ``Inf``).
    """
    cand = np.asarray(candidate, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if cand.shape != ref.shape:
        raise ValueError(f"shape mismatch: candidate={cand.shape} vs reference={ref.shape}")
    if cand.ndim != 3:
        raise ValueError(f"expected rank-3 [batch, seq, hidden] tensor, got shape {cand.shape}")

    nan_count = int(np.isnan(cand).sum())
    inf_count = int(np.isinf(cand).sum())
    total_elements = int(cand.size)

    cos_rows: list[float | None] = []
    for i in range(cand.shape[0]):
        if attention_mask is not None:
            mask = np.asarray(attention_mask[i], dtype=np.float64)
            valid = mask > 0
            c_vec = cand[i][valid].mean(axis=0) if np.any(valid) else cand[i].mean(axis=0)
            r_vec = ref[i][valid].mean(axis=0) if np.any(valid) else ref[i].mean(axis=0)
        else:
            c_vec = cand[i].mean(axis=0)
            r_vec = ref[i].mean(axis=0)
        cos_rows.append(_cosine_vector(c_vec, r_vec))

    if nan_count == 0 and inf_count == 0:
        abs_diff = np.abs(cand - ref)
        max_abs: float | None = round(float(abs_diff.max()), 6)
        mean_abs: float | None = round(float(abs_diff.mean()), 6)
        finite_cos = [c for c in cos_rows if c is not None]
        cos_min: float | None = min(finite_cos) if finite_cos else None
        cos_mean: float | None = round(sum(finite_cos) / len(finite_cos), 6) if finite_cos else None
        passed = cos_min is not None and cos_min >= gate
    else:
        max_abs = None
        mean_abs = None
        cos_min = None
        cos_mean = None
        passed = False

    return ValidationReport(
        passed=passed,
        gate=gate,
        batch_size=int(cand.shape[0]),
        nan_count=nan_count,
        inf_count=inf_count,
        total_elements=total_elements,
        cos_per_row=cos_rows,
        cos_min=cos_min,
        cos_mean=cos_mean,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
    )


def summarize_phase_rapl(
    start: dict[str, RaplDomainReading],
    end: dict[str, RaplDomainReading],
) -> dict[str, dict[str, Any]]:
    """Compute wrap-safe RAPL deltas for common zones across a benchmark phase."""
    out: dict[str, dict[str, Any]] = {}
    for zone, s_r in start.items():
        e_r = end.get(zone)
        if e_r is None or s_r.domain_id != e_r.domain_id:
            continue
        delta: RaplDelta = compute_rapl_delta(s_r, e_r)
        out[zone] = asdict(delta)
    return out


def compute_retention_pct(concurrent_rate: float, solo_rate: float) -> float:
    """Compute percentage of solo throughput retained during concurrent execution."""
    if solo_rate <= 0 or not math.isfinite(solo_rate):
        raise ValueError(f"solo_rate must be positive and finite, got {solo_rate}")
    return round(100.0 * concurrent_rate / solo_rate, 2)


def compute_incremental_efficiency(
    rate: float,
    phase_watts: float,
    idle_watts: float,
) -> float | None:
    """Compute work-rate per incremental watt above idle baseline."""
    incr = phase_watts - idle_watts
    if incr <= 0 or not math.isfinite(incr):
        return None
    return round(rate / incr, 3)


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _load_tokenized_inputs(
    tokenizer_path: Path,
    inputs_path: Path,
    batch_size: int,
    seq_len: int = 256,
) -> list[dict[str, np.ndarray]]:
    from tokenizers import Tokenizer  # type: ignore[import-not-found]

    payload = json.loads(inputs_path.read_text(encoding="utf-8"))
    sentences = payload["sentences"]
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok.enable_truncation(max_length=seq_len)
    tok.enable_padding(length=seq_len, pad_id=0, pad_token="[PAD]")
    encs = tok.encode_batch(sentences)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    tt = np.array([e.type_ids for e in encs], dtype=np.int64)
    if batch_size == 1:
        return [
            {
                "input_ids": ids[i : i + 1],
                "attention_mask": mask[i : i + 1],
                "token_type_ids": tt[i : i + 1],
            }
            for i in range(len(sentences))
        ]
    return [
        {
            "input_ids": ids[:batch_size],
            "attention_mask": mask[:batch_size],
            "token_type_ids": tt[:batch_size],
        }
    ]


def _ov_worker(
    model_path: str,
    tokenizer_path: str,
    inputs_path: str,
    device: str,
    batch_size: int,
    jobs: int,
    seq_len: int,
    cache_dir: str | None,
    ready_ev: Any,
    start_ev: Any,
    stop_ev: Any,
    quit_ev: Any,
    res_q: Any,
) -> None:
    import openvino as ov  # type: ignore[import-not-found]

    core = ov.Core()
    model = core.read_model(model_path)
    names = [inp.get_any_name() for inp in model.inputs]
    model.reshape({n: [batch_size, seq_len] for n in names})
    cfg: dict[str, str] = {"PERFORMANCE_HINT": "THROUGHPUT"}
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cfg["CACHE_DIR"] = cache_dir
    compiled = core.compile_model(model, device, cfg)
    feeds = _load_tokenized_inputs(
        Path(tokenizer_path), Path(inputs_path), batch_size=batch_size, seq_len=seq_len
    )
    compiled({n: feeds[0][n] for n in names})
    queue = ov.AsyncInferQueue(compiled, jobs=jobs)
    done = {"count": 0}

    def _cb(_req: Any, _userdata: Any) -> None:
        done["count"] += 1

    queue.set_callback(_cb)
    ready_ev.set()

    while not quit_ev.is_set():
        if not start_ev.wait(timeout=0.1):
            continue
        start_ev.clear()
        done["count"] = 0
        t0 = time.monotonic()
        sent = 0
        while not stop_ev.is_set():
            feed = feeds[sent % len(feeds)]
            queue.start_async({n: feed[n] for n in names})
            sent += 1
        queue.wait_all()
        dt = time.monotonic() - t0
        res_q.put(
            {
                "device": device,
                "batch_size": batch_size,
                "jobs": jobs,
                "duration_s": round(dt, 4),
                "inferences": done["count"],
                "sentences": done["count"] * batch_size,
                "sent_per_s": round(done["count"] * batch_size / dt, 2) if dt > 0 else 0.0,
            }
        )


def _ollama_generate_once(
    url: str,
    model: str,
    prompt: str,
    num_predict: int,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": num_predict, "temperature": 0, "seed": 42},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    return {
        "wall_s": wall_s,
        "prompt_eval_count": int(data.get("prompt_eval_count", 0)),
        "prompt_eval_duration_ns": int(data.get("prompt_eval_duration", 0)),
        "eval_count": int(data.get("eval_count", 0)),
        "eval_duration_ns": int(data.get("eval_duration", 0)),
    }


def _run_ollama_loop(
    url: str,
    model: str,
    prompt: str,
    num_predict: int,
    stop_ev: threading.Event,
    out: dict[str, Any],
) -> None:
    reqs: list[dict[str, Any]] = []
    t0 = time.monotonic()
    while not stop_ev.is_set():
        reqs.append(_ollama_generate_once(url, model, prompt, num_predict))
    dt = time.monotonic() - t0
    eval_tok = sum(r["eval_count"] for r in reqs)
    eval_s = sum(r["eval_duration_ns"] for r in reqs) / 1e9
    prompt_tok = sum(r["prompt_eval_count"] for r in reqs)
    prompt_s = sum(r["prompt_eval_duration_ns"] for r in reqs) / 1e9
    out.update(
        {
            "requests": len(reqs),
            "duration_s": round(dt, 4),
            "eval_tokens": eval_tok,
            "eval_tok_per_s_kernel": round(eval_tok / eval_s, 2) if eval_s > 0 else 0.0,
            "eval_tok_per_s_wall": round(eval_tok / dt, 2) if dt > 0 else 0.0,
            "prompt_tokens": prompt_tok,
            "prompt_tok_per_s_kernel": round(prompt_tok / prompt_s, 2) if prompt_s > 0 else 0.0,
        }
    )


def run_triad_benchmark(
    model_path: Path,
    tokenizer_path: Path,
    inputs_path: Path,
    ollama_url: str | None = None,
    ollama_model: str = "qwen2.5-coder:0.5b",
    phase_duration_s: float = 25.0,
    cooldown_s: float = 6.0,
    cpu_batch: int = 6,
    npu_batch: int = 1,
    jobs: int = 4,
    seq_len: int = 256,
    cache_dir: Path | None = None,
    prompt: str = (
        "Write a clean Python implementation of a thread-safe LRU cache with O(1) "
        "get and put operations, docstrings, type hints, and edge-case handling."
    ),
) -> dict[str, Any]:
    """Run idle, solo, pair, and triad phases with wrap-safe Intel RAPL telemetry.

    NOTE: ``npu_batch`` defaults to ``1`` to avoid the ``openvino#40411`` Regime 1
    batch>=2 corruption on Arrow Lake NPU 3720.
    """
    sampler = RaplSampler()
    ctx = mp.get_context("spawn")
    cpu_ready, cpu_start, cpu_stop, cpu_quit = (ctx.Event() for _ in range(4))
    npu_ready, npu_start, npu_stop, npu_quit = (ctx.Event() for _ in range(4))
    cpu_q: Any = ctx.Queue()
    npu_q: Any = ctx.Queue()

    cpu_proc = ctx.Process(
        target=_ov_worker,
        args=(
            str(model_path),
            str(tokenizer_path),
            str(inputs_path),
            "CPU",
            cpu_batch,
            jobs,
            seq_len,
            str(cache_dir / "cpu") if cache_dir else None,
            cpu_ready,
            cpu_start,
            cpu_stop,
            cpu_quit,
            cpu_q,
        ),
    )
    npu_proc = ctx.Process(
        target=_ov_worker,
        args=(
            str(model_path),
            str(tokenizer_path),
            str(inputs_path),
            "NPU",
            npu_batch,
            jobs,
            seq_len,
            str(cache_dir / "npu") if cache_dir else None,
            npu_ready,
            npu_start,
            npu_stop,
            npu_quit,
            npu_q,
        ),
    )
    phases: dict[str, Any] = {}
    try:
        r0 = sampler.sample_by_zone()
        time.sleep(min(16.0, phase_duration_s))
        r1 = sampler.sample_by_zone()
        phases["idle_baseline"] = {"rapl": summarize_phase_rapl(r0, r1)}

        cpu_proc.start()
        npu_proc.start()
        if not cpu_ready.wait(timeout=60):
            raise RuntimeError("CPU OpenVINO worker timed out during compilation")
        if not npu_ready.wait(timeout=60):
            raise RuntimeError("NPU OpenVINO worker timed out during compilation")

        if ollama_url:
            _ollama_generate_once(ollama_url, ollama_model, prompt, num_predict=16)

        schedule = [
            ("solo_cpu", phase_duration_s, True, False, False),
            ("solo_npu", phase_duration_s, False, False, True),
        ]
        if ollama_url:
            schedule.extend(
                [
                    ("solo_igpu_vulkan", phase_duration_s, False, True, False),
                    ("pair_npu_plus_igpu", phase_duration_s, False, True, True),
                    ("triad_cpu_plus_igpu_plus_npu", phase_duration_s + 5.0, True, True, True),
                ]
            )

        for name, dur, use_cpu, use_gpu, use_npu in schedule:
            time.sleep(cooldown_s)
            cpu_stop.clear()
            npu_stop.clear()
            gpu_stop = threading.Event()
            gpu_res: dict[str, Any] = {}
            gpu_thr: threading.Thread | None = None

            npu_busy_path = Path("/sys/class/accel/accel0/device/npu_busy_time_us")
            npu_busy_0 = _read_int(npu_busy_path)
            rapl_0 = sampler.sample_by_zone()
            if use_cpu:
                cpu_start.set()
            if use_npu:
                npu_start.set()
            if use_gpu and ollama_url:
                gpu_thr = threading.Thread(
                    target=_run_ollama_loop,
                    args=(ollama_url, ollama_model, prompt, 256, gpu_stop, gpu_res),
                    daemon=True,
                )
                gpu_thr.start()

            time.sleep(dur)
            if use_cpu:
                cpu_stop.set()
            if use_npu:
                npu_stop.set()
            if use_gpu:
                gpu_stop.set()
                if gpu_thr is not None:
                    gpu_thr.join(timeout=60)
            rapl_1 = sampler.sample_by_zone()
            npu_busy_1 = _read_int(npu_busy_path)

            phases[name] = {
                "rapl": summarize_phase_rapl(rapl_0, rapl_1),
                "npu_busy_delta_us": (
                    npu_busy_1 - npu_busy_0
                    if (npu_busy_0 is not None and npu_busy_1 is not None)
                    else None
                ),
                "cpu_result": cpu_q.get(timeout=30) if use_cpu else None,
                "npu_result": npu_q.get(timeout=30) if use_npu else None,
                "igpu_vulkan_result": gpu_res if use_gpu else None,
            }
    finally:
        cpu_stop.set()
        cpu_quit.set()
        npu_stop.set()
        npu_quit.set()
        for proc in (cpu_proc, npu_proc):
            if proc.is_alive():
                proc.join(timeout=10)
                if proc.is_alive():
                    proc.terminate()

    return {
        "meter_note": "On-package Intel RAPL pkg and psys counters (not external wall meter).",
        "phases": phases,
    }
