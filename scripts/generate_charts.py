#!/usr/bin/env python3
"""Render publication-grade PNG charts directly from Boylenet Triad JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RECEIPTS = ROOT / "benchmarks" / "receipts"
CHARTS = ROOT / "charts"

PALETTE = {
    "cpu": "#2563EB",
    "npu": "#059669",
    "gpu": "#D97706",
    "pkg": "#1E293B",
    "psys": "#64748B",
    "bad": "#DC2626",
    "warn": "#EA580C",
    "muted": "#94A3B8",
    "bg": "#FFFFFF",
    "grid": "#E2E8F0",
    "ink": "#0F172A",
}


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PALETTE["bg"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=PALETTE["ink"], labelsize=9)


def make_triad_throughput_power(triad: dict) -> Path:
    order = [
        ("idle_baseline", "Idle"),
        ("solo_cpu", "Solo\nCPU"),
        ("solo_arc_vulkan", "Solo\nArc Vulkan"),
        ("solo_npu_3720", "Solo\nNPU 3720"),
        ("pair_npu_plus_arc_vulkan", "Pair\nNPU + Arc"),
        ("triad_cpu_plus_arc_vulkan_plus_npu", "Triad\nCPU+Arc+NPU"),
    ]
    labels = [lbl for _, lbl in order]
    x = np.arange(len(order))

    cpu_sent = [(triad["phases"][k]["cpu_result"] or {}).get("sent_per_s", 0.0) for k, _ in order]
    npu_sent = [(triad["phases"][k]["npu_result"] or {}).get("sent_per_s", 0.0) for k, _ in order]
    gpu_tok = [
        (triad["phases"][k]["arc_vulkan_result"] or {}).get("eval_tok_per_s_kernel", 0.0)
        for k, _ in order
    ]
    pkg_w = [triad["phases"][k]["rapl_power"]["pkg_w"] for k, _ in order]
    psys_w = [triad["phases"][k]["rapl_power"]["psys_w"] for k, _ in order]
    temps = [triad["phases"][k]["hw_summary"]["pkg_temp_c_mean"] for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg"])

    # Panel 1: Stacked embedding throughput + LLM tok/s annotations
    _style_ax(ax1)
    ax1.bar(x, cpu_sent, width=0.62, color=PALETTE["cpu"], label="CPU FP32 (b=6) sent/s", zorder=3)
    ax1.bar(
        x,
        npu_sent,
        width=0.62,
        bottom=cpu_sent,
        color=PALETTE["npu"],
        label="NPU 3720 FP32 (b=1) sent/s",
        zorder=3,
    )
    for i, (cs, ns, gt) in enumerate(zip(cpu_sent, npu_sent, gpu_tok, strict=True)):
        total = cs + ns
        if total > 0:
            ax1.text(
                x[i],
                total + 6,
                f"{total:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=PALETTE["ink"],
            )
        if gt > 0:
            y_pos = total + 26 if total > 0 else 18
            ax1.text(
                x[i],
                y_pos,
                f"+{gt:.2f}\ntok/s",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["gpu"],
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "fc": "#FFFBEB",
                    "ec": PALETTE["gpu"],
                    "lw": 0.7,
                },
            )
    ax1.set_xticks(x, labels)
    ax1.set_ylim(0, 315)
    ax1.set_ylabel("Embedding throughput (sentences/s)", fontsize=10, color=PALETTE["ink"])
    ax1.set_title(
        "Concurrent Throughput (MiniLM-L6-v2 FP32 + Qwen2.5-Coder 0.5B)", fontsize=10.5, pad=10
    )
    ax1.legend(loc="upper left", frameon=False, fontsize=8.5)

    # Panel 2: Intel RAPL pkg & psys watts (explicitly NOT wall meter)
    _style_ax(ax2)
    w = 0.36
    ax2.bar(
        x - w / 2,
        pkg_w,
        width=w,
        color=PALETTE["pkg"],
        label="Intel RAPL pkg (12s avg W)",
        zorder=3,
    )
    ax2.bar(
        x + w / 2,
        psys_w,
        width=w,
        color=PALETTE["psys"],
        label="Intel RAPL psys (12s avg W)",
        zorder=3,
    )
    for i, (pw, sw, tc) in enumerate(zip(pkg_w, psys_w, temps, strict=True)):
        ax2.text(
            x[i] - w / 2,
            pw + 2.2,
            f"{pw:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=PALETTE["pkg"],
        )
        ax2.text(
            x[i] + w / 2,
            sw + 2.2,
            f"{sw:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=PALETTE["psys"],
        )
        ax2.text(
            x[i],
            max(pw, sw) + 11.5,
            f"{tc:.1f}°C",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#475569",
        )
    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, 178)
    ax2.set_ylabel("Power (Watts, on-package Intel RAPL)", fontsize=10, color=PALETTE["ink"])
    ax2.set_title("Intel RAPL pkg & psys Power (NOT external wall meter)", fontsize=10.5, pad=10)
    ax2.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.4)

    fig.suptitle(
        "Arrow Lake-S (Core Ultra 5 235T) Triad Benchmark — Throughput & RAPL Power",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Source: benchmarks/receipts/arrow_lake_triad_benchmark.json | "
        "Aligned 12s on-package Intel RAPL pkg/psys averages (not external wall meter).",
        ha="center",
        fontsize=8,
        color="#64748B",
    )
    plt.tight_layout(rect=(0, 0.035, 1, 0.94))
    out = CHARTS / "triad_throughput_power.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_retention_and_additivity(triad: dict) -> Path:
    idle_pkg = triad["phases"]["idle_baseline"]["rapl_power"]["pkg_w"]
    solo_npu_pkg = triad["phases"]["solo_npu_3720"]["rapl_power"]["pkg_w"]
    solo_gpu_pkg = triad["phases"]["solo_arc_vulkan"]["rapl_power"]["pkg_w"]
    pair_pkg = triad["phases"]["pair_npu_plus_arc_vulkan"]["rapl_power"]["pkg_w"]
    solo_cpu_pkg = triad["phases"]["solo_cpu"]["rapl_power"]["pkg_w"]
    triad_pkg = triad["phases"]["triad_cpu_plus_arc_vulkan_plus_npu"]["rapl_power"]["pkg_w"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg"])

    # Left: Retention %
    _style_ax(ax1)
    pair_ret = triad["derived_comparisons"]["pair_npu_plus_arc_additivity"]
    triad_ret = triad["derived_comparisons"]["triad_interference_and_aggregate"]
    cats = [
        "NPU 3720\n(Pair)",
        "Arc Vulkan\n(Pair)",
        "CPU FP32\n(Triad)",
        "NPU 3720\n(Triad)",
        "Arc Vulkan\n(Triad)",
    ]
    vals = [
        pair_ret["npu_retention_pct"],
        pair_ret["arc_vulkan_decode_retention_pct"],
        triad_ret["cpu_retention_pct"],
        triad_ret["npu_retention_pct"],
        triad_ret["arc_vulkan_decode_retention_pct"],
    ]
    colors = [PALETTE["npu"], PALETTE["gpu"], PALETTE["cpu"], PALETTE["npu"], PALETTE["gpu"]]
    bars = ax1.bar(np.arange(len(cats)), vals, width=0.58, color=colors, zorder=3)
    ax1.axhline(
        100.0,
        color="#64748B",
        linestyle="--",
        linewidth=1.0,
        zorder=2,
        label="Solo baseline (100%)",
    )
    for b, v in zip(bars, vals, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 2.0,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["ink"],
            bbox={"boxstyle": "square,pad=0.1", "fc": PALETTE["bg"], "ec": "none", "alpha": 0.85},
        )
    ax1.set_xticks(np.arange(len(cats)), cats)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Throughput retained vs solo (%)", fontsize=10, color=PALETTE["ink"])
    ax1.set_title("Engine Retention: NPU+Arc Pair vs Full Triad", fontsize=10.5, pad=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Right: Incremental pkg W above idle
    _style_ax(ax2)
    d_npu = solo_npu_pkg - idle_pkg
    d_gpu = solo_gpu_pkg - idle_pkg
    d_pair_pred = d_npu + d_gpu
    d_pair_meas = pair_pkg - idle_pkg
    d_cpu = solo_cpu_pkg - idle_pkg
    d_triad = triad_pkg - idle_pkg

    inc_labels = [
        "Solo\nNPU",
        "Solo\nArc",
        "Pair\n(Summed)",
        "Pair\n(Measured)",
        "Solo\nCPU",
        "Full\nTriad",
    ]
    inc_vals = [d_npu, d_gpu, d_pair_pred, d_pair_meas, d_cpu, d_triad]
    inc_colors = [
        PALETTE["npu"],
        PALETTE["gpu"],
        "#CBD5E1",
        "#0F766E",
        PALETTE["cpu"],
        PALETTE["pkg"],
    ]
    bars2 = ax2.bar(np.arange(len(inc_labels)), inc_vals, width=0.58, color=inc_colors, zorder=3)
    for b, v in zip(bars2, inc_vals, strict=True):
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 1.4,
            f"+{v:.2f}W",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    ax2.set_xticks(np.arange(len(inc_labels)), inc_labels)
    ax2.set_ylim(0, 76)
    ax2.set_ylabel(
        f"Incremental RAPL pkg W above {idle_pkg:.2f}W idle", fontsize=10, color=PALETTE["ink"]
    )
    ax2.set_title("Incremental Intel RAPL pkg Power Additivity", fontsize=10.5, pad=10)

    fig.suptitle(
        "Triad Contention & Power Additivity (NPU+Arc Orthogonal; Triad PL1/PL2-Capped)",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Source: benchmarks/receipts/arrow_lake_triad_benchmark.json | "
        "Intel RAPL pkg domain delta vs idle baseline (not external wall meter).",
        ha="center",
        fontsize=8,
        color="#64748B",
    )
    plt.tight_layout(rect=(0, 0.035, 1, 0.94))
    out = CHARTS / "triad_retention_and_additivity.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_correctness_and_f16_overflow(npu: dict, triage: dict) -> Path:
    cells = {c["tag"]: c for c in npu["cells"]}
    selected = [
        ("CPU\nFP32 b=6", cells["cpu_fp32_b6"]["cos_min"], PALETTE["cpu"], False),
        ("GPU\nFP32 b=6", cells["gpu_fp32_b6"]["cos_min"], PALETTE["gpu"], False),
        ("NPU\nFP32 b=1", cells["npu_default_fp32_b1"]["cos_min"], PALETTE["npu"], False),
        ("NPU Async\nFP32 b=1×4", npu["npu_concurrent_b1_test"]["cos_min"], PALETTE["npu"], False),
        ("NPU\nFP32 b=2", cells["npu_default_fp32_b2"]["cos_min"], PALETTE["bad"], False),
        ("NPU\nFP32 b=6", cells["npu_default_fp32_b6"]["cos_min"], PALETTE["bad"], False),
        ("NPU\nQDQ b=1", cells["npu_default_quant_b1"]["cos_min"], PALETTE["bad"], False),
        ("GPU QDQ\nb=1 (f16)", 0.0, PALETTE["bad"], True),
        (
            "GPU QDQ\nb=1 (f32)",
            triage["config_matrix_b1"]["gpu_quant_hint_f32"]["cos_vs_cpu_fp32_pooled"],
            PALETTE["warn"],
            False,
        ),
        ("CPU QDQ\nb=1 (f16)", 0.0, PALETTE["bad"], True),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    fig.patch.set_facecolor(PALETTE["bg"])

    _style_ax(ax1)
    xs = np.arange(len(selected))
    for i, (_, val, color, is_nan) in enumerate(selected):
        if is_nan:
            ax1.bar(
                i,
                0.14,
                width=0.62,
                color="#FEE2E2",
                edgecolor=PALETTE["bad"],
                hatch="///",
                linewidth=1.1,
                zorder=3,
            )
            ax1.text(
                i,
                0.17,
                "100%\nNaN",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=PALETTE["bad"],
            )
        else:
            ax1.bar(i, val, width=0.62, color=color, zorder=3)
            ax1.text(
                i,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=PALETTE["ink"],
            )
    ax1.axhline(
        0.99, color="#0F172A", linestyle="--", linewidth=1.0, zorder=4, label="Gate: cos >= 0.99"
    )
    ax1.set_xticks(xs, [s[0] for s in selected], fontsize=7.8)
    ax1.set_ylim(0, 1.14)
    ax1.set_ylabel("Minimum cosine similarity vs CPU FP32", fontsize=10, color=PALETTE["ink"])
    ax1.set_title("OpenVINO 2026.4.1 Correctness Matrix (all-MiniLM-L6-v2)", fontsize=10.5, pad=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=8.5)

    # Right panel: MatMul_quant int32 accumulator range vs IEEE FP16 max +-65504
    _style_ax(ax2)
    trace = triage["layer4_and_layer5_overflow_trace_b1"]
    l_labels = [
        "layer.4/dense\nMatMul_quant\n(CPU f32 ref)",
        "layer.5/dense\nMatMul_quant\n(CPU f32 ref)",
    ]
    mins = [
        trace["layer4_dense_mm_q"]["cpu_f32"]["min"],
        trace["layer5_dense_mm_q"]["cpu_f32"]["min"],
    ]
    maxs = [
        trace["layer4_dense_mm_q"]["cpu_f32"]["max"],
        trace["layer5_dense_mm_q"]["cpu_f32"]["max"],
    ]
    pos = np.arange(len(l_labels))
    for i, (lo, hi) in enumerate(zip(mins, maxs, strict=True)):
        ax2.bar(
            i,
            hi - lo,
            bottom=lo,
            width=0.45,
            color="#FDE68A",
            edgecolor=PALETTE["warn"],
            linewidth=1.4,
            zorder=3,
        )
        ax2.text(
            i,
            hi + 10000,
            f"+{hi / 1000:.1f}k",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax2.text(
            i,
            lo - 12000,
            f"{lo / 1000:.1f}k",
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink"],
        )
    ax2.axhline(
        65504,
        color=PALETTE["bad"],
        linestyle="--",
        linewidth=1.3,
        zorder=4,
        label="IEEE FP16 limit (±65,504)",
    )
    ax2.axhline(-65504, color=PALETTE["bad"], linestyle="--", linewidth=1.3, zorder=4)
    ax2.axhline(0, color="#64748B", linewidth=0.7, zorder=2)
    ax2.set_xticks(pos, l_labels, fontsize=9)
    ax2.set_ylim(-215000, 290000)
    ax2.set_ylabel(
        "Valid int32 accumulator value (before scale)", fontsize=9.8, color=PALETTE["ink"]
    )
    ax2.set_title("QDQ f16 NaN Root Cause: int32 → f16 Overflow", fontsize=10.5, pad=10)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig.suptitle(
        "Correctness Guardrails: openvino#40411 (NPU) & "
        "MatMulInteger int32→f16 Overflow (GPU/CPU f16)",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Sources: benchmarks/receipts/arrow_lake_npu_40411.json & arc_f16_nan_triage.json | "
        "NaN bars indicate 100% NaN outputs (98,304/98,304 at b=1).",
        ha="center",
        fontsize=8,
        color="#64748B",
    )
    plt.tight_layout(rect=(0, 0.035, 1, 0.94))
    out = CHARTS / "npu_40411_and_f16_matrix.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def make_3node_scaling(triad3: dict) -> Path:
    summary = triad3["summary"]
    s1 = summary["single_node_triad_mean_across_abc"]
    trials = triad3["counterbalanced_trials"]
    t_keys = ("trial_1", "trial_2", "trial_3")
    labels = [
        "1-Node\nMean\n(A/B/C)",
        "3-Node\nTrial 1\n(1→3)",
        "3-Node\nTrial 2\n(3→1)",
        "3-Node\nTrial 3\n(1→3)",
    ]
    x = np.arange(len(labels))

    cpu_vals = [
        round(
            float(
                np.mean(
                    [
                        trials[k]["single_node"]["sum_cpu_win_sent_per_s"]
                        for k in t_keys
                    ]
                )
            ),
            2,
        )
    ] + [trials[k]["three_node_sync"]["sum_cpu_win_sent_per_s"] for k in t_keys]
    npu_vals = [
        round(
            float(
                np.mean(
                    [
                        trials[k]["single_node"]["sum_npu_win_sent_per_s"]
                        for k in t_keys
                    ]
                )
            ),
            2,
        )
    ] + [trials[k]["three_node_sync"]["sum_npu_win_sent_per_s"] for k in t_keys]
    llm_vals = [s1["llm_win_tok_per_s"]] + [
        trials[k]["three_node_sync"]["sum_llm_win_tok_per_s"] for k in t_keys
    ]
    pkg_vals = [s1["rapl_pkg_w"]] + [
        trials[k]["three_node_sync"]["combined_rapl_pkg_w"] for k in t_keys
    ]
    psys_vals = [s1["rapl_psys_w"]] + [
        trials[k]["three_node_sync"]["combined_rapl_psys_w"] for k in t_keys
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor(PALETTE["bg"])

    _style_ax(ax1)
    ax1.bar(x, cpu_vals, width=0.58, color=PALETTE["cpu"], label="CPU FP32 (b=6) sent/s", zorder=3)
    ax1.bar(
        x,
        npu_vals,
        width=0.58,
        bottom=cpu_vals,
        color=PALETTE["npu"],
        label="NPU 3720 FP32 (b=1) sent/s",
        zorder=3,
    )
    ax1.axhline(
        3.0 * s1["embed_win_sent_per_s"],
        color="#64748B",
        linestyle="--",
        linewidth=1.0,
        zorder=2,
        label=f"Ideal 3× ({3.0 * s1['embed_win_sent_per_s']:.1f} sent/s)",
    )
    for i, (cv, nv, lv) in enumerate(zip(cpu_vals, npu_vals, llm_vals, strict=True)):
        tot = cv + nv
        ax1.text(
            x[i],
            tot + 16,
            f"{tot:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["ink"],
            zorder=5,
            bbox={"boxstyle": "square,pad=0.14", "fc": PALETTE["bg"], "ec": "none", "alpha": 0.92},
        )
        ax1.text(
            x[i],
            tot + 76,
            f"+{lv:.2f}\ntok/s",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["gpu"],
            zorder=5,
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFBEB", "ec": PALETTE["gpu"], "lw": 0.7},
        )
    ax1.set_xticks(x, labels)
    peak_embed = max(
        3.0 * s1["embed_win_sent_per_s"],
        max(c + n for c, n in zip(cpu_vals, npu_vals, strict=True)),
    )
    ax1.set_ylim(0, peak_embed * 1.44)
    ax1.set_ylabel(
        "Synchronized common-window throughput (sent/s)", fontsize=9.8, color=PALETTE["ink"]
    )
    eff = summary["scaling_vs_same_session_1node_mean"]["embed_efficiency_pct_of_3x"]
    ax1.set_title(f"3-Node Sync Throughput ({eff:.1f}% of 3× Scaling)", fontsize=10.5, pad=10)
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=8.0)

    _style_ax(ax2)
    w = 0.35
    ax2.bar(
        x - w / 2,
        pkg_vals,
        width=w,
        color=PALETTE["pkg"],
        label="Combined Intel RAPL pkg (W)",
        zorder=3,
    )
    ax2.bar(
        x + w / 2,
        psys_vals,
        width=w,
        color=PALETTE["psys"],
        label="Combined Intel RAPL psys (W)",
        zorder=3,
    )
    for i, (pw, sw) in enumerate(zip(pkg_vals, psys_vals, strict=True)):
        ax2.text(
            x[i] - w / 2,
            pw + 5,
            f"{pw:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=PALETTE["pkg"],
        )
        ax2.text(
            x[i] + w / 2,
            sw + 5,
            f"{sw:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=PALETTE["psys"],
        )
    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, max(psys_vals) * 1.24)
    ax2.set_ylabel(
        "Combined power (Watts, on-package Intel RAPL)", fontsize=9.8, color=PALETTE["ink"]
    )
    ax2.set_title(
        "1-Node Mean vs 3-Node Intel RAPL pkg & psys (NOT wall meter)", fontsize=10.2, pad=10
    )
    ax2.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig.suptitle(
        "3-Node Concurrent Arrow Lake-S Triad Scaling (NTP-Aligned Common Window)",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Source: benchmarks/receipts/triad_3node_scaling.json | "
        "3 counterbalanced trials; on-package Intel RAPL pkg/psys (not external wall meter).",
        ha="center",
        fontsize=8,
        color="#64748B",
    )
    plt.tight_layout(rect=(0, 0.035, 1, 0.94))
    out = CHARTS / "triad_3node_scaling.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    CHARTS.mkdir(parents=True, exist_ok=True)
    triad = json.loads((RECEIPTS / "arrow_lake_triad_benchmark.json").read_text(encoding="utf-8"))
    npu = json.loads((RECEIPTS / "arrow_lake_npu_40411.json").read_text(encoding="utf-8"))
    triage = json.loads((RECEIPTS / "arc_f16_nan_triage.json").read_text(encoding="utf-8"))

    paths = [
        make_triad_throughput_power(triad),
        make_retention_and_additivity(triad),
        make_correctness_and_f16_overflow(npu, triage),
    ]
    triad3_path = RECEIPTS / "triad_3node_scaling.json"
    if triad3_path.is_file():
        triad3 = json.loads(triad3_path.read_text(encoding="utf-8"))
        paths.append(make_3node_scaling(triad3))
    for p in paths:
        print(f"WROTE {p.relative_to(ROOT)} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
