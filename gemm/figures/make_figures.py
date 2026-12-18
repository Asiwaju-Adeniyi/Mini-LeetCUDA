#!/usr/bin/env python3
"""Generate the gemm/figures/*.png plots from a bench_all.csv sweep.

Usage (any venv with matplotlib):
    .venv/bin/python gemm/figures/make_figures.py [path/to/bench_all.csv]

The Modal report CSV accumulates every run in the shared volume, so the
script filters by ``arch`` before taking medians:

  * ``sm_86`` rows  -> the Ampere SIMT ladder on A10 (three figures)
  * ``sm_90a`` rows -> the Hopper WGMMA + TMA track (two figures)

Hopper points use the latest run per (kernel, size), so a sweep split across
several runs and older kernel revisions do not get mixed. The Ampere ladder
still pools every ``sm_86`` row for its medians.

Defaults to the Oct 27 2026 A10 sweep.  Passing a newer report that contains
both A10 and H100a rows regenerates all five figures at once.

Adding a future Hopper kernel is a one-line change: append
``(kernel_id, label)`` to ``HOPPER_SERIES`` (and, optionally, a style entry).
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = (
    REPO_ROOT / "modal" / "reports" / "20261027T065855Z" / "bench_all.csv"
)
OUT_DIR = Path(__file__).resolve().parent

SIZES = [128, 256, 512, 1024, 2048, 4096]

AMPERE_SERIES = {
    "f32": [
        ("naive_f32", "naive (coalesced)"),
        ("shared_f32", "shared memory"),
        ("blocktiling_1d_f32", "blocktiling 1D (TM=8)"),
        ("blocktiling_2d_f32", "blocktiling 2D (8x8, float4)"),
        ("cublas_sgemm", "cuBLAS SGEMM"),
    ],
    "f16": [
        ("naive_f16", "naive (coalesced)"),
        ("shared_f16", "shared memory"),
        ("blocktiling_1d_f16", "blocktiling 1D (TM=8)"),
        ("blocktiling_2d_f16", "blocktiling 2D (8x8, float4)"),
        ("cublas_hgemm", "cuBLAS HGEMM (tensor cores)"),
    ],
}

HOPPER_SERIES = [
    ("wgmma_kernel1", "kernel1: TMA + WGMMA (64x64, 1 WG)"),
    ("wgmma_kernel2", "kernel2: TMA + WGMMA (128x128, 2 WG)"),
    ("wgmma_kernel3", "kernel3: TMA + WGMMA (128x128, warp spec)"),
    ("cublas_hgemm", "cuBLAS HGEMM"),
]

STYLE = {
    "naive (coalesced)": dict(color="tab:gray", marker="o"),
    "shared memory": dict(color="tab:purple", marker="s"),
    "blocktiling 1D (TM=8)": dict(color="tab:orange", marker="^"),
    "blocktiling 2D (8x8, float4)": dict(color="tab:blue", marker="v"),
    "cuBLAS SGEMM": dict(color="tab:green", ls="--", marker="*", lw=2),
    "cuBLAS HGEMM (tensor cores)": dict(
        color="tab:red", ls="--", marker="*", lw=2
    ),
    "kernel1: TMA + WGMMA (64x64, 1 WG)": dict(
        color="tab:blue", marker="o", lw=2
    ),
    "kernel2: TMA + WGMMA (128x128, 2 WG)": dict(
        color="tab:green", marker="s", lw=2
    ),
    "kernel3: TMA + WGMMA (128x128, warp spec)": dict(
        color="tab:orange", marker="^", lw=2
    ),
    "cuBLAS HGEMM": dict(color="tab:red", ls="--", marker="*", lw=2),
}

FIG_KWARGS = dict(figsize=(7.5, 4.5), dpi=150)


def load_medians(
    csv_path: Path, arch: str, *, newest_per_key: bool = False
) -> dict[tuple[str, int], float]:
    """Median GFLOP/s per (kernel, size) for one architecture.

    With ``newest_per_key`` only the latest run_id for each (kernel, size)
    contributes. Hopper sweeps are often split across several apps (one size
    per run), and the accumulated CSV also holds older kernel revisions;
    taking the latest run per point keeps those revisions from being mixed.
    """
    grouped: dict[tuple[str, int], list[float]] = {}
    newest: dict[tuple[str, int], str] = {}
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            if row.get("arch") != arch:
                continue
            key = (row["kernel"], int(row["size"]))
            run = row["run_id"]
            if newest_per_key:
                if run < newest.get(key, ""):
                    continue
                if run > newest.get(key, ""):
                    newest[key] = run
                    grouped[key] = []
            grouped.setdefault(key, []).append(float(row["gflops"]))
    return {k: statistics.median(v) for k, v in grouped.items()}


def _plot_series(ax, medians, series, *, log_y: bool) -> None:
    for kernel, label in series:
        ys = [medians.get((kernel, s)) for s in SIZES]
        if not any(y is not None for y in ys):
            continue
        style = STYLE.get(label, {})
        ax.plot(
            SIZES,
            ys,
            label=label,
            color=style.get("color"),
            marker=style.get("marker", "o"),
            ls=style.get("ls", "-"),
            lw=style.get("lw", 1.5),
        )
    ax.set_xscale("log", base=2)
    if log_y:
        ax.set_yscale("log")
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_xlabel("GEMM size  M = N = K")
    ax.grid(True, which="both", alpha=0.25)


def gflops_chart(medians, dtype: str, path: Path) -> None:
    fig, ax = plt.subplots(**FIG_KWARGS)
    _plot_series(ax, medians, AMPERE_SERIES[dtype], log_y=True)
    ax.set_ylabel("GFLOP/s (median of reps)")
    dtype_name = {
        "f32": "fp32",
        "f16": "fp16 storage, fp32 scalar accumulate",
    }[dtype]
    ref = "SGEMM" if dtype == "f32" else "HGEMM (tensor cores)"
    ax.set_title(
        f"Ampere SIMT ladder on NVIDIA A10 (sm_86), {dtype_name}\n"
        f"vs cuBLAS {ref}"
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def ratio_chart(medians, path: Path) -> None:
    fig, ax = plt.subplots(**FIG_KWARGS)
    for hand, ref, label, color in (
        (
            "blocktiling_2d_f32",
            "cublas_sgemm",
            "blocktiling 2D (f32) as % of cuBLAS SGEMM",
            "tab:blue",
        ),
        (
            "blocktiling_2d_f16",
            "cublas_hgemm",
            "blocktiling 2D (f16) as % of cuBLAS HGEMM",
            "tab:red",
        ),
    ):
        ratios = [
            100 * medians[(hand, s)] / medians[(ref, s)]
            for s in SIZES
            if (hand, s) in medians and (ref, s) in medians
        ]
        sizes = [
            s
            for s in SIZES
            if (hand, s) in medians and (ref, s) in medians
        ]
        ax.plot(sizes, ratios, marker="o", label=label, color=color)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_xlabel("GEMM size  M = N = K")
    ax.set_ylabel("% of cuBLAS")
    ax.set_ylim(0, 100)
    ax.set_title("Best Ampere SIMT kernel vs cuBLAS baseline (A10)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def hopper_gflops_chart(medians, path: Path) -> None:
    fig, ax = plt.subplots(**FIG_KWARGS)
    # The CSV stores GFLOP/s; the Hopper chart reads better in TFLOP/s.
    tflops = {key: value / 1000.0 for key, value in medians.items()}
    _plot_series(ax, tflops, HOPPER_SERIES, log_y=True)
    ax.set_ylabel("TFLOP/s (median of reps)")
    ax.set_title(
        "Hopper WGMMA + TMA on NVIDIA H100 (sm_90a)\n"
        "bf16 inputs, fp32 accumulate, bf16 output"
    )
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def hopper_ratio_chart(medians, path: Path) -> None:
    fig, ax = plt.subplots(**FIG_KWARGS)
    ref = "cublas_hgemm"
    for hand, label, color, marker in (
        ("wgmma_kernel1", "kernel1 (64x64, 1 WG)", "tab:blue", "o"),
        ("wgmma_kernel2", "kernel2 (128x128, 2 WG)", "tab:green", "s"),
        ("wgmma_kernel3", "kernel3 (128x128, warp spec)", "tab:orange", "^"),
    ):
        sizes = [
            s for s in SIZES if (hand, s) in medians and (ref, s) in medians
        ]
        if not sizes:
            continue
        ratios = [100 * medians[(hand, s)] / medians[(ref, s)] for s in sizes]
        ax.plot(sizes, ratios, marker=marker, color=color, lw=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES)
    ax.set_xticklabels(SIZES)
    ax.set_xlabel("GEMM size  M = N = K")
    ax.set_ylabel("% of cuBLAS HGEMM")
    ax.set_ylim(0, 200)
    ax.axhline(100, color="tab:red", ls="--", lw=1)
    ax.set_title("WGMMA + TMA kernels vs cuBLAS HGEMM on H100")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    ampere = load_medians(csv_path, "sm_86")
    hopper = load_medians(csv_path, "sm_90a", newest_per_key=True)

    written = []
    if ampere:
        gflops_chart(ampere, "f32", OUT_DIR / "f32_gflops_vs_size.png")
        gflops_chart(ampere, "f16", OUT_DIR / "f16_gflops_vs_size.png")
        ratio_chart(ampere, OUT_DIR / "blocktiling_2d_vs_cublas.png")
        written += [
            "f32_gflops_vs_size.png",
            "f16_gflops_vs_size.png",
            "blocktiling_2d_vs_cublas.png",
        ]
    if hopper:
        hopper_gflops_chart(hopper, OUT_DIR / "hopper_gflops_vs_size.png")
        hopper_ratio_chart(hopper, OUT_DIR / "hopper_vs_cublas.png")
        written += ["hopper_gflops_vs_size.png", "hopper_vs_cublas.png"]

    if not written:
        raise SystemExit(f"no sm_86 or sm_90a rows in {csv_path}")
    print(f"wrote {len(written)} figures -> {OUT_DIR}")
    for name in written:
        print(f"  {name}")


if __name__ == "__main__":
    main()
