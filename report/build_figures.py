"""Build every data chart in the Phase 1 report from the committed benchmark records.

Run from the repository root with any Python that has matplotlib and numpy:

    python report/build_figures.py

Each chart is written to report/figures/ as SVG (for the HTML report) and PNG
(for the slides). report/figures/sources.json lists the records behind each chart.
Two charts use numbers that only exist in scratch runs or stage profiles; their
captions and sources say so (compile-mode sweep, stage breakdown).
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from compare_paired import mcnemar_exact, outcomes  # noqa: E402
from style import (  # noqa: E402
    BG, FIGURES, GOLD, GREEN, GREY, INK, MLX, MLX_LIGHT, MUTED, PANEL, PLUM, RESULTS, ROOT, RTX, RTX_DARK, RULE,
    use_style,
)

P1 = RESULTS / "phase1"
P0 = RESULTS / "phase0"
SOURCES: dict[str, list[str]] = {}


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def record(name: str, which: str = "newest") -> Path:
    files = sorted(P1.glob(f"{name}-*.json"))
    files = [f for f in files if f.name[len(name) + 1 : len(name) + 2].isdigit()]
    if not files:
        raise SystemExit(f"no record for {name}")
    return files[-1] if which == "newest" else files[0]


def load(p: Path) -> dict:
    return json.loads(p.read_text())


@dataclass
class Point:
    key: str
    label: str
    machine: str  # rtx, mlx, mps
    variant: str
    which: str = "newest"
    eval_path: Path = field(init=False)
    chunk_path: Path = field(init=False)

    def __post_init__(self) -> None:
        self.eval_path = record(f"smolvla_libero_eval_{self.variant}", self.which)
        self.chunk_path = record(f"smolvla_chunk_latency_{self.variant}", self.which)
        self.ev = load(self.eval_path)
        self.ch = load(self.chunk_path)
        m = self.ev["metrics"]
        self.success = 100 * m["success_rate"]
        self.ci = m["success_ci95_pct"]
        self.successes = self.ev["task"]["successes"]
        self.p50 = self.ev["latency_ms"]["p50"]
        self.p99 = self.ev["latency_ms"]["p99"]
        self.samples = np.array(self.ev["latency_ms_samples"])
        self.micro_p50 = self.ch["latency_ms"]["p50"]
        self.by_suite = m["success_rate_by_suite"]
        self.inferences = m["chunk_inferences"]
        self.steps = m["denoise_steps"]
        self.n_act = m.get("n_action_steps") or 50
        cm = self.ch["metrics"]
        if self.machine == "rtx":
            mem = cm["torch_max_memory_allocated_mib"]
            trt = cm.get("trt_vision")
            if trt:
                mem += trt["engine_mib"] + trt["activation_mib"]
            self.mem, self.mem_kind = mem, "peak"
        elif self.machine == "mlx":
            self.mem, self.mem_kind = cm["mlx_peak_memory_mib"], "peak"
        else:
            self.mem, self.mem_kind = m["torch_mps_current_memory_allocated_mib"], "current"

    def files(self) -> list[str]:
        return [rel(self.eval_path), rel(self.chunk_path)]


WC = "native_num_steps3_n_action_steps25"
PTS = {
    p.key: p
    for p in [
        Point("base", "Baseline: BF16, 10 steps, 50 actions", "rtx", "native"),
        Point("fp16", "FP16", "rtx", "fp16"),
        Point("tf32", "TF32", "rtx", "tf32"),
        Point("fp32", "FP32", "rtx", "fp32"),
        Point("s5", "5 denoising steps", "rtx", "native_num_steps5"),
        Point("s3", "3 denoising steps", "rtx", "native_num_steps3"),
        Point("s2", "2 denoising steps", "rtx", "native_num_steps2"),
        Point("a25", "3 steps + 25 actions", "rtx", WC),
        Point("a10", "3 steps + 10 actions", "rtx", "native_num_steps3_n_action_steps10"),
        Point("comp", "+ torch.compile (working config)", "rtx", f"{WC}_compile_reduce_overhead"),
        Point("w8a8", "+ W8A8 INT8", "rtx", f"{WC}_w8a8_compile_reduce_overhead"),
        Point("trt", "+ TensorRT INT8 vision", "rtx", f"{WC}_trt_vision_int8_compile_reduce_overhead"),
        Point("trtfc2", "+ TensorRT INT8 (fc2 BF16)", "rtx", f"{WC}_trt_vision_int8_fc2_bf16_compile_reduce_overhead"),
        Point("trtbf16", "+ TensorRT BF16 vision", "rtx", f"{WC}_trt_vision_bf16_compile_reduce_overhead"),
        Point("mps", "PyTorch MPS baseline", "mps", "mps_native"),
        Point("mlx_eager", "MLX eager", "mlx", "mlx_native", "oldest"),
        Point("mlx", "MLX compiled, 10 steps", "mlx", "mlx_native"),
        Point("mlx_s5", "MLX 5 steps", "mlx", "mlx_native_num_steps5"),
        Point("mlx_s3", "MLX 3 steps", "mlx", "mlx_native_num_steps3"),
        Point("mlx_a25_10", "MLX 10 steps + 25 actions", "mlx", "mlx_native_n_action_steps25"),
        Point("mlx_a25", "MLX 3 steps + 25 actions", "mlx", "mlx_native_num_steps3_n_action_steps25"),
        Point("mlx_a10", "MLX 3 steps + 10 actions", "mlx", "mlx_native_num_steps3_n_action_steps10"),
    ]
}


# Point key -> variant in the smolvla_action_drift record (D-038).
DRIFT_VARIANT = {"comp": "native_compile", "trtbf16": "trt_vision_bf16_compile", "trtfc2": "trt_vision_int8_fc2_bf16_compile",
                 "trt": "trt_vision_int8_compile", "w8a8": "w8a8_compile"}
DRIFT_PATH = record("smolvla_action_drift")
DRIFT = load(DRIFT_PATH)["metrics"]["variants"]


def save(fig, name: str, sources: list[str]) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight", pad_inches=0.15)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    SOURCES[name] = sorted(set(sources))
    print(f"wrote {name}")


def note(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8.5, color=MUTED, ha="left", va="top", wrap=True)


def pts(*keys: str) -> list[Point]:
    return [PTS[k] for k in keys]


def files_of(*keys: str) -> list[str]:
    return [f for k in keys for f in PTS[k].files()]


# --------------------------------------------------------------------------------------------
def fig_hardware() -> None:
    names = ["fp32", "tf32", "fp16", "bf16"]
    recs = {n: next(P0.glob(f"torch_matmul_{n}-*.json")) for n in names}
    tf = [load(recs[n])["metrics"]["tflops_p50"] for n in names]
    trt_p = next(P0.glob("tensorrt_mlp_fp16-*.json"))
    sax_p = next(P0.glob("cuda_saxpy-*.json"))
    trt_tf = load(trt_p)["metrics"]["tflops_p50"]
    bw = load(sax_p)["metrics"]["effective_bandwidth_gbps_p50"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
    labels = ["FP32", "TF32", "FP16", "BF16", "TensorRT\nFP16 MLP"]
    vals = tf + [trt_tf]
    colors = [GREY, GREY, RTX, RTX_DARK, GOLD]
    bars = a.bar(labels, vals, color=colors, width=0.62)
    for r, v in zip(bars, vals):
        a.text(r.get_x() + r.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", color=INK, fontsize=10)
    a.set_ylabel("TFLOPS (p50)")
    a.set_title("A. Dense GEMM throughput, 4096³ (60 W board cap)")
    a.set_ylim(0, 27)
    a.grid(axis="x", visible=False)

    b.bar(["Measured\nSAXPY", "Theoretical\n96-bit @ 16 Gbps"], [bw, 192], color=[RTX, GREY], width=0.6)
    b.text(0, bw + 4, f"{bw:.0f} GB/s\n({bw / 192:.0%})", ha="center", fontsize=10)
    b.text(1, 196, "192 GB/s", ha="center", fontsize=10)
    b.set_ylim(0, 235)
    b.set_title("B. Memory bandwidth")
    b.set_ylabel("GB/s")
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    note(fig, "Phase 0 smoke records. Every heavy GEMM hit the 60 W power cap (sw_power_cap), so throughput is power-limited.")
    save(fig, "hardware", [rel(p) for p in [*recs.values(), trt_p, sax_p]])


def fig_precision() -> None:
    ps = pts("base", "fp16", "tf32", "fp32")
    labels = ["native\n(BF16 + FP32 proj.)", "fp16", "tf32", "fp32"]
    colors = [RTX, GOLD, GREY, MUTED]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    x = np.arange(len(ps))
    a = axs[0]
    a.bar(x, [p.p50 for p in ps], color=colors, width=0.6)
    a.errorbar(x, [p.p50 for p in ps], yerr=[[0] * 4, [p.p99 - p.p50 for p in ps]], fmt="none", ecolor=INK, capsize=4, lw=1)
    for i, p in enumerate(ps):
        a.text(i, p.p50 / 2, f"{p.p50:.0f}", ha="center", color="white", fontweight="bold")
    a.set_title("A. In-loop p50 (whisker: p99)")
    a.set_ylabel("ms")
    a.set_xticks(x, labels, fontsize=8.5)
    a.grid(axis="x", visible=False)
    a = axs[1]
    a.bar(x, [p.mem for p in ps], color=colors, width=0.6)
    for i, p in enumerate(ps):
        a.text(i, p.mem + 30, f"{p.mem:.0f}", ha="center")
    a.set_title("B. Peak GPU memory")
    a.set_ylabel("MiB")
    a.set_ylim(0, 2100)
    a.set_xticks(x, labels, fontsize=8.5)
    a.grid(axis="x", visible=False)
    a = axs[2]
    for i, p in enumerate(ps):
        a.errorbar(i, p.success, yerr=[[p.success - p.ci[0]], [p.ci[1] - p.success]], fmt="o", color=colors[i], ms=8, capsize=4, lw=1.5)
        a.text(i + 0.12, p.success, f"{p.success:.1f}%", va="center", fontsize=9)
    a.set_title("C. LIBERO success (95% interval)")
    a.set_ylabel("% of 400 episodes")
    a.set_ylim(50, 75)
    a.set_xlim(-0.5, 3.7)
    a.set_xticks(x, labels, fontsize=8.5)
    fig.tight_layout()
    save(fig, "precision", files_of("base", "fp16", "tf32", "fp32"))


def fig_steps() -> None:
    rtx = pts("s2", "s3", "s5", "base")
    mlx = pts("mlx_s3", "mlx_s5", "mlx")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.4, 1]})
    for ps, color, name in [(rtx, RTX, "RTX 4050 (CUDA, eager)"), (mlx, MLX, "M4 Pro (MLX, compiled)")]:
        s = np.array([p.steps for p in ps])
        y = np.array([p.p50 for p in ps])
        k, c = np.polyfit(s, y, 1)
        xs = np.linspace(0, 10.5, 50)
        a.plot(xs, c + k * xs, color=color, lw=1.2, ls="--", alpha=0.8)
        a.scatter(s, y, color=color, s=55, zorder=3, label=f"{name}: {c:.0f} ms + {k:.1f} ms/step")
        for si, yi in zip(s, y):
            a.annotate(f"{yi:.1f}", (si, yi), textcoords="offset points", xytext=(6, -12 if color == RTX else 6), fontsize=8.5, color=color)
    a.axhspan(0, 41, xmax=0.05, color=RTX, alpha=0.12)
    a.set_xlabel("Flow-matching (denoising) steps per chunk")
    a.set_ylabel("In-loop p50 per chunk (ms)")
    a.set_title("A. Latency is linear in the step count")
    a.set_xlim(0, 10.6)
    a.set_ylim(0, 175)
    a.legend(loc="upper left")
    a.annotate("fixed cost per chunk:\nvision tower + VLM prefix", xy=(0.1, 41), xytext=(5.6, 18), fontsize=8.5, color=MUTED,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    for ps, color, off in [(rtx, RTX, -0.12), (mlx, MLX, 0.12)]:
        for p in ps:
            b.errorbar(p.steps + off, p.success, yerr=[[p.success - p.ci[0]], [p.ci[1] - p.success]], fmt="o", color=color, ms=7, capsize=3, lw=1.2)
    b.set_xticks([2, 3, 5, 10])
    b.set_ylim(50, 80)
    b.set_xlabel("Denoising steps")
    b.set_ylabel("Success, % of 400 episodes")
    b.set_title("B. Success does not move (paired p ≥ 0.52)")
    fig.tight_layout()
    save(fig, "steps", files_of("s2", "s3", "s5", "base", "mlx_s3", "mlx_s5", "mlx"))


def fig_action_steps() -> None:
    rtx = pts("s3", "a25", "a10")
    mlx = [PTS["mlx_s3"], PTS["mlx_a25"], PTS["mlx_a10"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    xs = [50, 25, 10]
    for ps, color, name, off in [(rtx, RTX, "RTX 4050", -0.6), (mlx, MLX, "M4 Pro (MLX)", 0.6)]:
        y = [p.success for p in ps]
        a.plot([x + off for x in xs], y, color=color, lw=1.4, alpha=0.6)
        for x, p in zip(xs, ps):
            a.errorbar(x + off, p.success, yerr=[[p.success - p.ci[0]], [p.ci[1] - p.success]], fmt="o", color=color, ms=8, capsize=3, lw=1.2)
            a.annotate(f"{p.success:.1f}%", (x + off, p.success), textcoords="offset points", xytext=(-8, 6) if color == MLX else (8, -8), ha="right" if color == MLX else "left", fontsize=9, color=color)
        a.plot([], [], "o", color=color, label=name)
    a.set_xlim(54, 4)
    a.set_xticks(xs, ["50\n(open loop)", "25", "10"])
    a.set_xlabel("Actions executed before re-planning (of 50 predicted)")
    a.set_ylabel("Success, % of 400 episodes")
    a.set_ylim(55, 88)
    a.set_title("A. Re-planning more often lifts success by 14–18 points")
    a.legend(loc="lower right")
    a.text(37.5, 84.5, "50→25: p = 1.7e-08 (RTX), 3.1e-04 (MLX)\n25→10: p = 0.064 (RTX), 0.0011 (MLX)", fontsize=8.5, color=MUTED, ha="center")

    w = 3.2
    for i, (x, p, q) in enumerate(zip(xs, rtx, mlx)):
        b.bar(x + w / 2, p.inferences, width=w, color=RTX)
        b.bar(x - w / 2, q.inferences, width=w, color=MLX)
        b.text(x, max(p.inferences, q.inferences) + 180, f"{p.p50:.0f} / {q.p50:.0f} ms", ha="center", fontsize=8.5, color=MUTED)
    b.invert_xaxis()
    b.set_xticks(xs, ["50", "25", "10"])
    b.set_xlabel("Actions executed per chunk")
    b.set_ylabel("Chunk inferences per 400 episodes")
    b.set_title("B. Cost: more inferences, same per-chunk latency")
    b.set_ylim(0, 9200)
    b.grid(axis="x", visible=False)
    b.legend(handles=[Patch(color=RTX, label="RTX"), Patch(color=MLX, label="MLX")], loc="upper left")
    b.text(0.98, 0.96, "labels: in-loop p50 RTX / MLX", transform=b.transAxes, ha="right", va="top", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "action_steps", files_of("s3", "a25", "a10", "mlx_s3", "mlx_a25", "mlx_a10"))


def fig_compile_modes() -> None:
    # Scratch latency-only sweep (results/tmp/dev, gitignored); values from docs/progress.md, 2026-11-30.
    modes = ["eager", "default", "reduce-overhead", "max-autotune\n-no-cudagraphs", "max-autotune"]
    micro = [63.0, 41.4, 40.0, 41.7, 41.0]
    inloop = [67.5, 44.1, 42.9, 44.1, 43.1]
    cold = [None, 50, 46, 96, 67]
    fig, a = plt.subplots(figsize=(10, 3.5))
    y = np.arange(len(modes))[::-1]
    colors = [GREY, MLX_LIGHT, RTX, MLX_LIGHT, MLX_LIGHT]
    a.barh(y + 0.18, micro, height=0.34, color=colors, label="microbenchmark p50")
    a.barh(y - 0.18, inloop, height=0.34, color=colors, alpha=0.45, label="in-loop p50 (3 short episodes)")
    for yi, m, il, c in zip(y, micro, inloop, cold):
        a.text(m + 0.8, yi + 0.18, f"{m:.1f} ms", va="center", fontsize=9)
        a.text(il + 0.8, yi - 0.18, f"{il:.1f}" + (f"   · cold compile ≈{c} s" if c else ""), va="center", fontsize=8.5, color=MUTED)
    a.set_yticks(y, modes)
    a.set_xlim(0, 95)
    a.set_xlabel("ms per chunk (3 steps, 25 actions)")
    a.set_title("torch.compile modes: all within 1.5 ms; CUDA graphs save ≈1 ms")
    a.legend(loc="lower right")
    a.grid(axis="y", visible=False)
    fig.tight_layout()
    note(fig, "Scratch latency-only sweep (results/tmp/dev, not committed); numbers as recorded in docs/progress.md, 2026-11-30.")
    save(fig, "compile_modes", ["docs/progress.md (2026-11-30, Phase 1 optimization 5)"])


def fig_breakdown() -> None:
    # Stage estimates from the profiles in D-032 (eager) and D-035 / progress 2026-11-30 (compiled).
    rows = [
        ("Eager BF16, 3 steps", [25.0, 9.8, 27.3], 63.0),
        ("torch.compile, 3 steps\n(working config)", [24.0, 7.0, 8.1], PTS["comp"].micro_p50),
        ("compile + TensorRT\nINT8 vision tower", [13.0, 7.0, 8.1], PTS["trt"].micro_p50),
    ]
    stages = ["Vision tower + connector (2 images)", "VLM prefix (177 tokens, KV cache)", "Action expert (3 denoising steps)"]
    colors = [RTX, GOLD, MLX]
    fig, a = plt.subplots(figsize=(10, 3.3))
    y = np.arange(len(rows))[::-1]
    for yi, (name, parts, meas) in zip(y, rows):
        left = 0
        for part, c in zip(parts, colors):
            a.barh(yi, part, left=left, color=c, height=0.55)
            if part > 4:
                a.text(left + part / 2, yi, f"{part:.0f}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
            left += part
        a.plot(meas, yi, marker="|", color=INK, ms=26, mew=2)
        a.text(meas + 1, yi + 0.3, f"measured {meas:.1f} ms", fontsize=8.5, color=INK)
    a.set_yticks(y, [r[0] for r in rows])
    a.set_xlabel("ms per chunk (microbenchmark)")
    a.set_xlim(0, 75)
    a.set_title("Where a chunk's time goes")
    a.legend(handles=[Patch(color=c, label=s) for c, s in zip(colors, stages)], loc="lower right", fontsize=8.5)
    a.grid(axis="y", visible=False)
    fig.tight_layout()
    note(fig, "Stage times are estimates from GPU profiles with synthetic inputs of the real shapes (D-032, D-035); bars do not sum exactly to the measured total. "
              "Eager total: latency-only run in the same session as the profile (the full 400-episode run measured 70.1 ms on a hotter GPU).")
    save(fig, "breakdown", files_of("a25", "comp", "trt") + ["docs/decisions.md (D-032, D-035)"])


def fig_roofline() -> None:
    bf16 = load(next(P0.glob("torch_matmul_bf16-*.json")))["metrics"]["tflops_p50"]
    fp32 = load(next(P0.glob("torch_matmul_fp32-*.json")))["metrics"]["tflops_p50"]
    bw = load(next(P0.glob("cuda_saxpy-*.json")))["metrics"]["effective_bandwidth_gbps_p50"]

    def ai(t, din, dout):  # FLOP per byte of one BF16 linear: weights + input + output traffic
        return t * din * dout / (din * dout + t * din + t * dout)

    fig, a = plt.subplots(figsize=(10, 4.6))
    x = np.logspace(0, 4, 200)
    a.plot(x, np.minimum(bf16, x * bw / 1000), color=RTX_DARK, lw=2.2, label=f"BF16 tensor-core roof ({bf16:.1f} TFLOPS measured)")
    a.plot(x, np.minimum(fp32, x * bw / 1000), color=GREY, lw=1.5, ls="--", label=f"FP32 roof ({fp32:.1f} TFLOPS)")
    ridge = bf16 * 1000 / bw
    a.axvline(ridge, color=RULE, lw=1)
    a.text(ridge * 1.05, 0.12, f"ridge ≈ {ridge:.0f} FLOP/B", fontsize=8.5, color=MUTED)
    stages = [
        ("Action expert, 50 tokens", ai(50, 720, 2048), MLX, "W8A8 GEMM 0.91×", (40, -48)),
        ("VLM prefix, 177 tokens", ai(177, 960, 2560), GOLD, "W8A8 GEMM 1.33–1.39×", (-70, 34)),
        ("Vision tower, 1024 tokens", ai(1024, 768, 3072), RTX, "W8A8 GEMM 1.77–1.84×", (40, 34)),
    ]
    for name, i, c, w8, off in stages:
        roof = min(bf16, i * bw / 1000)
        a.scatter([i], [roof], s=90, color=c, zorder=4, edgecolor=INK, lw=0.6)
        a.annotate(f"{name}\nintensity ≈ {i:.0f} FLOP/B\n{w8}", (i, roof), textcoords="offset points", xytext=off, fontsize=8.5,
                   ha="center", color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a.scatter([ai(1024, 768, 3072)], [18.6], marker="*", s=220, color=RTX_DARK, zorder=5, edgecolor=INK, lw=0.6)
    a.annotate("Vision tower measured: 18.6 TFLOPS (TensorRT BF16),\n17.7 TFLOPS (torch.compile) = 79–83% of the roof",
               (ai(1024, 768, 3072), 18.6), textcoords="offset points", xytext=(20, -120), fontsize=8.5, color=RTX_DARK,
               arrowprops=dict(arrowstyle="-", color=RTX_DARK, lw=0.7))
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(3, 8000)
    a.set_ylim(0.1, 300)
    a.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    a.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    a.set_xlabel("Arithmetic intensity of the stage's MLP GEMMs (FLOP per byte, BF16)")
    a.set_ylabel("Attainable TFLOPS")
    a.set_title("Roofline of the RTX 4050 (60 W) with SmolVLA's three stages")
    a.legend(loc="upper left")
    fig.tight_layout()
    note(fig, "Roofs from Phase 0 records (BF16/FP32 GEMM, SAXPY bandwidth). Intensity is computed from layer shapes (weights + activations moved once); W8A8 speed-ups are measured GEMM microbenchmarks (D-032).")
    save(fig, "roofline", [rel(next(P0.glob(f"{n}-*.json"))) for n in ["torch_matmul_bf16", "torch_matmul_fp32", "cuda_saxpy"]] + ["docs/decisions.md (D-032, D-035)"])


def fig_quant() -> None:
    vis = {m: load(record(f"smolvla_vision_trt_{m}")) for m in ["bf16", "int8_fc2_bf16", "int8"]}
    torch_ms = vis["int8"]["metrics"]["torch_compiled_reduce_overhead_p50_ms"]
    torch_err = 100 * vis["int8"]["metrics"]["rel_error_vs_fp32"]["torch_bf16"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    rows = [
        ("PyTorch BF16 (compiled)", torch_ms, torch_err, GREY, None),
        ("TensorRT BF16", vis["bf16"]["latency_ms"]["p50"], 100 * vis["bf16"]["metrics"]["rel_error_vs_fp32"]["tensorrt"], RTX_DARK, None),
        ("TensorRT INT8, fc2 in BF16", vis["int8_fc2_bf16"]["latency_ms"]["p50"], 100 * vis["int8_fc2_bf16"]["metrics"]["rel_error_vs_fp32"]["tensorrt"], GOLD, None),
        ("TensorRT INT8 + SmoothQuant", vis["int8"]["latency_ms"]["p50"], 100 * vis["int8"]["metrics"]["rel_error_vs_fp32"]["tensorrt"], RTX, None),
        ("FP8 E4M3 (prototype)", 7.1, 6.25, PLUM, (5.8, 6.7)),
        ("INT8 static, no smoothing (sim.)", None, 14.0, MUTED, None),
    ]
    y = np.arange(len(rows))[::-1]
    for yi, (name, ms, err, c, rng) in zip(y, rows):
        a.barh(yi, err, color=c, height=0.6)
        if rng:
            a.errorbar(err, yi, xerr=[[err - rng[0]], [rng[1] - err]], color=INK, capsize=3, lw=1)
        a.text((rng[1] if rng else err) + 0.3, yi, f"{err:.1f}%" if not rng else "5.8–6.7%", va="center", fontsize=9)
        a.text(-0.3, yi, f"{ms:.1f} ms" if ms else "—", va="center", ha="right", fontsize=9, color=MUTED)
    a.set_yticks(y, [r[0] for r in rows], fontsize=9)
    a.tick_params(axis="y", pad=48)
    a.set_xlim(0, 16)
    a.set_xlabel("Image-feature error vs FP32 (relative L2)")
    a.set_title("A. Vision tower, per image: latency | error")
    a.grid(axis="y", visible=False)

    cols = {"comp": RTX_DARK, "trtbf16": GREY, "w8a8": PLUM, "trt": RTX, "trtfc2": GOLD}
    names = {"comp": "compiled BF16\n(working config)", "trtbf16": "TensorRT BF16", "w8a8": "W8A8 INT8", "trt": "TensorRT INT8 vision",
             "trtfc2": "TensorRT INT8\nfc2 BF16"}
    offs = {"comp": (10, 8), "trtbf16": (-14, -6), "w8a8": (10, 4), "trt": (-12, 4), "trtfc2": (12, 2)}
    floor = DRIFT["native"]["chunk_pos_drift_mm"]["mean"]
    b.axhspan(0, floor, color=GREY, alpha=0.15, lw=0)
    b.text(14.6, floor * 0.5, "PyTorch BF16 eager floor", fontsize=8, color=MUTED, ha="left", va="center")
    for k, c in cols.items():
        p, d = PTS[k], DRIFT[DRIFT_VARIANT[k]]["chunk_pos_drift_mm"]
        b.errorbar(p.p50, d["mean"], yerr=[[0], [d["p95"] - d["mean"]]], fmt="none", ecolor=c, alpha=0.6, capsize=3, lw=1)
        b.scatter(p.p50, d["mean"], s=(p.success - 70) * 40, color=c, edgecolor=INK, lw=0.6, zorder=3)
        b.annotate(f"{names[k]}\n{p.success:.2f}% success", (p.p50, d["mean"]), textcoords="offset points", xytext=offs[k], fontsize=8.5,
                   ha="left" if offs[k][0] > 0 else "right")
    b.set_xlim(14, 48)
    b.set_ylim(0, 32)
    b.set_xlabel("In-loop p50 per chunk (ms)")
    b.set_ylabel("Commanded end-effector drift per chunk (mm)")
    b.set_title("B. End to end: faster, more drift, same success")
    fig.tight_layout()
    note(fig, "A: smolvla_vision_trt_* records (64 held-out images); FP8 and unsmoothed INT8 from simulated prototypes (D-035). "
              "B: smolvla_action_drift record (323 held-out observations, D-038): offset of the commanded end-effector setpoint from FP32's "
              "after the 25 executed actions, mean with a whisker to p95; marker size grows with success.")
    save(fig, "quantization", [rel(record(f"smolvla_vision_trt_{m}")) for m in ["bf16", "int8_fc2_bf16", "int8"]]
         + files_of("comp", "trtbf16", "w8a8", "trt", "trtfc2") + [rel(DRIFT_PATH)])


def fig_prefix_cache() -> None:
    variants = ["cache", "nocache", "hoist"]
    labels = ["lerobot KV cache\n(prefix once per chunk)", "no cache\n(prefix every step)", "cache + hoisted\nexpert K/V projections"]
    data, srcs = {}, []
    for v in variants:
        for mode, suffix in [("eager", ""), ("compiled", "_compile_reduce_overhead")]:
            p = record(f"smolvla_prefix_cache_{v}_num_steps3{suffix}")
            data[(v, mode)] = load(p)["latency_ms"]["p50"]
            srcs.append(rel(p))
    fig, a = plt.subplots(figsize=(10, 3.6))
    x = np.arange(3)
    for off, mode, c in [(-0.2, "eager", GREY), (0.2, "compiled", RTX)]:
        vals = [data[(v, mode)] for v in variants]
        a.bar(x + off, vals, width=0.38, color=c, label=f"{mode}" + (" (reduce-overhead)" if mode == "compiled" else ""))
        for xi, v in zip(x, vals):
            a.text(xi + off, v + 1, f"{v:.1f}", ha="center", fontsize=9)
    a.set_xticks(x, labels)
    a.set_ylabel("p50 per chunk (ms)")
    a.set_ylim(0, 85)
    a.set_title("Prefix caching ablation: the cache is worth 10 ms compiled; hoisting adds 0.35 ms")
    a.legend(loc="upper right")
    a.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "prefix_cache", srcs)


def fig_waterfall() -> None:
    steps = [
        ("base", "Baseline\n10 steps\n50 actions", "main"),
        ("s5", "5 denoising\nsteps", "main"),
        ("s3", "3 denoising\nsteps", "main"),
        ("a25", "Execute 25\nof 50 actions", "main"),
        ("comp", "torch.compile\n+ CUDA graphs", "main"),
        ("trtbf16", "TensorRT\nBF16 vision", "alt"),
        ("w8a8", "W8A8\nINT8", "alt"),
        ("trtfc2", "TensorRT INT8\nfc2 BF16", "alt"),
        ("trt", "TensorRT\nINT8 vision", "alt"),
    ]
    base = PTS["base"].p50
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.1, 1]})
    x = np.arange(len(steps))
    for i, (k, lab, kind) in enumerate(steps):
        p = PTS[k]
        c = RTX if kind == "main" else MLX_LIGHT
        if k == "comp":
            c = RTX_DARK
        a.bar(i, p.p50, color=c, width=0.66, hatch="//" if kind == "alt" else None, edgecolor="white" if kind == "alt" else None, lw=0)
        a.text(i, p.p50 + 3, f"{p.p50:.1f} ms\n{base / p.p50:.2f}×", ha="center", fontsize=9, fontweight="bold" if k in ("comp", "trt") else None)
        b.errorbar(i, p.success, yerr=[[p.success - p.ci[0]], [p.ci[1] - p.success]], fmt="o", color=c if kind == "main" else MLX, ms=8, capsize=3, lw=1.2)
        b.text(i + 0.14, p.success - 1.2, f"{p.success:.1f}%", fontsize=8.5)
    a.axhline(50, color=MUTED, lw=1, ls=":")
    a.text(len(steps) - 0.45, 51.5, "50 ms = one 20 Hz control tick", ha="right", fontsize=8.5, color=MUTED)
    a.axvline(4.5, color=RULE, lw=1)
    a.text(4.55, 150, "measured alternatives on top of the\nworking config (Pareto points, not adopted)", fontsize=8.5, color=MUTED, va="top")
    a.set_ylabel("In-loop p50 per chunk (ms)")
    a.set_ylim(0, 165)
    a.set_title("Phase 1 on the RTX 4050: 142.6 ms → 43.1 ms working config (3.3×) → 27.8 ms fastest point (5.1×)")
    a.grid(axis="x", visible=False)
    b.set_ylabel("Success (%)")
    b.set_ylim(55, 85)
    b.set_xticks(x, [s[1] for s in steps], fontsize=9)
    fig.tight_layout()
    note(fig, "Each bar is a full 400-episode LIBERO run (4 suites × 10 tasks × 10 seeds). Steps stack left to right; the four hatched bars each add one change to the working configuration. Prefix caching was already active in every run (worth 10 ms compiled).")
    save(fig, "waterfall", files_of(*[s[0] for s in steps]))


def _frontier(ps: list[Point], xattr: str) -> list[Point]:
    out = []
    for p in ps:
        dominated = any(
            (getattr(q, xattr) <= getattr(p, xattr) and q.success >= p.success)
            and (getattr(q, xattr) < getattr(p, xattr) or q.success > p.success)
            for q in ps
        )
        if not dominated:
            out.append(p)
    return sorted(out, key=lambda p: getattr(p, xattr))


LAT_OFF = {
    "base": (6, -12), "fp16": (0, -16), "tf32": (0, -16), "fp32": (8, -10), "s5": (6, 4), "s3": (6, 4), "s2": (-6, -12),
    "a25": (6, -12), "a10": (6, 6), "comp": (8, -14), "w8a8": (0, -18), "trt": (6, 8), "trtfc2": (6, 2), "trtbf16": (6, -10),
    "mps": (8, 6), "mlx_eager": (0, 24), "mlx": (0, 10), "mlx_s5": (-8, -4), "mlx_s3": (0, 10), "mlx_a25_10": (6, 4),
    "mlx_a25": (6, -12), "mlx_a10": (6, 6),
}
MEM_OFF = {
    "fp32": (8, 4), "tf32": (8, -12), "a10": (6, 6), "comp": (12, -4), "w8a8": (6, -14), "trt": (-8, 6), "trtfc2": (-8, -14), "trtbf16": (10, -10),
    "mps": (-10, -4), "mlx_eager": (-8, 8), "mlx": (8, -6), "mlx_s5": (8, -14), "mlx_s3": (8, 6), "mlx_a25_10": (8, 4),
    "mlx_a25": (8, -12), "mlx_a10": (8, 6),
}
SHORT = {
    "base": "Baseline", "fp16": "FP16", "tf32": "TF32", "fp32": "FP32", "s5": "5 steps", "s3": "3 steps", "s2": "2 steps",
    "a25": "3 steps + 25 act.", "a10": "3 steps + 10 act.", "comp": "+ torch.compile\n(working config)", "w8a8": "+ W8A8",
    "trt": "+ TensorRT INT8 vision", "trtfc2": "+ TRT INT8\nfc2-BF16", "trtbf16": "+ TRT BF16", "mps": "MPS baseline", "mlx_eager": "MLX eager",
    "mlx": "MLX compiled", "mlx_s5": "MLX 5 steps", "mlx_s3": "MLX 3 steps", "mlx_a25_10": "MLX 10 steps + 25 act.",
    "mlx_a25": "MLX 3 + 25 act.", "mlx_a10": "MLX 3 + 10 act.",
}


def _pareto(xattr: str, xlabel: str, title: str, logx: bool, xlim, offsets: dict, legend_loc: str):
    fig, a = plt.subplots(figsize=(11, 6.2))
    groups = {
        "rtx": ([p for p in PTS.values() if p.machine == "rtx"], RTX, "RTX 4050 laptop (CUDA)"),
        "mlx": ([p for p in PTS.values() if p.machine in ("mlx", "mps")], MLX, "MacBook M4 Pro (MLX / MPS)"),
    }
    for key, (ps, color, label) in groups.items():
        fr = _frontier(ps, xattr)
        xs = [getattr(p, xattr) for p in fr]
        ys = [p.success for p in fr]
        # Staircase frontier: success attainable at or below each cost.
        sx, sy = [], []
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            if i:
                sx.append(xv)
                sy.append(ys[i - 1])
            sx.append(xv)
            sy.append(yv)
        sx.append(xlim[1])
        sy.append(ys[-1])
        a.plot(sx, sy, color=color, lw=1.3, alpha=0.55, ls="--")
        for p in ps:
            marker = "s" if p.machine == "mps" else "o"
            hollow = p.machine == "mps" or (xattr == "mem" and p.mem_kind != "peak")
            star = p.key == "comp"
            a.errorbar(getattr(p, xattr), p.success, yerr=[[p.success - p.ci[0]], [p.ci[1] - p.success]], fmt="none", ecolor=color, alpha=0.25, lw=1)
            a.scatter(getattr(p, xattr), p.success, s=260 if star else 60, marker="*" if star else marker,
                      facecolor="none" if hollow else color, edgecolor=INK if star else color, lw=1.4 if hollow else 0.6, zorder=4)
            if p.key not in offsets:
                continue
            ox, oy = offsets[p.key]
            a.annotate(SHORT[p.key], (getattr(p, xattr), p.success), textcoords="offset points", xytext=(ox, oy), fontsize=8.3,
                       ha="center" if ox == 0 else "left" if ox > 0 else "right", va="center", color=INK if p in fr or star else MUTED,
                       fontweight="bold" if p in fr or star else None)
        a.plot([], [], "o", color=color, label=label)
    a.plot([], [], ls="--", color=MUTED, label="Pareto frontier (per machine)")
    a.plot([], [], "*", color=RTX, mec=INK, ms=14, ls="none", label="RTX working configuration")
    if logx:
        a.set_xscale("log")
        ticks = [25, 30, 40, 50, 70, 100, 150, 200, 300]
        a.set_xticks(ticks, [str(t) for t in ticks])
        a.minorticks_off()
    a.set_xlim(*xlim)
    a.set_ylim(57, 86)
    a.set_xlabel(xlabel)
    a.set_ylabel("LIBERO success, % of 400 episodes (whiskers: 95% interval)")
    a.set_title(title)
    a.legend(loc=legend_loc)
    fig.tight_layout()
    return fig, a


def fig_pareto() -> None:
    allfiles = [f for p in PTS.values() for f in p.files()]
    fig, a = _pareto("p50", "Chunk latency, in-loop p50 (ms, log scale) — lower is better",
                     "Pareto chart: success vs latency on both machines", True, (22, 320), LAT_OFF, "lower left")
    a.axvspan(22, 50, color=GREEN, alpha=0.07)
    a.text(23, 85, "< 50 ms: fits one 20 Hz control tick", fontsize=8.5, color=GREEN)
    save(fig, "pareto_latency", allfiles)

    fig, a = _pareto("mem", "Steady-state peak accelerator memory (MiB) — lower is better",
                     "Pareto chart: success vs memory (6,141 MiB available on the RTX 4050)", False, (600, 2100), MEM_OFF, "upper right")
    a.annotate("Baseline, FP16, 2 / 3 / 5 steps and 3 steps + 25 actions all sit at 921–923 MiB:\n"
               "steps and executed actions do not change memory", xy=(921, 63.3), xytext=(1000, 60.2), fontsize=8.3, color=MUTED,
               arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    note(fig, "Hollow marker: MPS reports current, not peak, memory. TensorRT points include the engine (106–193 MiB) and its scratch. "
              "The M4 Pro has 24 GB of unified memory; the RTX has 6 GB of VRAM, and every configuration uses under a third of it.")
    save(fig, "pareto_memory", allfiles)


def fig_machines() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    journey = pts("mps", "mlx_eager", "mlx", "mlx_s5", "mlx_s3", "mlx_a25")
    labels = ["PyTorch\nMPS", "MLX\nport", "mx.compile\n+ hoist", "5 steps", "3 steps", "3 steps\n+25 act."]
    cols = [GREY, MLX_LIGHT, MLX, MLX, MLX, MLX]
    for i, p in enumerate(journey):
        a.bar(i, p.p50, color=cols[i], width=0.65)
        a.text(i, p.p50 + 3, f"{p.p50:.0f}", ha="center", fontsize=9)
        a.text(i, 12, f"{p.success:.0f}%", ha="center", color="white", fontsize=8.5, fontweight="bold")
    a.set_xticks(range(len(journey)), labels, fontsize=8.5)
    a.set_ylabel("In-loop p50 per chunk (ms)")
    a.set_ylim(0, 235)
    a.set_title("A. Mac: MPS → MLX (1.29× same config, 1.82× total)")
    a.grid(axis="x", visible=False)

    pairs = [("10 steps\n50 act.", "base", "mlx"), ("5 steps", "s5", "mlx_s5"), ("3 steps", "s3", "mlx_s3"),
             ("3 steps\n25 act.", "a25", "mlx_a25"), ("3 steps\n10 act.", "a10", "mlx_a10")]
    x = np.arange(len(pairs))
    ticks = []
    for i, (lab, r, m) in enumerate(pairs):
        pr, pm = PTS[r], PTS[m]
        b.bar(i - 0.2, pr.p50, width=0.38, color=RTX)
        b.bar(i + 0.2, pm.p50, width=0.38, color=MLX)
        b.text(i - 0.2, pr.p50 + 3, f"{pr.p50:.0f}", ha="center", fontsize=8.5)
        b.text(i + 0.2, pm.p50 + 3, f"{pm.p50:.0f}", ha="center", fontsize=8.5)
        _, _, pv = _paired(r, m)
        ticks.append(f"{lab.replace(chr(10), ' ')}\n{pr.success:.1f}% vs {pm.success:.1f}%\np = {pv:.2g}")
    b.set_xticks(x, ticks, fontsize=8)
    b.set_ylim(0, 185)
    b.set_ylabel("In-loop p50 per chunk (ms)")
    b.set_title("B. Same configuration on both machines (eager RTX vs compiled MLX)")
    b.legend(handles=[Patch(color=RTX, label="RTX 4050, PyTorch eager"), Patch(color=MLX, label="M4 Pro, MLX compiled")], loc="upper right")
    b.grid(axis="x", visible=False)
    b.tick_params(axis="x", pad=2)
    fig.tight_layout()
    note(fig, "Success under each pair: RTX vs MLX, with the exact paired McNemar p on the same 400 episodes. No pair differs significantly. Labels in A: success rate.")
    save(fig, "machines", files_of("mps", "mlx_eager", "mlx", "mlx_s5", "mlx_s3", "mlx_a25", "base", "s5", "s3", "a25", "a10", "mlx_a10")
         + [rel(p) for p in (P1 / "lerobot_eval_info").glob("*.json")])


def _eval_info(key: str) -> Path:
    p = PTS[key]
    variant = p.eval_path.name[len("smolvla_libero_eval_") :].rsplit("-", 1)[0]
    files = sorted((P1 / "lerobot_eval_info").glob(f"{variant}-*.json"))
    return files[0] if p.which == "oldest" else files[-1]


def _paired(base: str, var: str) -> tuple[int, int, float]:
    def path(k):
        p = PTS[k]
        return p.eval_path if p.ev["metrics"]["per_task"][0].get("episode_successes") is not None else _eval_info(k)

    ob, ov = outcomes(path(base)), outcomes(path(var))
    lost = sum(ob[k] and not ov[k] for k in ob)
    gained = sum(ov[k] and not ob[k] for k in ob)
    return lost, gained, mcnemar_exact(lost, gained)


PAIRS = [
    ("base", "fp16", "Precision: BF16 → FP16"),
    ("base", "fp32", "Precision: BF16 → FP32"),
    ("base", "s5", "10 → 5 denoising steps"),
    ("base", "s3", "10 → 3 denoising steps"),
    ("base", "s2", "10 → 2 denoising steps"),
    ("s3", "a25", "Execute 50 → 25 actions"),
    ("a25", "a10", "Execute 25 → 10 actions"),
    ("a25", "comp", "+ torch.compile"),
    ("comp", "w8a8", "Compiled → + W8A8 INT8"),
    ("comp", "trt", "Compiled → + TensorRT INT8"),
    ("comp", "trtfc2", "Compiled → + TRT INT8 fc2-BF16"),
    ("comp", "trtbf16", "Compiled → + TensorRT BF16"),
    ("base", "a25", "Baseline → 3 steps + 25 actions"),
    ("base", "comp", "Baseline → working config"),
    ("base", "mlx", "RTX → MLX (baseline config)"),
    ("a25", "mlx_a25", "RTX → MLX (3 steps, 25 act.)"),
    ("a10", "mlx_a10", "RTX → MLX (3 steps, 10 act.)"),
]


def fig_paired() -> None:
    fig, a = plt.subplots(figsize=(10.5, 6.6))
    y = np.arange(len(PAIRS))[::-1]
    srcs = []
    rows = []
    for yi, (b_, v, lab) in zip(y, PAIRS):
        lost, gained, pv = _paired(b_, v)
        rows.append({"base": b_, "variant": v, "label": lab, "lost": lost, "gained": gained, "p": pv})
        sig = pv < 0.05
        a.barh(yi, -lost, color=PLUM, height=0.62, alpha=1 if sig else 0.55)
        a.barh(yi, gained, color=GREEN, height=0.62, alpha=1 if sig else 0.55)
        a.text(-lost - 2, yi, str(lost), va="center", ha="right", fontsize=8.5, color=MUTED)
        a.text(gained + 2, yi, str(gained), va="center", ha="left", fontsize=8.5, color=MUTED)
        a.text(108, yi, f"p = {pv:.2g}", va="center", fontsize=9, fontweight="bold" if sig else None, color=INK if sig else MUTED)
        for k in (b_, v):
            srcs += PTS[k].files()
    a.axvline(0, color=INK, lw=0.8)
    a.set_yticks(y, [p[2] for p in PAIRS], fontsize=9)
    a.set_xlim(-95, 125)
    a.set_xlabel("Discordant episodes: ← solved only by the base   |   solved only by the variant →")
    a.set_title("Paired McNemar tests on the same 400 episodes (bold: p < 0.05)")
    a.grid(axis="y", visible=False)
    a.legend(handles=[Patch(color=PLUM, label="lost"), Patch(color=GREEN, label="gained")], loc="lower left")
    fig.tight_layout()
    note(fig, "Only discordant episodes carry information in a paired test. With ~50–60 discordant episodes, differences under ~6 points are not detectable (D-026).")
    save(fig, "paired", srcs + [rel(p) for p in (P1 / "lerobot_eval_info").glob("*.json")])
    (FIGURES / "paired.json").write_text(json.dumps(rows, indent=1))


def fig_suites() -> None:
    keys = ["base", "s3", "a25", "a10", "comp", "w8a8", "trt", "trtfc2", "trtbf16", "mps", "mlx", "mlx_a25", "mlx_a10"]
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    M = np.array([[100 * PTS[k].by_suite[s] for s in suites] + [PTS[k].success] for k in keys])
    fig, a = plt.subplots(figsize=(9, 5.6))
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("clay", ["#F4EFE6", "#EBC2A9", RTX, RTX_DARK])
    im = a.imshow(M, cmap=cmap, vmin=40, vmax=95, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f"{M[i, j]:.0f}" if j < 4 else f"{M[i, j]:.1f}", ha="center", va="center", fontsize=9.5,
                   color="white" if M[i, j] > 75 else INK, fontweight="bold" if j == 4 else None)
    a.set_xticks(range(5), ["Spatial", "Object", "Goal", "Long (libero_10)", "Overall"])
    a.set_yticks(range(len(keys)), [SHORT[k].replace("\n", " ") for k in keys])
    a.grid(False)
    a.axvline(3.5, color=BG, lw=3)
    a.axhline(8.5, color=BG, lw=3)
    a.set_title("Success by LIBERO suite (%, 100 episodes per suite)")
    a.xaxis.tick_top()
    fig.colorbar(im, ax=a, fraction=0.03, pad=0.02)
    fig.tight_layout()
    save(fig, "suites", files_of(*keys))


def fig_latency_dist() -> None:
    keys = ["mps", "mlx", "mlx_a25", "base", "s5", "s3", "a25", "comp", "w8a8", "trt"]
    fig, a = plt.subplots(figsize=(10, 4.8))
    data = [PTS[k].samples for k in keys]
    y = np.arange(len(keys))
    bp = a.boxplot(data, positions=y, vert=False, whis=(1, 99), showfliers=False, widths=0.55, patch_artist=True,
                   medianprops=dict(color=INK, lw=1.5))
    for patch, k in zip(bp["boxes"], keys):
        patch.set_facecolor(RTX if PTS[k].machine == "rtx" else MLX)
        patch.set_alpha(0.85)
        patch.set_edgecolor(INK)
    for yi, k in zip(y, keys):
        p = PTS[k]
        a.text(p.p99 * 1.06, yi, f"p50 {p.p50:.1f} · p99 {p.p99:.1f} ms  (n = {len(p.samples):,})", va="center", fontsize=8.3, color=MUTED)
    a.set_xscale("log")
    ticks = [20, 30, 50, 100, 200, 400]
    a.set_xticks(ticks, [str(t) for t in ticks])
    a.minorticks_off()
    a.set_xlim(20, 700)
    a.set_yticks(y, [SHORT[k].replace("\n", " ") for k in keys])
    a.set_xlabel("In-loop chunk latency (ms, log scale); box = p25–p75, whiskers = p1–p99")
    a.set_title("Latency distributions: compiling also tightens the tail (p99 − p50: 4.1 → 1.0 ms)")
    a.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "latency_dist", files_of(*keys))


def main() -> None:
    use_style()
    for f in [fig_hardware, fig_precision, fig_steps, fig_action_steps, fig_compile_modes, fig_breakdown, fig_roofline,
              fig_quant, fig_prefix_cache, fig_waterfall, fig_pareto, fig_machines, fig_paired, fig_suites, fig_latency_dist]:
        f()
    (FIGURES / "sources.json").write_text(json.dumps(SOURCES, indent=1) + "\n")
    summary = {
        k: {"label": p.label, "machine": p.machine, "success_pct": round(p.success, 2), "successes": p.successes,
            "ci95": [round(c, 1) for c in p.ci], "inloop_p50_ms": round(p.p50, 1), "inloop_p99_ms": round(p.p99, 1),
            "micro_p50_ms": round(p.micro_p50, 1), "memory_mib": round(p.mem), "memory_kind": p.mem_kind,
            "steps": p.steps, "n_action_steps": p.n_act, "chunk_inferences": p.inferences,
            "by_suite": {s: round(100 * v, 1) for s, v in p.by_suite.items()}, "records": p.files(),
            **({"drift": {m: DRIFT[DRIFT_VARIANT[k]][m] for m in ("chunk_rel_error", "chunk_pos_drift_mm", "chunk_rot_drift_deg", "gripper_flip_pct")}}
               if k in DRIFT_VARIANT else {})}
        for k, p in PTS.items()
    }
    (FIGURES / "data.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
