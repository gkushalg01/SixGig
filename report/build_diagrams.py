"""Draw the explanatory diagrams of the Phase 1 report as SVG, and convert them to PNG for the slides.

    python report/build_diagrams.py

Diagrams are hand-placed with a few helpers so they match the chart palette in style.py.
They contain no measured data beyond numbers quoted from docs/decisions.md.
"""

from __future__ import annotations

import sys
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from style import BG, FIGURES, GOLD, GREEN, GREY, INK, MLX, MUTED, PANEL, PLUM, RTX, RTX_DARK, RULE  # noqa: E402

FONT = "Liberation Sans, Arial, Helvetica, sans-serif"
MONO = "Liberation Mono, DejaVu Sans Mono, monospace"
RTX_L = "#F6DED3"
MLX_L = "#DCE6F2"
GOLD_L = "#F3E7C2"
GREEN_L = "#E2E8D6"
PLUM_L = "#ECE2EA"
GREY_L = "#ECEAE3"
WHITE = "#FFFFFF"

COLORS = {"ink": INK, "muted": MUTED, "rtx": RTX, "rtxd": RTX_DARK, "mlx": MLX, "green": GREEN, "gold": GOLD, "plum": PLUM, "grey": GREY}


def svg(w: int, h: int, *els: str) -> str:
    markers = "".join(
        f'<marker id="ah-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="11" markerHeight="11" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for k, c in COLORS.items()
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}">'
        f"<defs>{markers}</defs>"
        f'<rect width="{w}" height="{h}" fill="{BG}"/>' + "".join(els) + "</svg>"
    )


def text(x, y, s, size=13, color=INK, anchor="middle", weight="normal", style="normal", lh=1.28, family=None) -> str:
    lines = str(s).split("\n")
    fam = f' font-family="{family}"' if family else ""
    out = [f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}" font-style="{style}"{fam}>']
    for i, line in enumerate(lines):
        out.append(f'<tspan x="{x}" dy="{0 if i == 0 else size * lh:.1f}">{escape(line)}</tspan>')
    out.append("</text>")
    return "".join(out)


def box(x, y, w, h, title=None, sub=None, fill=PANEL, stroke=RULE, tc=INK, sc=MUTED, rx=10, fs=15, sfs=12.5,
        dash=False, sw=1.5, weight="bold", anchor="middle", family=None) -> str:
    d = ' stroke-dasharray="6 5"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>']
    tl = title.split("\n") if title else []
    sl = sub.split("\n") if sub else []
    block = len(tl) * fs * 1.22 + len(sl) * sfs * 1.3 + (6 if tl and sl else 0)
    cy = y + h / 2 - block / 2
    tx = x + w / 2 if anchor == "middle" else x + 14
    if tl:
        out.append(text(tx, cy + fs * 0.9, title, fs, tc, anchor, weight, lh=1.22, family=family))
        cy += len(tl) * fs * 1.22 + 6
    if sl:
        out.append(text(tx, cy + sfs * 0.95, sub, sfs, sc, anchor, lh=1.3, family=family))
    return "".join(out)


def arrow(*pts, color="ink", width=1.8, dash=False, head=True, both=False, curve=False) -> str:
    c = COLORS[color]
    d = ' stroke-dasharray="6 5"' if dash else ""
    m = f' marker-end="url(#ah-{color})"' if head else ""
    if both:
        m += f' marker-start="url(#ah-{color})"'
    if curve:
        (x1, y1), (cx, cy), (x2, y2) = pts
        path = f"M{x1},{y1} Q{cx},{cy} {x2},{y2}"
    else:
        path = "M" + " L".join(f"{x},{y}" for x, y in pts)
    return f'<path d="{path}" fill="none" stroke="{c}" stroke-width="{width}"{d}{m}/>'


def rect(x, y, w, h, fill, stroke="none", rx=0, opacity=1.0, sw=1, dash=False) -> str:
    d = ' stroke-dasharray="4 3"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"{d}/>'


def line(x1, y1, x2, y2, color=RULE, width=1, dash=False) -> str:
    d = ' stroke-dasharray="4 4"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"{d}/>'


def circle(x, y, r, fill, stroke="none", sw=1) -> str:
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def pill(x, y, s, fill, color=WHITE, size=11.5, w=None) -> str:
    w = w or (len(s) * size * 0.58 + 16)
    return rect(x, y - size - 3, w, size + 9, fill, rx=(size + 9) / 2) + text(x + w / 2, y + 1, s, size, color, weight="bold")


# ---------------------------------------------------------------------------------------------
def d_loop() -> str:
    e = []
    e.append(box(20, 50, 200, 130, "LIBERO task", "MuJoCo 3.8.1 on the CPU\nFranka Panda arm, 20 Hz\n4 suites × 10 tasks", fill=GREEN_L))
    e.append(box(260, 50, 200, 130, "Observation", "2 camera images, 256×256\n8-D robot state\nlanguage instruction"))
    e.append(box(500, 50, 170, 130, "lerobot\npre-processing", "resize + pad to 512×512\ntokenize, normalize\n(CPU)"))
    e.append(rect(710, 30, 270, 300, WHITE, RULE, 12, sw=1.5))
    e.append(text(845, 58, "SmolVLA network (timed)", 15, INK, weight="bold"))
    e.append(box(725, 75, 240, 105, "RTX 4050 · CUDA", "PyTorch BF16 · torch.compile\n+ CUDA graphs\n(optionally INT8 / TensorRT)", fill=RTX_L, stroke=RTX))
    e.append(box(725, 195, 240, 115, "M4 Pro · MLX", "own MLX port of the network\nmx.compile, hoisted K/V\n(PyTorch MPS as reference)", fill=MLX_L, stroke=MLX))
    e.append(arrow((220, 115), (258, 115)))
    e.append(arrow((460, 115), (498, 115)))
    e.append(arrow((670, 115), (708, 115)))
    e.append(box(560, 370, 420, 70, "Action chunk: 50 future actions × 7-D", "end-effector deltas + gripper, predicted in one call", fill=GOLD_L, stroke=GOLD))
    e.append(arrow((845, 330), (845, 368)))
    e.append(box(120, 370, 400, 70, "Execute the first n actions, then re-plan", "n = 50 (checkpoint default) → 25 (working config)", fill=GREEN_L))
    e.append(arrow((560, 405), (522, 405)))
    e.append(arrow((120, 405), (60, 405), (60, 182)))
    e.append(text(500, 480, "Timing hook: a CUDA synchronize before and after every chunk inference; the first 3 chunks are warm-up. "
                  "The same loop runs on both machines.", 12.5, MUTED))
    return svg(1000, 500, *e)


def d_smolvla() -> str:
    e = []
    inputs = [("Camera 1", "agent view, 256×256"), ("Camera 2", "wrist view, 256×256"), ("Instruction", "\u201cput the bowl on the plate\u201d"), ("Robot state", "8-D joint / gripper")]
    ys = [30, 120, 250, 340]
    for (t, s), y in zip(inputs, ys):
        e.append(box(15, y, 165, 70, t, s, fs=14, sfs=11.5, fill=WHITE))
    e.append(box(215, 30, 185, 160, "Vision tower", "SigLIP, 12 layers, 768 wide\n512×512 → 1,024 patches\nper image\n\u2248 12 ms / image (compiled)", fill=RTX_L, stroke=RTX))
    e.append(arrow((180, 65), (213, 80)))
    e.append(arrow((180, 155), (213, 140)))
    e.append(box(425, 50, 140, 120, "Connector", "pixel shuffle ×4\n→ 64 tokens\nper image", fill=RTX_L, stroke=RTX))
    e.append(arrow((400, 110), (423, 110)))
    e.append(box(595, 30, 170, 380, "VLM backbone", "SmolLM2 text model\n16 layers, 960 wide\n\nprefix of 177 tokens:\n64 + 64 image\n48 language (padded)\n1 state\n\nruns once per chunk\n\u2248 7 ms (compiled)", fill=GOLD_L, stroke=GOLD))
    e.append(arrow((565, 110), (593, 110)))
    e.append(arrow((180, 285), (593, 285)))
    e.append(text(390, 278, "tokenizer → 48 language tokens", 11.5, MUTED))
    e.append(arrow((180, 375), (593, 375)))
    e.append(text(390, 368, "linear projection → 1 state token", 11.5, MUTED))
    e.append(box(795, 30, 190, 110, "KV cache", "keys and values of all\n16 layers for the 177\nprefix tokens", fill=GREEN_L, stroke=GREEN))
    e.append(arrow((765, 85), (793, 85)))
    e.append(box(795, 180, 160, 140, "Action expert", "16 layers, 720 wide\nself-attn \u2194 cross-attn\nto the cached prefix\n\u2248 2.7 ms / step", fill=MLX_L, stroke=MLX, sfs=11.5))
    e.append(arrow((875, 140), (875, 178), color="green"))
    e.append(arrow((955, 290), (982, 290), (982, 215), (957, 215), color="mlx", width=2))
    e.append(text(995, 345, "× N steps", 12.5, MLX, "end", "bold"))
    e.append(text(995, 362, "(10 → 3)", 12, MLX, "end"))
    e.append(box(595, 440, 170, 60, "Gaussian noise", "50 × 32 (padded)", fs=13.5, sfs=11.5, fill=WHITE))
    e.append(arrow((765, 470), (820, 470), (820, 322)))
    e.append(box(845, 420, 140, 80, "Action chunk", "50 actions × 7-D", fs=14, sfs=11.5, fill=GOLD_L, stroke=GOLD))
    e.append(arrow((915, 322), (915, 418)))
    e.append(text(790, 532, "each step:  x \u2190 x + \u0394t \u00b7 v(x, t)", 12.5, MLX, family=MONO))
    e.append(text(20, 470, "\u2248 450 M parameters", 14, INK, "start", "bold"))
    e.append(text(20, 490, "446.8 M stored in BF16, 3.3 M FP32 projections · 865 MiB file", 12, MUTED, "start"))
    return svg(1000, 545, *e)


def d_flow() -> str:
    e = []

    def row(y, n, label, sub, color, ms):
        e.append(text(20, y - 4, label, 15, INK, "start", "bold"))
        e.append(text(20, y + 16, sub, 12, MUTED, "start"))
        x0, x1 = 300, 860
        e.append(circle(x0, y, 22, GREY_L, GREY, 1.5))
        e.append(text(x0, y + 4, "noise", 11, MUTED))
        e.append(circle(x1 + 40, y, 26, GOLD_L, GOLD, 1.5))
        e.append(text(x1 + 40, y - 2, "50 × 7", 11, INK, weight="bold"))
        e.append(text(x1 + 40, y + 12, "actions", 10.5, MUTED))
        xs = [x0 + 22 + (x1 + 14 - x0 - 22) * i / n for i in range(n + 1)]
        for a, b in zip(xs, xs[1:]):
            e.append(arrow((a, y), ((a + b) / 2, y - 18 - 60 / n), (b - 2, y), color=color, width=2, curve=True))
            if b < x1:
                e.append(circle(b, y, 3.5, COLORS[color]))
        e.append(text(x1 - 280, y + 36, ms, 12, COLORS[color]))

    row(90, 10, "Baseline: 10 steps", "\u0394t = 0.1 · as trained", "muted", "10 expert passes · 142.6 ms per chunk (eager, in the loop)")
    row(230, 3, "Working config: 3 steps", "\u0394t \u2248 0.33 · bigger, fewer hops", "rtx", "3 expert passes · 70.4 ms eager → 43.1 ms compiled")
    e.append(rect(20, 300, 960, 92, WHITE, RULE, 10, sw=1.2))
    e.append(text(40, 330, "Each hop is one Euler step of flow matching:", 13.5, INK, "start", "bold"))
    e.append(text(370, 330, "x  \u2190  x + \u0394t · v\u03b8(x, t | cached prefix)", 15, INK, "start", family=MONO))
    e.append(text(40, 356, "The action expert predicts the velocity v that moves noise toward a plausible action chunk. Fewer, larger steps cost less", 12.5, MUTED, "start"))
    e.append(text(40, 375, "but could land less precisely; on LIBERO, success stayed at 62–64.5% for 2 to 10 steps (no paired p below 0.52).", 12.5, MUTED, "start"))
    return svg(1000, 405, *e)


def d_chunking() -> str:
    e = []
    x0, scale = 262, 258  # px per second
    e.append(line(x0, 345, x0 + 2.5 * scale, 345, MUTED, 1.2))
    for t in [0, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5]:
        x = x0 + t * scale
        e.append(line(x, 340, x, 350, MUTED, 1.2))
        e.append(text(x, 368, f"{t:g} s", 11.5, MUTED))
    e.append(text(x0 + 1.25 * scale, 392, "simulated time at 20 Hz (one action every 50 ms)", 12, MUTED))
    rows = [
        (60, "Execute all 50", "checkpoint default · 2.5 s open loop", 50, "63.0%", GREY),
        (160, "Execute 25, re-plan", "working configuration", 25, "76.8%", RTX),
        (260, "Execute 10, re-plan", "highest success · 2.3× inferences", 10, "80.8%", GREEN),
    ]
    for y, title, sub, n, succ, c in rows:
        e.append(text(20, y + 14, title, 14.5, INK, "start", "bold"))
        e.append(text(20, y + 33, sub, 11.5, MUTED, "start"))
        t = 0.0
        while t < 2.5 - 1e-9:
            x = x0 + t * scale
            e.append(rect(x, y, 9, 40, RTX_DARK, rx=2))
            w = n * 0.05 * scale - 11
            e.append(rect(x + 11, y + 6, w, 28, c, rx=4, opacity=0.85))
            if n >= 25 or t == 0:
                e.append(text(x + 11 + w / 2, y + 25, f"{n} actions", 11.5, WHITE, weight="bold"))
            t += n * 0.05
        e.append(pill(x0 + 2.5 * scale + 14, y + 26, succ, c if c != GREY else MUTED, size=13, w=64))
    e.append(rect(x0, 12, 9, 16, RTX_DARK, rx=2))
    e.append(text(x0 + 16, 25, "= one chunk inference: the policy predicts 50 actions; the robot waits (synchronous chunking)", 12, MUTED, "start"))
    e.append(rect(20, 410, 960, 58, WHITE, RULE, 10, sw=1.2))
    e.append(text(500, 434, "Why it helps: the remaining actions of a chunk were planned from an old camera frame. Re-planning sooner corrects drift.", 12.5, INK))
    e.append(text(500, 455, "Cost: per-chunk latency is unchanged (\u2248 73 ms), but inference runs 1.7× (25) or 4× (10) as often per episode.", 12.5, MUTED))
    return svg(1000, 480, *e)


def d_kvcache() -> str:
    e = []
    sizes = [("img 1", 64, RTX_L), ("img 2", 64, RTX_L), ("lang", 48, GOLD_L), ("st", 1, PLUM_L), ("actions", 50, MLX_L)]
    total = sum(s for _, s, _ in sizes)
    L, x0, y0 = 330, 90, 70
    px = [max(s * L / total, 9) for _, s, _ in sizes]
    k = L / sum(px)
    px = [p * k for p in px]
    starts = [sum(px[:i]) for i in range(len(px))]
    allowed = {  # (query block, key block)
        **{(q, kb): True for q in range(3) for kb in range(3)},
        **{(3, kb): True for kb in range(4)},
        **{(4, kb): True for kb in range(5)},
    }
    for qi in range(5):
        for ki in range(5):
            on = allowed.get((qi, ki), False)
            fill = (MLX if qi == 4 else RTX) if on else WHITE
            op = 0.55 if on else 1
            e.append(rect(x0 + starts[ki], y0 + starts[qi], px[ki], px[qi], fill, RULE, opacity=op, sw=0.8))
    e.append(rect(x0 - 4, y0 - 4, starts[4] + 8, starts[4] + 8, "none", GREEN, rx=4, sw=2.5, dash=True))
    for (name, n, _), s, p in zip(sizes, starts, px):
        e.append(text(x0 + s + p / 2, y0 - 10, name if n > 1 else "", 11, MUTED))
        e.append(text(x0 - 8, y0 + s + p / 2 + 4, name if n > 1 else "state", 11, MUTED, "end"))
    e.append(text(x0 + L / 2, y0 - 34, "keys (what is attended to) →", 12, INK))
    e.append(text(28, y0 + L / 2, "queries", 12, INK, "middle"))
    e.append(text(x0 + starts[4] / 2, y0 + L + 30, "prefix: 177 tokens, cached", 12.5, GREEN, weight="bold"))
    e.append(rect(x0, y0 + L + 46, 14, 14, RTX, opacity=0.55))
    e.append(text(x0 + 20, y0 + L + 58, "may attend", 11.5, MUTED, "start"))
    e.append(rect(x0 + 110, y0 + L + 46, 14, 14, WHITE, RULE))
    e.append(text(x0 + 130, y0 + L + 58, "masked", 11.5, MUTED, "start"))
    bx = 480
    items = [
        ("1", "Once per chunk", "The 177 prefix tokens run through the 16 VLM layers;\nevery layer's keys and values are kept (lerobot's cache).", GREEN_L),
        ("2", "At every denoising step", "Only the 50 action tokens run, in the action expert.\nThey read the cached prefix K/V: worth 10.0 ms per chunk\ncompiled (50.0 → 40.0 ms) and 7.1 ms eager.", MLX_L),
        ("3", "Not across chunks", "Image and language tokens attend to each other in both\ndirections, so every cached K/V depends on the current\ncamera frames, which change every chunk.", GREY_L),
        ("4", "What was left", "The expert re-projected the same cached K/V at every step.\nHoisting it out of the loop is bit-identical and saves 0.35 ms.", PLUM_L),
    ]
    y = 40
    for n, t, s, f in items:
        e.append(rect(bx, y, 500, 92, f, RULE, 10, sw=1.2))
        e.append(circle(bx + 26, y + 26, 14, INK))
        e.append(text(bx + 26, y + 31, n, 13, WHITE, weight="bold"))
        e.append(text(bx + 52, y + 31, t, 14.5, INK, "start", "bold"))
        e.append(text(bx + 52, y + 52, s, 12, MUTED, "start"))
        y += 104
    return svg(1000, 470, *e)


def d_compile() -> str:
    e = []
    rows = [
        (40, "Eager PyTorch", "one kernel per operation; Python dispatch\nbetween every launch", 63.0, "many", GREY),
        (170, "torch.compile (Inductor)", "whole sample_actions traced as one graph;\nelementwise ops fused into GEMM epilogues", 41.4, "fused", MLX),
        (300, "+ CUDA graphs (reduce-overhead)", "the kernel sequence is recorded once\nand replayed with a single launch", 40.0, "graph", RTX),
    ]
    x0 = 330
    for y, title, sub, ms, kind, c in rows:
        e.append(text(20, y + 22, title, 14.5, INK, "start", "bold"))
        e.append(text(20, y + 42, sub, 11.5, MUTED, "start"))
        e.append(text(x0 - 10, y + 22, "CPU", 11, MUTED, "end"))
        e.append(text(x0 - 10, y + 62, "GPU", 11, MUTED, "end"))
        e.append(line(x0, y + 30, 900, y + 30, RULE))
        e.append(line(x0, y + 72, 900, y + 72, RULE))
        if kind == "many":
            x = x0
            for i in range(26):
                if x > 860:
                    break
                e.append(rect(x, y + 12, 5, 16, MUTED, rx=1))
                w = [10, 6, 22, 5, 8][i % 5]
                e.append(rect(x + 7, y + 50, w, 20, c, rx=2))
                x += max(w + 12, 21)
        elif kind == "fused":
            x = x0
            for i in range(11):
                e.append(rect(x, y + 12, 5, 16, MUTED, rx=1))
                w = [30, 18, 42, 22][i % 4]
                e.append(rect(x + 7, y + 50, w, 20, c, rx=2))
                x += w + 11
        else:
            e.append(rect(x0, y + 12, 5, 16, MUTED, rx=1))
            e.append(text(x0 + 12, y + 25, "one graph launch", 11, MUTED, "start"))
            x = x0 + 7
            for i in range(11):
                w = [30, 18, 42, 22][i % 4]
                e.append(rect(x, y + 50, w, 20, c, rx=2))
                x += w + 1
        e.append(pill(920, y + 66, f"{ms:.1f} ms", c if c != GREY else MUTED, size=12.5, w=72))
    e.append(text(956, 30, "microbenchmark p50", 11, MUTED, "end"))
    e.append(rect(20, 410, 960, 118, WHITE, RULE, 10, sw=1.2))
    e.append(text(40, 438, "The one graph break, and its fix (vla/compile.py)", 14, INK, "start", "bold"))
    e.append(text(40, 464, "position_ids[mask] = boundaries…", 13, PLUM, "start", family=MONO))
    e.append(text(370, 464, "boolean-mask indexing calls nonzero(): output shape depends on data → dynamo falls back to eager", 12, MUTED, "start"))
    e.append(text(40, 492, "torch.where(mask, ids, 0)", 13, GREEN, "start", family=MONO))
    e.append(text(370, 492, "same values (the mask is all ones in lerobot), static shape → 0 graph breaks, 1 graph", 12, MUTED, "start"))
    e.append(text(40, 516, "Result: 72.9 → 43.1 ms in the loop (1.69×), p99 − p50 from 4.1 to 1.0 ms, success 76.8% → 76.0% (p = 0.78).", 12, INK, "start"))
    return svg(1000, 540, *e)


def d_quant() -> str:
    e = []
    e.append(rect(15, 15, 475, 515, WHITE, RULE, 12, sw=1.2))
    e.append(text(35, 45, "W8A8: INT8 weights and activations", 15, INK, "start", "bold"))
    e.append(text(35, 65, "our PyTorch module, vla/quantize.py (D-032)", 12, MUTED, "start"))
    # number line
    e.append(line(50, 115, 455, 115, INK, 1.5))
    for v, lab in [(50, "−max"), (252, "0"), (455, "+max")]:
        e.append(line(v, 109, v, 121, INK, 1.5))
        e.append(text(v, 102, lab, 11.5, MUTED))
    for i in range(0, 41):
        x = 50 + i * (405 / 40)
        e.append(line(x, 124, x, 132, RTX, 1))
    e.append(text(252, 150, "BF16 values → 255 integer levels: q = round(x / s),  s = max|x| / 127", 12, INK))
    steps = [
        (175, "Weights W", "per output channel, scale fixed offline", RTX_L),
        (240, "Activations X", "per token, scale computed at run time", MLX_L),
        (305, "INT8 × INT8 → INT32", "torch._int_mm on tensor cores", GOLD_L),
        (370, "Rescale", "× s_x · s_w, + bias, back to BF16", GREEN_L),
    ]
    for y, t, s, f in steps:
        e.append(box(45, y, 415, 52, t, s, fill=f, fs=13.5, sfs=11.5))
    for y in (227, 292, 357):
        e.append(arrow((252, y), (252, y + 11)))
    e.append(text(252, 450, "Applied to 185 linears: vision tower, connector, VLM.", 12, INK))
    e.append(text(252, 470, "Action expert kept in BF16: at 50 tokens INT8 GEMMs are slower (0.91×).", 12, MUTED))
    e.append(text(252, 498, "30.7 ms per chunk (1.40×), 74.0% success (p = 0.31)", 13, RTX_DARK, weight="bold"))

    e.append(rect(510, 15, 475, 515, WHITE, RULE, 12, sw=1.2))
    e.append(text(530, 45, "Static INT8 needs SmoothQuant", 15, INK, "start", "bold"))
    e.append(text(530, 65, "TensorRT uses one fixed scale per tensor (D-035)", 12, MUTED, "start"))
    vals = [0.25, 0.3, 0.2, 1.0, 0.28, 0.22, 0.35, 0.18, 0.3, 0.26, 0.9, 0.24]
    for panel, (x0, title, scale_f) in enumerate([(540, "before: max|X| per channel", None), (765, "after dividing by s", 0.9)]):
        e.append(text(x0 + 95, 98, title, 12, INK))
        for i, v in enumerate(vals):
            vv = v if scale_f is None else v ** (1 - scale_f) * 0.55 + 0.12
            h = vv * 120
            e.append(rect(x0 + i * 16, 230 - h, 12, h, PLUM if v > 0.8 and scale_f is None else MLX, rx=1.5))
        e.append(line(x0 - 4, 230, x0 + 192, 230, INK, 1))
        tick = (max(vals) if scale_f is None else max(v ** 0.1 * 0.55 + 0.12 for v in vals)) * 120
        e.append(line(x0 - 4, 230 - tick, x0 + 192, 230 - tick, RTX, 1.4, dash=True))
    e.append(text(637, 252, "two outlier channels set the scale:\nmost values use a few INT8 levels", 11.5, MUTED))
    e.append(text(862, 252, "channels even out; one per-tensor\nscale now fits all of them", 11.5, MUTED))
    e.append(rect(530, 300, 435, 70, GREY_L, rx=8))
    e.append(text(747, 328, "Y = (X / s) · (s · W)   per input channel j", 14, INK, family=MONO))
    e.append(text(747, 353, "s_j = max|X_j|^α / max|W_j|^(1−α),  α = 0.9 · same Y in exact arithmetic", 12, MUTED))
    res = [("no smoothing", 14.0, MUTED), ("SmoothQuant α = 0.9", 4.5, RTX), ("+ MLP fc2 kept in BF16", 2.8, GOLD), ("W8A8 per-token (ref.)", 4.0, PLUM)]
    e.append(text(530, 400, "Image-feature error vs FP32 (simulated on LIBERO images)", 12.5, INK, "start", "bold"))
    for i, (lab, v, c) in enumerate(res):
        y = 415 + i * 26
        e.append(text(700, y + 14, lab, 11.5, MUTED, "end"))
        e.append(rect(710, y + 2, v * 17, 17, c, rx=2))
        e.append(text(716 + v * 17, y + 15, f"{v:.1f}%", 11.5, INK, "start"))
    return svg(1000, 545, *e)


def d_trt() -> str:
    e = []
    xs = [15, 212, 409, 606, 803]
    w = 182
    tops = [
        ("PyTorch", "vision tower +\nconnector, BF16\n(lerobot weights)", WHITE, RULE),
        ("ONNX export", "legacy TorchScript\nexporter, eager\nattention; output\nbit-identical", WHITE, RULE),
        ("Graph surgery", "before every MatMul:\n× 1/s (SmoothQuant)\nINT8 Q/DQ, per-tensor\nINT8 weights × s", GOLD_L, GOLD),
        ("TensorRT build", "strongly typed network\nPython API (cu12 wheel)\n16–22 s; cached by\nONNX hash + GPU", RTX_L, RTX),
        ("INT8 engine", "106 MiB + 11 MiB\nscratch\n6.5 ms per image\n(PyTorch: 12.1 ms)", RTX_L, RTX_DARK),
    ]
    for x, (t, s, f, st) in zip(xs, tops):
        e.append(box(x, 40, w, 150, t, s, fill=f, stroke=st, fs=14.5, sfs=12))
    for a, b in zip(xs, xs[1:]):
        e.append(arrow((a + w, 115), (b - 2, 115)))
    e.append(box(212, 240, 182, 92, "Calibration set", "638 images from seed-0\nLIBERO rollouts", fill=GREEN_L, stroke=GREEN, fs=14, sfs=12))
    e.append(box(15, 240, 182, 92, "FP32 tower", "per-channel max|x| at\nevery Linear input", fill=WHITE, fs=14, sfs=12))
    e.append(arrow((212, 286), (199, 286)))
    e.append(box(409, 240, 182, 92, "amax JSON", "committed; regenerates\nbit-identically", fill=GREEN_L, stroke=GREEN, fs=14, sfs=12))
    e.append(arrow((106, 334), (106, 352), (500, 352), (500, 334)))
    e.append(arrow((500, 240), (500, 192), color="green"))
    e.append(box(606, 240, 379, 92, "Runtime: torch custom op  sixgig::trt_vision", "runs on torch's current stream; torch.compile sees one opaque op,\nso 0 graph breaks and the launch is captured in the CUDA graph", fill=MLX_L, stroke=MLX, fs=13.5, sfs=11.5))
    e.append(arrow((894, 192), (894, 238), color="mlx"))
    e.append(rect(15, 375, 970, 70, WHITE, RULE, 10, sw=1.2))
    e.append(text(35, 402, "Held-out seed 2000: image-feature error 4.4% (INT8), 3.0% (fc2 in BF16), 0.8% (BF16); end-effector drift 8.0, 5.5, 2.0 mm per chunk.", 12.5, INK, "start"))
    e.append(text(35, 425, "End to end (400 episodes): 27.8 ms per chunk, 77.5% success (p = 0.43 vs compiled BF16) · the fastest measured point, 5.1× the baseline.", 12.5, RTX_DARK, "start", "bold"))
    return svg(1000, 460, *e)


def d_protocol() -> str:
    e = []
    suites = ["Spatial", "Object", "Goal", "Long (libero_10)"]
    e.append(text(20, 32, "4 suites × 10 tasks × 10 seeds", 14.5, INK, "start", "bold"))
    for r, s in enumerate(suites):
        y = 50 + r * 40
        e.append(text(140, y + 21, s, 12, MUTED, "end"))
        for c in range(10):
            e.append(rect(150 + c * 24, y + 4, 20, 24, GREEN_L, GREEN, 3, sw=1))
    e.append(text(270, 230, "each task: seeds 1000–1009 (same scenes for every variant)", 11.5, MUTED))
    e.append(pill(170, 262, "= 400 episodes per variant", INK, size=12.5, w=200))
    import random

    rnd = random.Random(3)
    base = [rnd.random() < 0.63 for _ in range(40)]
    var = [b if rnd.random() < 0.8 else (not b) for b in base]
    e.append(text(440, 32, "Pair episodes one by one", 14.5, INK, "start", "bold"))
    for r, (name, v) in enumerate([("base", base), ("variant", var)]):
        y = 50 + r * 36
        e.append(text(500, y + 18, name, 12, MUTED, "end"))
        for i, ok in enumerate(v):
            e.append(rect(508 + i * 11, y + 4, 9, 22, GREEN if ok else WHITE, RULE, 1.5, sw=0.6))
    for i, (b, v) in enumerate(zip(base, var)):
        if b != v:
            e.append(rect(507 + i * 11, 48, 11, 76, "none", PLUM, 2, sw=1.6))
    e.append(text(728, 145, "boxed = discordant: only these carry information", 11.5, PLUM))
    tx, ty = 480, 170
    cells = [("both solve", "ignored", GREY_L), ("base only: b", "", PLUM_L), ("variant only: c", "", GREEN_L), ("both fail", "ignored", GREY_L)]
    for i, (t, s, f) in enumerate(cells):
        x = tx + (i % 2) * 150
        y = ty + (i // 2) * 56
        e.append(box(x, y, 145, 52, t, s or None, fill=f, fs=12.5, sfs=11))
    e.append(text(800, 190, "exact McNemar test:", 12.5, INK, "start", "bold"))
    e.append(text(800, 210, "is b vs c a", 12, MUTED, "start"))
    e.append(text(800, 228, "fair coin flip?", 12, MUTED, "start"))
    e.append(text(800, 256, "50 → 25 actions:", 12, INK, "start"))
    e.append(text(800, 274, "b = 21, c = 76", 12, INK, "start"))
    e.append(text(800, 292, "p = 1.7e-08", 12.5, RTX_DARK, "start", "bold"))
    e.append(rect(15, 320, 470, 110, WHITE, RULE, 10, sw=1.2))
    e.append(text(35, 348, "In-loop latency (the headline number)", 14, INK, "start", "bold"))
    e.append(text(35, 372, "every chunk inference of the 400 episodes, CUDA sync\nbefore and after, first 3 dropped: 1,930–7,840 samples\nper run → p50, p95, p99", 12, MUTED, "start"))
    e.append(rect(515, 320, 470, 110, WHITE, RULE, 10, sw=1.2))
    e.append(text(535, 348, "Microbenchmark (cross-check)", 14, INK, "start", "bold"))
    e.append(text(535, 372, "the first real observation replayed back-to-back:\n10 warm-up + 100 timed calls. Runs 2–5% from in-loop;\ncompare variants within one measure, not across", 12, MUTED, "start"))
    return svg(1000, 445, *e)


def d_harness() -> str:
    e = []
    e.append(box(15, 60, 175, 150, "Workload", "lerobot-eval wrapper\nsmoke tests\nablations\n(vla/, bench/smoke)", fill=WHITE, fs=14.5, sfs=12))
    e.append(box(225, 60, 200, 150, "bench.Benchmark", "context manager\nwarm-up excluded\nhost clock + sync,\nor CUDA events", fill=GOLD_L, stroke=GOLD, fs=14.5, sfs=12))
    e.append(box(225, 245, 200, 110, "NVML thread, 50 ms", "power, temperature, clocks,\nlimit reasons; drops 590 W\nglitches (> 1.5 × cap)", fill=PLUM_L, stroke=PLUM, fs=13, sfs=11.5))
    e.append(arrow((325, 245), (325, 212), color="plum"))
    e.append(arrow((190, 135), (223, 135)))
    e.append(rect(460, 30, 260, 330, WHITE, RULE, 10, sw=1.5))
    e.append(text(590, 58, "JSON record (one per run)", 14.5, INK, weight="bold"))
    fields = ["git commit + dirty flag", "package versions, driver, kernel", "params: precision, overrides, modes", "latency p50 / p95 / p99", "+ every raw sample", "GPU telemetry summary", "success, 95% interval, per suite", "per-episode outcomes (paired test)", "peak memory, compile / TRT metrics"]
    for i, f in enumerate(fields):
        e.append(circle(482, 85 + i * 30, 3.5, RTX))
        e.append(text(494, 89 + i * 30, f, 12.5, INK, "start"))
    e.append(arrow((425, 135), (458, 135)))
    e.append(box(755, 30, 230, 80, "results/phase1/*.json", "committed with the code\nthat produced it", fill=GREEN_L, stroke=GREEN, fs=13.5, sfs=11.5, family=None))
    e.append(arrow((720, 70), (753, 70)))
    e.append(box(755, 145, 230, 100, "Analysis scripts", "summarize_results.py\ncompare_paired.py\nreport/build_figures.py", fill=WHITE, fs=13.5, sfs=11.5))
    e.append(arrow((870, 110), (870, 143)))
    e.append(box(755, 280, 230, 80, "Every chart and table", "in this report", fill=RTX_L, stroke=RTX, fs=13.5, sfs=11.5))
    e.append(arrow((870, 245), (870, 278)))
    e.append(text(500, 395, "Rule (D-012): no number in the report without a record behind it. 49 Phase 1 records, 7 Phase 0 records.", 12.5, MUTED))
    return svg(1000, 410, *e)


def d_mlx() -> str:
    e = []
    e.append(rect(15, 30, 230, 330, WHITE, RULE, 12, sw=1.2))
    e.append(text(130, 58, "lerobot, unchanged (CPU)", 14, INK, weight="bold"))
    for i, t in enumerate(["image resize + pad", "tokenizer", "state normalization", "noise from torch's RNG\n(same stream as CUDA runs)", "action post-processing"]):
        e.append(box(32, 75 + i * 55, 196, 46 if "\n" not in t else 50, None, None, fill=GREY_L, stroke=GREY_L))
        e.append(text(130, 103 + i * 55 - (6 if "\n" in t else 0), t, 12, INK))
    e.append(rect(275, 30, 420, 330, MLX_L, MLX, 12, sw=1.5))
    e.append(text(485, 58, "MLX network on the Apple GPU (vla/mlx_smolvla.py)", 14, INK, weight="bold"))
    parts = [("Vision tower + connector", "mx.compile · GELU/LayerNorm in FP32, rounded once"), ("VLM prefix → K/V cache", "mx.compile · last layer's attention/MLP skipped"),
             ("Action expert × N steps", "mx.compile per step · cross-attn K/V hoisted")]
    for i, (t, s) in enumerate(parts):
        e.append(box(295, 78 + i * 82, 380, 66, t, s, fill=WHITE, stroke=MLX, fs=13.5, sfs=11.5))
    for i in range(2):
        e.append(arrow((485, 144 + i * 82), (485, 158 + i * 82), color="mlx"))
    e.append(text(485, 340, "weights converted from the loaded policy; names mirror the checkpoint", 11.5, MUTED))
    e.append(arrow((245, 195), (273, 195)))
    e.append(rect(725, 30, 260, 330, WHITE, RULE, 12, sw=1.2))
    e.append(text(855, 58, "Parity check", 14, INK, weight="bold"))
    e.append(text(855, 76, "vla/mlx_parity.py", 11.5, MUTED, family=MONO))
    e.append(text(745, 105, "Stage by stage against an FP32\nPyTorch reference: image features,\nprefix K/V, velocity at every step.\n\nTeacher forcing: every backend is\nfed the same x_t, so per-step error\nis isolated from the flow's\nsensitivity to rounding.\n\nPass: MLX error ≤ 1.5× PyTorch-\nnative's. Measured: ≤ 1.3×.", 12, INK, "start"))
    e.append(rect(15, 380, 970, 62, WHITE, RULE, 10, sw=1.2))
    e.append(text(500, 405, "Same config (10 steps, 50 actions): PyTorch MPS 206.5 ms → MLX eager 185.2 → compiled MLX 159.5 ms (1.29×), success 64.0% / 64.8% / 64.8%.", 12.5, INK))
    e.append(text(500, 427, "Compiling was bit-identical: the full 400-episode run reproduced 259/400 with identical per-task counts.", 12.5, MUTED))
    return svg(1000, 455, *e)


def d_roadmap() -> str:
    e = []
    cols = [
        ("Do less work", "algorithm", [("10 → 3 denoising steps", "142.6 → 70.4 ms, success flat", "adopted"),
                                        ("Execute 25 of 50 actions", "+13.8 points, same latency", "adopted"),
                                        ("Execute 10 of 50", "80.8%, 2.3× the inferences", "point")]),
        ("Launch less", "compiler", [("torch.compile + CUDA graphs", "72.9 → 43.1 ms (1.69×)", "adopted"),
                                      ("Graph-break fix", "nonzero → torch.where", "adopted"),
                                      ("max-autotune", "no faster, slower compile", "rejected")]),
        ("Cheaper math", "numerics", [("TensorRT INT8 + SmoothQuant", "27.8 ms, 77.5% (fastest)", "point"),
                                       ("W8A8 INT8 (PyTorch)", "30.7 ms, 74.0%", "point"),
                                       ("BF16 TensorRT · FP8", "1.09× end to end · ~6% error", "rejected")]),
        ("Reuse work", "caching", [("Prefix KV cache", "already on: worth 10 ms", "adopted"),
                                    ("Hoist expert K/V", "bit-identical, 0.35 ms", "point"),
                                    ("Cross-chunk cache", "impossible: bidirectional", "rejected")]),
    ]
    w, gap = 232, 14
    for i, (title, sub, items) in enumerate(cols):
        x = 15 + i * (w + gap)
        e.append(rect(x, 20, w, 50, INK, rx=10))
        e.append(text(x + w / 2, 43, title, 15, WHITE, weight="bold"))
        e.append(text(x + w / 2, 61, sub, 11.5, "#CFCBC0"))
        for j, (t, s, kind) in enumerate(items):
            y = 85 + j * 96
            if kind == "adopted":
                e.append(box(x, y, w, 84, t, s, fill=RTX_L, stroke=RTX, fs=13.5, sfs=11.5, sw=2))
            elif kind == "point":
                e.append(box(x, y, w, 84, t, s, fill=WHITE, stroke=MLX, fs=13.5, sfs=11.5, dash=True, sw=2))
            else:
                e.append(box(x, y, w, 84, t, s, fill=GREY_L, stroke=GREY_L, tc=MUTED, fs=13.5, sfs=11.5))
    y = 385
    e.append(rect(15, y, 22, 16, RTX_L, RTX, 3, sw=2))
    e.append(text(45, y + 13, "in the working configuration", 12, INK, "start"))
    e.append(rect(260, y, 22, 16, WHITE, MLX, 3, sw=2, dash=True))
    e.append(text(290, y + 13, "measured, kept as a Pareto point", 12, INK, "start"))
    e.append(rect(530, y, 22, 16, GREY_L, GREY_L, 3))
    e.append(text(560, y + 13, "measured or analysed, ruled out", 12, INK, "start"))
    e.append(text(500, 432, "Working configuration: 3 steps · 25 actions · torch.compile reduce-overhead · BF16 → 43.1 ms, 76.0% (3.3× the baseline)", 13, RTX_DARK, weight="bold"))
    return svg(1000, 450, *e)


def d_future() -> str:
    e = []
    e.append(rect(15, 30, 450, 360, WHITE, MLX, 14, sw=1.8))
    e.append(text(240, 58, "MacBook M4 Pro · 24 GB unified memory", 14.5, INK, weight="bold"))
    e.append(box(35, 80, 410, 80, "VLM planner (System 2)", "language goal → JSON subtasks, constrained decoding\nPhase 3 · future work", fill=WHITE, stroke=GREY, tc=MUTED, dash=True, fs=14, sfs=12))
    e.append(box(35, 180, 410, 80, "MuJoCo sim + camera rendering", "Phase 1: runs LIBERO for the Mac evaluation", fill=GREEN_L, stroke=GREEN, fs=14, sfs=12))
    e.append(box(35, 280, 410, 90, "SmolVLA on MLX", "Phase 1: done · 113.1 ms, 81.25% (3 steps, 10 actions)\n74.25% at 113.5 ms with 25 actions", fill=MLX_L, stroke=MLX, fs=14, sfs=12))
    e.append(rect(535, 30, 450, 360, WHITE, RTX, 14, sw=1.8))
    e.append(text(760, 58, "RTX 4050 laptop · 6 GB VRAM", 14.5, INK, weight="bold"))
    e.append(box(555, 80, 410, 80, "Optimized SmolVLA (System 1)", "Phase 1: done · 43.1 ms, 76.0% · fastest point 27.8 ms", fill=RTX_L, stroke=RTX, fs=14, sfs=12))
    e.append(box(555, 180, 410, 90, "CUDA MPPI controller", "batched 7-DoF rollouts, VLA chunk as sampling prior\nPhase 2 · future work", fill=WHITE, stroke=GREY, tc=MUTED, dash=True, fs=14, sfs=12))
    e.append(box(555, 290, 410, 80, "TensorRT perception", "detection, depth, segmentation · stretch goal", fill=WHITE, stroke=GREY, tc=MUTED, dash=True, fs=14, sfs=12))
    e.append(arrow((445, 112), (553, 112), color="grey", dash=True))
    e.append(text(499, 102, "subtasks", 11, MUTED))
    e.append(arrow((445, 200), (553, 140), color="grey", dash=True))
    e.append(text(500, 207, "images,\nstate", 11, MUTED))
    e.append(arrow((553, 238), (447, 238), color="grey", dash=True))
    e.append(text(499, 256, "actions", 11, MUTED))
    e.append(arrow((760, 160), (760, 178), color="grey", dash=True))
    e.append(text(500, 320, "ROS 2\nover Zenoh,\nwired LAN", 10.5, MUTED))
    e.append(text(500, 418, "Solid: delivered in this capstone (Phase 1, both machines). Dashed: the planned dual-machine stack, kept as future work (D-037).", 12.5, MUTED))
    return svg(1000, 430, *e)


DIAGRAMS = {
    "diag_loop": d_loop,
    "diag_smolvla": d_smolvla,
    "diag_flow": d_flow,
    "diag_chunking": d_chunking,
    "diag_kvcache": d_kvcache,
    "diag_compile": d_compile,
    "diag_quant": d_quant,
    "diag_trt": d_trt,
    "diag_protocol": d_protocol,
    "diag_harness": d_harness,
    "diag_mlx": d_mlx,
    "diag_roadmap": d_roadmap,
    "diag_future": d_future,
}


def main() -> None:
    import cairosvg

    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, fn in DIAGRAMS.items():
        s = fn()
        (FIGURES / f"{name}.svg").write_text(s)
        cairosvg.svg2png(bytestring=s.encode(), write_to=str(FIGURES / f"{name}.png"), scale=2)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
