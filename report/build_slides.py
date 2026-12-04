"""Build the SixGig Phase 1 capstone deck (16:9 PowerPoint) from the committed figures.

Run from the repository root with the report venv (python-pptx, Pillow):

    ~/.venvs/sixgig-report/bin/python report/build_slides.py

It reads the PNG charts and diagrams in report/figures/ (built by
report/build_figures.py and report/build_diagrams.py) and writes
report/SixGig_Phase1_presentation.pptx. The 12 main slides carry speaker notes
timed for a 7-minute talk; the appendix holds backup slides for Q&A.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

REPORT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPORT))

from style import BG, FIGURES, INK, MLX, MUTED, PANEL, RTX, RTX_DARK, RULE  # noqa: E402

OUT = REPORT / "SixGig_Phase1_presentation.pptx"

SLIDE_W, SLIDE_H = 13.333, 7.5
M = 0.5  # outer margin (in)
CONTENT_W = SLIDE_W - 2 * M
TOP = 1.4  # first content y below the title rule
BOTTOM = 6.4  # last content y above the source line
SERIF, SANS, MONO = "Georgia", "Arial", "Consolas"
FOOTER_TEXT = "SixGig · HPC Capstone · Phase 1"


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color.lstrip("#"))


# --------------------------------------------------------------------------- helpers


def new_slide(prs: Presentation):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(BG)
    return slide


def _style_run(run, size, color=INK, font=SANS, bold=False, italic=False):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.color.rgb = rgb(color)
    run.font.bold = bold
    run.font.italic = italic


def add_text(slide, x, y, w, h, text, size=16, color=INK, font=SANS, bold=False,
             italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, name=None):
    """Single- or multi-paragraph text box (paragraphs split on newlines)."""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _style_run(p.add_run(), size, color, font, bold, italic)
        p.runs[0].text = line
    return box


def add_title(slide, title, size=30):
    """Serif title plus the thin clay accent rule beneath it."""
    add_text(slide, M, 0.42, CONTENT_W, 0.72, title, size=size, font=SERIF,
             anchor=MSO_ANCHOR.BOTTOM, name="title")
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(1.2),
                                 Inches(1.6), Inches(0.045))
    bar.name = "accent"
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(RTX)
    bar.line.fill.background()


def _bulletize(p, indent=0.26, color=RTX):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Emu(Inches(indent))))
    pPr.set("indent", str(-Emu(Inches(indent))))
    clr = pPr.makeelement(qn("a:buClr"), {})
    srgb = clr.makeelement(qn("a:srgbClr"), {"val": color.lstrip("#")})
    clr.append(srgb)
    pPr.append(clr)
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": SANS}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def add_bullets(slide, x, y, w, h, items, size=16, space=8, heading=None,
                heading_color=RTX_DARK):
    """Bulleted list (≤ 6 items). Items may be strings or (bold_lead, rest) tuples."""
    assert len(items) <= 6, "keep bullet lists to six items"
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = "bullets"
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    first = True
    if heading:
        p = tf.paragraphs[0]
        _style_run(p.add_run(), size + 2, heading_color, SANS, bold=True)
        p.runs[0].text = heading
        p.space_after = Pt(4)
        first = False
    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_before = Pt(space)
        lead, rest = item if isinstance(item, tuple) else ("", item)
        if lead:
            r = p.add_run()
            _style_run(r, size, INK, SANS, bold=True)
            r.text = lead + " "
        r = p.add_run()
        _style_run(r, size, INK, SANS)
        r.text = rest
        _bulletize(p)
    return box


def add_image_fit(slide, name, x, y, w, h, valign="middle", halign="center"):
    """Place figures/<name>.png inside the box, aspect ratio preserved, centred."""
    path = FIGURES / f"{name}.png"
    with Image.open(path) as im:
        px_w, px_h = im.size
    scale = min(w / px_w, h / px_h)
    iw, ih = px_w * scale, px_h * scale
    ix = x + {"left": 0, "center": (w - iw) / 2, "right": w - iw}[halign]
    iy = y + {"top": 0, "middle": (h - ih) / 2, "bottom": h - ih}[valign]
    pic = slide.shapes.add_picture(str(path), Inches(ix), Inches(iy), Inches(iw), Inches(ih))
    pic.name = f"fig:{name}"
    return pic


def add_keynums(slide, x, y, w, h, items, gap=0.2, num_size=30, cap_size=12):
    """Row of key-number callouts: large bold clay number over a small caption."""
    n = len(items)
    bw = (w - gap * (n - 1)) / n
    for i, (num, cap) in enumerate(items):
        box = slide.shapes.add_textbox(Inches(x + i * (bw + gap)), Inches(y), Inches(bw), Inches(h))
        box.name = "keynum"
        box.fill.solid()
        box.fill.fore_color.rgb = rgb(PANEL)
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = Inches(0.12)
        p = tf.paragraphs[0]
        _style_run(p.add_run(), num_size, RTX, SANS, bold=True)
        p.runs[0].text = num
        p2 = tf.add_paragraph()
        p2.space_before = Pt(2)
        _style_run(p2.add_run(), cap_size, MUTED, SANS)
        p2.runs[0].text = cap


def add_footer(slide, number, source=None):
    if source:
        add_text(slide, M, 6.5, CONTENT_W, 0.26, f"Source: {source}", size=9, color=MUTED,
                 name="source")
    add_text(slide, M, 6.82, 6.0, 0.28, FOOTER_TEXT, size=10, color=MUTED, name="footer")
    add_text(slide, SLIDE_W - M - 1.0, 6.82, 1.0, 0.28, str(number), size=10, color=MUTED,
             align=PP_ALIGN.RIGHT, name="footer")


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = " ".join(text.split())


def add_table(slide, x, y, w, rows, col_w, row_h, size=12):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(sum(row_h)))
    shape.name = "table"
    table = shape.table
    for j, cw in enumerate(col_w):
        table.columns[j].width = Inches(cw)
    for i, (row, rh) in enumerate(zip(rows, row_h)):
        table.rows[i].height = Inches(rh)
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb((RTX, MLX)[j] if i == 0 else (PANEL if i % 2 else BG))
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            _style_run(p.add_run(), size, BG if i == 0 else INK, SANS, bold=i == 0)
            p.runs[0].text = text
    return shape


# --------------------------------------------------------------------------- main slides


def slide_title(prs):
    s = new_slide(prs)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(1.0), Inches(0.09), Inches(2.6))
    bar.name = "accent"
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(RTX)
    bar.line.fill.background()
    add_text(s, 0.85, 0.95, 11.9, 1.0, "SixGig: real-time robot AI inside 6 GB", size=40,
             font=SERIF, name="title")
    add_text(s, 0.85, 2.05, 11.9, 0.9,
             "Optimizing a vision-language-action model (SmolVLA) for an RTX 4050 laptop "
             "and an Apple M4 Pro", size=20, color=MUTED)
    add_text(s, 0.85, 3.05, 11.9, 0.45, "HPC Capstone · Phase 1 · December 2026", size=16,
             color=RTX_DARK, bold=True)
    add_keynums(s, M, 4.3, CONTENT_W, 1.75, [
        ("3.3×", "faster working configuration\n142.6 → 43.1 ms per action chunk"),
        ("+12.5 pts", "task success\n63.5% → 76.0%"),
        ("5.1×", "fastest measured point\n27.8 ms at 77.5% success"),
        ("400", "LIBERO episodes per configuration,\npaired tests"),
    ], num_size=34, cap_size=13)
    add_notes(s, """
        Good morning. We are presenting SixGig, our HPC capstone. The question is simple:
        how fast can a robot foundation model run on a laptop GPU with only six gigabytes of
        memory, without getting worse at its job? In Phase 1 we made our working configuration
        three point three times faster, and it also succeeds on twelve and a half points more
        tasks. Every claim rests on four hundred paired episodes per configuration.
    """)


def slide_problem(prs, n):
    s = new_slide(prs)
    add_title(s, "The problem: a robot policy on a 6 GB laptop GPU")
    add_bullets(s, M, TOP, 4.85, BOTTOM - TOP, [
        "A VLA maps camera images + a language instruction to robot actions",
        "SmolVLA (~450M params) predicts 50 actions per call: a “chunk”",
        "A new chunk must arrive before the old one runs out: latency limits control rate",
        "RTX 4050 Laptop GPU: 6 GB VRAM and a 60 W power cap",
        ("Objective:", "cut chunk latency without losing LIBERO success, "
                       "proven by a reproducible benchmark"),
    ], size=16, space=10)
    add_image_fit(s, "diag_loop", 5.55, TOP, SLIDE_W - M - 5.55, BOTTOM - TOP)
    add_footer(s, n, "D-002 flagship scope, D-004 small VLA models, D-021 SmolVLA LIBERO checkpoint")
    add_notes(s, """
        A vision-language-action model looks at camera images, reads an instruction, and
        outputs robot actions. SmolVLA, with about four hundred and fifty million parameters,
        predicts fifty actions per call, which we call a chunk. The robot needs the next chunk
        before the current one runs out, so latency directly limits the control rate. Our
        target is an RTX 4050 laptop GPU with six gigabytes and a sixty watt cap. The goal is
        minimum latency with no loss in task success.
    """)


def slide_setup(prs, n):
    s = new_slide(prs)
    add_title(s, "Setup and method: two machines, one benchmark")
    rows = [
        ["RTX laptop", "MacBook M4 Pro"],
        ["i7-12650H · RTX 4050 Laptop, 6 GB", "Apple M4 Pro, 24 GB unified memory"],
        ["sm_89 · 60 W power cap", "MLX 0.32.4 · PyTorch MPS"],
        ["CUDA 12.6 · PyTorch 2.14.1 · TensorRT 11.4", "—"],
        ["Measured: 22.4 TFLOPS BF16 GEMM, 172 GB/s", "Measured: ~5.3 TFLOPS BF16 matmul (MLX)"],
    ]
    add_table(s, M, TOP, 6.3, rows, [3.25, 3.05], [0.36, 0.36, 0.36, 0.36, 0.5], size=12)
    add_bullets(s, M, 3.55, 6.3, BOTTOM - 3.55, [
        "LIBERO: 4 suites × 10 tasks × 10 seeds = 400 episodes per configuration",
        "Latency: in-loop p50 per chunk, CUDA-synchronized, thousands of samples",
        "Success compared episode-by-episode with an exact McNemar test",
        "Every number is a committed JSON record: git commit, versions, GPU telemetry",
    ], size=14, space=7)
    add_image_fit(s, "diag_protocol", 7.05, TOP, SLIDE_W - M - 7.05, BOTTOM - TOP)
    add_footer(s, n, "D-006, D-009, D-012 benchmark discipline, D-016 harness, D-023, D-026 McNemar; "
                     "results/phase0/* records")
    add_notes(s, """
        We used two machines: the RTX laptop for CUDA work, and an M4 Pro MacBook for Apple's
        MLX. Phase 0 measured each machine's real ceilings, such as twenty-two TFLOPS of BF16
        on the RTX. We evaluate on LIBERO: four suites, ten tasks, ten seeds, so four hundred
        episodes per configuration. Latency is the median per chunk, measured inside the control
        loop. Success is compared episode by episode with an exact McNemar test, and every
        number is a committed JSON record.
    """)


def slide_baseline(prs, n):
    s = new_slide(prs)
    add_title(s, "Baseline and where the time goes")
    left_w = 6.55
    add_keynums(s, M, TOP, left_w, 1.15, [
        ("63.5%", "LIBERO success"), ("142.6 ms", "per action chunk"), ("923 MiB", "peak memory"),
    ], num_size=26, cap_size=12)
    add_bullets(s, M, 2.7, left_w, BOTTOM - 2.7, [
        "Checkpoint as stored (BF16 + FP32 projections) is fastest of 4 precision modes",
        "FP32: 1.46× slower and 2× the memory; FP16: no gain",
        ("Vision tower:", "two 512×512 camera images"),
        ("VLM prefix:", "177 tokens, run once per chunk"),
        ("Action expert:", "run once per denoising step"),
    ], size=15, space=7)
    # Two wide figures stacked in the right column, sized to share its height.
    rx = M + left_w + 0.3
    rw = SLIDE_W - M - rx
    add_image_fit(s, "diag_smolvla", rx, TOP, rw, 2.95, valign="top")
    add_image_fit(s, "breakdown", rx, TOP + 3.05, rw, BOTTOM - TOP - 3.05, valign="top")
    add_footer(s, n, "D-021, D-022 precision modes; smolvla_libero_eval_{native,fp16,tf32,fp32}, "
                     "smolvla_chunk_latency_* records")
    add_notes(s, """
        The baseline solves sixty-three and a half percent of episodes at one hundred and
        forty-three milliseconds per chunk, using about nine hundred megabytes. We first
        tested precision. The checkpoint as stored, mostly BF16, was fastest; FP32 was one and
        a half times slower, and FP16 gave nothing. The time splits into three stages: a vision
        tower over two images, a language-model prefix computed once per chunk, and an action
        expert that runs once per denoising step.
    """)


def slide_lever1(prs, n):
    s = new_slide(prs)
    add_title(s, "Lever 1 — do less work: fewer steps, shorter execution")
    col_w = (CONTENT_W - 0.3) / 2
    xs = (M, M + col_w + 0.3)
    add_image_fit(s, "steps", xs[0], TOP, col_w, 2.3, valign="top")
    add_image_fit(s, "action_steps", xs[1], TOP, col_w, 2.3, valign="top")
    add_bullets(s, xs[0], 3.85, col_w, BOTTOM - 3.85, [
        ("10 → 3 denoising steps:", "142.6 → 70.4 ms (2.03×)"),
        "Success unchanged (paired p = 0.89)",
        "Latency = 41 ms fixed + 10.2 ms per step",
    ], size=15, heading="Flow-matching steps")
    add_bullets(s, xs[1], 3.85, col_w, BOTTOM - 3.85, [
        ("Execute 25 of 50 actions:", "63.0% → 76.8% (p = 1.7e-08)"),
        "Same per-chunk latency — only re-planning more often",
        "10 actions: 80.8%, but 2.3× more inferences; not better than 25 (p = 0.064)",
    ], size=15, heading="Actions executed per chunk")
    add_footer(s, n, "D-025 three steps, D-026, D-028 25 actions; *_num_steps{2,3,5}, "
                     "*_num_steps3_n_action_steps{10,25} records")
    add_notes(s, """
        Our first lever was to do less work. SmolVLA generates actions with flow matching, ten
        denoising steps by default. Three steps halved latency to seventy milliseconds with no
        change in success. Latency is a fixed forty-one milliseconds plus about ten per step.
        Next, instead of executing all fifty actions, we re-plan after twenty-five. That raised
        success from sixty-three to seventy-seven percent, highly significant, at the same
        latency per chunk.
    """)


def slide_lever2(prs, n):
    s = new_slide(prs)
    add_title(s, "Lever 2 — launch less: torch.compile + CUDA graphs")
    left_w = 4.95
    add_keynums(s, M, TOP, left_w, 1.3, [("1.69×", "72.9 → 43.1 ms in the loop · success 76.0% (p = 0.78)")],
                num_size=36, cap_size=13)
    add_bullets(s, M, 2.9, left_w, BOTTOM - 2.9, [
        "One graph break: boolean-mask indexing → nonzero",
        "Rewritten with torch.where → 0 graph breaks",
        "Tail tightens: p99 − p50 falls from 4.1 to 1.0 ms",
        "All compile modes within 1.5 ms: the chunk is GPU-bound, not launch-bound",
    ], size=15, space=9)
    add_image_fit(s, "diag_compile", M + left_w + 0.3, TOP, SLIDE_W - 2 * M - left_w - 0.3, BOTTOM - TOP)
    add_footer(s, n, "D-029 torch.compile reduce-overhead; *_n_action_steps25_compile_reduce_overhead records")
    add_notes(s, """
        The second lever was to launch less. With torch dot compile in reduce-overhead mode, the
        whole chunk is captured into CUDA graphs. We removed the one graph break by replacing
        boolean-mask indexing with torch dot where. In-loop latency fell from seventy-three to
        forty-three milliseconds, one point seven times faster, with success unchanged, and the
        tail shrank to one millisecond. All compile modes landed within one and a half
        milliseconds, so the chunk is now GPU-bound.
    """)


def slide_lever3(prs, n):
    s = new_slide(prs)
    add_title(s, "Lever 3 — cheaper math: INT8 and TensorRT")
    left_w = 5.6
    add_bullets(s, M, TOP, left_w, BOTTOM - TOP, [
        ("W8A8 INT8", "(our PyTorch module): 30.7 ms, 74.0% (p = 0.31)"),
        ("TensorRT INT8 vision + SmoothQuant", "(638 calibration images): 27.8 ms, "
                                               "77.5% (p = 0.43) — 5.1× baseline"),
        "INT8 pays only when compute-bound: vision 1.8×, prefix 1.35×, expert 0.91×",
        "BF16 TensorRT: +4% per image (tower at ~83% of the BF16 roof); 39.6 ms, 74.75% end to end",
        "FP8 rejected: ~6% feature error",
        ("Kept compiled BF16:", "INT8 drifts 8.0 mm per chunk vs 2.4 mm for BF16; the test misses drops < ~6 pts"),
    ], size=14, space=8)
    rx = M + left_w + 0.3
    rw = SLIDE_W - M - rx
    q = add_image_fit(s, "quantization", rx, TOP, rw, 2.75, valign="top")
    ry = TOP + q.height / 914400 + 0.12
    add_image_fit(s, "roofline", rx, ry, rw, BOTTOM - ry, valign="top")
    add_footer(s, n, "D-032 W8A8, D-035 TensorRT INT8 + SmoothQuant, D-038 drift; *_w8a8_*, *_trt_vision_*, "
                     "smolvla_vision_trt_*, smolvla_action_drift records")
    add_notes(s, """
        The third lever was cheaper math. Our own W8A8 INT8 module reached thirty-one
        milliseconds. A TensorRT INT8 vision tower, calibrated with SmoothQuant on six hundred
        and thirty-eight LIBERO images, reached twenty-eight milliseconds, five times faster
        than baseline. INT8 only helps compute-bound stages: the vision tower gains one point
        eight times, while the small action expert slows down. A BF16 engine gained only nine
        percent end to end. We kept BF16 as the working configuration, because INT8 moves the
        commanded hand position about eight millimetres per chunk away from a full-precision
        reference, against two for BF16, and our test cannot see small drops in success.
    """)


def slide_lever4(prs, n):
    s = new_slide(prs)
    add_title(s, "Lever 4 — reuse work: the prefix KV cache")
    left_w = 4.75
    add_keynums(s, M, TOP, left_w, 1.3, [("10.0 ms", "saved by lerobot's in-chunk prefix cache "
                                                     "(compiled: 50.0 → 40.0 ms)")],
                num_size=34, cap_size=13)
    add_bullets(s, M, 2.9, left_w, BOTTOM - 2.9, [
        "lerobot already caches the 177-token prefix K/V within a chunk",
        "Nothing can be cached across chunks: image and language tokens attend to each other",
        "So every K/V depends on the new camera frames",
        "Hoisting the expert's repeated K/V projections: bit-identical, saves only 0.35 ms",
    ], size=15, space=9)
    add_image_fit(s, "diag_kvcache", M + left_w + 0.3, TOP, SLIDE_W - 2 * M - left_w - 0.3, BOTTOM - TOP)
    add_footer(s, n, "D-036 prefix caching; smolvla_prefix_cache_{cache,nocache,hoist}_num_steps3* records")
    add_notes(s, """
        The fourth lever was reusing work. lerobot already caches the keys and values of the
        one hundred and seventy-seven token prefix within a chunk; we measured that this saves
        ten milliseconds when compiled. Could we cache across chunks? No: image and language
        tokens attend to each other, so every cached value depends on the new camera frames.
        Hoisting the expert's repeated projections is bit-identical, but saves only a third of
        a millisecond.
    """)


def slide_result(prs, n):
    s = new_slide(prs)
    add_title(s, "Result: step by step")
    side = 2.2
    img = add_image_fit(s, "waterfall", M + side + 0.2, TOP, CONTENT_W - 2 * (side + 0.2), 4.5,
                        valign="top")
    add_keynums(s, M, 2.4, side, 1.6, [("142.6 ms", "baseline\n63.5% success")], num_size=26)
    add_keynums(s, SLIDE_W - M - side, 2.4, side, 1.6, [("43.1 ms", "working config\n76.0% success")],
                num_size=26)
    cap_y = TOP + img.height / 914400 + 0.1
    add_text(s, M, cap_y, CONTENT_W, BOTTOM - cap_y,
             "Working config: 3 steps · 25 actions · torch.compile · BF16 → 43.1 ms, 76.0% "
             "(under one 20 Hz control tick)",
             size=14, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_footer(s, n, "D-025, D-028, D-029; smolvla_chunk_latency_* / smolvla_libero_eval_* "
                     "records for each step")
    add_notes(s, """
        Here is the whole path. Three denoising steps halved latency. Executing twenty-five
        actions raised success. Compilation took us to forty-three milliseconds. So the working
        configuration is three steps, twenty-five actions, compiled, in BF16: forty-three point
        one milliseconds and seventy-six percent success. That is under fifty milliseconds, so
        a fresh chunk fits inside one twenty hertz control tick. The INT8 points are faster
        still, but we keep them as measured options.
    """)


def slide_pareto(prs, n):
    s = new_slide(prs)
    add_title(s, "Pareto frontier on both machines")
    side = 2.1
    img = add_image_fit(s, "pareto_latency", M + side + 0.2, TOP, CONTENT_W - 2 * (side + 0.2), 4.5,
                        valign="top")
    add_keynums(s, M, 2.4, side, 1.6, [("27.8 ms", "TensorRT INT8\n77.5% success")], num_size=26)
    add_keynums(s, SLIDE_W - M - side, 2.4, side, 1.6, [("80.8%", "3 steps + 10 actions\n73.1 ms")],
                num_size=26)
    cap_y = TOP + img.height / 914400 + 0.1
    add_text(s, M, cap_y, CONTENT_W, BOTTOM - cap_y,
             "No configuration is better on both axes than TensorRT INT8 (27.8 ms, 77.5%) or "
             "3 steps + 10 actions (73.1 ms, 80.8%). All configurations use < 1/3 of the 6 GB "
             "VRAM (see appendix).", size=14, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_footer(s, n, "D-026, D-032, D-035; all smolvla_chunk_latency_* and smolvla_libero_eval_* "
                     "records (RTX and M4 Pro)")
    add_notes(s, """
        This plot shows every configuration on both machines, latency against success. Two
        points form the frontier. TensorRT INT8 is the fastest, at twenty-eight milliseconds
        and seventy-seven and a half percent. Three steps with ten executed actions is the most
        successful, at almost eighty-one percent. Everything else is dominated by one of them.
        Memory was never the constraint: every configuration uses less than a third of the six
        gigabytes.
    """)


def slide_platforms(prs, n):
    s = new_slide(prs)
    add_title(s, "Two platforms: CUDA vs MLX")
    left_w = 6.2
    img = add_image_fit(s, "machines", M, TOP, left_w, 3.0, valign="top")
    ky = TOP + img.height / 914400 + 0.3
    add_keynums(s, M, ky, left_w, 1.3, [
        ("1.29×", "compiled MLX vs PyTorch MPS"),
        ("81.25%", "best Mac point, 113.1 ms"),
        ("2.6×", "compiled RTX vs matching MLX"),
    ], num_size=24, cap_size=11)
    rx = M + left_w + 0.3
    add_bullets(s, rx, TOP, SLIDE_W - M - rx, BOTTOM - TOP, [
        "We ported SmolVLA to MLX (vision, VLM, action expert, Euler loop); "
        "stage parity ≤ 1.3× PyTorch's own BF16 error",
        "Same config: PyTorch MPS 206.5 ms → compiled MLX 159.5 ms (1.29×); "
        "success bit-identical to eager MLX (259/400)",
        "Best Mac point: 3 steps + 10 actions, 81.25% at 113.1 ms",
        "No paired success difference between machines at any matched config (p = 0.22–0.88)",
        "At matched configs, eager RTX is 1.1–1.7× faster than compiled MLX "
        "(1.12× at 10 steps, ~1.55× at the 3-step configs)",
        "The compiled RTX working config is 2.6× faster than the matching MLX run "
        "(43.1 vs 113.5 ms)",
    ], size=14, space=7)
    add_footer(s, n, "D-011, D-030 MLX port, D-033; *_mlx_native*, *_mps_native records")
    add_notes(s, """
        We also ported the network to Apple's MLX, checking every stage against PyTorch.
        Compiled MLX is one point three times faster than PyTorch on Metal at the same
        configuration. The best Mac point reaches eighty-one percent at one hundred and thirteen
        milliseconds. Success never differed significantly between the machines. On speed, the
        RTX in eager mode is up to one point seven times faster than compiled MLX, and the
        compiled RTX working configuration is two point six times faster.
    """)


def slide_conclusions(prs, n):
    s = new_slide(prs)
    add_title(s, "Conclusions, lessons and future work")
    col_w = (CONTENT_W - 0.4) / 2
    add_bullets(s, M, TOP, col_w, BOTTOM - TOP, [
        "Algorithmic changes gave the largest single gains — and the only success gain",
        "Compilation removed launch overhead; the chunk is now compute-bound "
        "(vision tower ~80% of BF16 roof)",
        "Low precision helps only compute-bound stages, and needs calibration (SmoothQuant)",
        "Measure success with paired tests: independent confidence intervals hide real effects",
        "The laptop GPU is power-limited (60 W cap): report results as power-limited",
    ], size=15, space=9, heading="What we learned")
    rx = M + col_w + 0.4
    add_text(s, rx, TOP, col_w, 0.4, "Future work", size=17, color=RTX_DARK, bold=True)
    img = add_image_fit(s, "diag_future", rx, TOP + 0.5, col_w, 2.45, valign="top")
    by = TOP + 0.5 + img.height / 914400 + 0.1
    add_bullets(s, rx, by, col_w, BOTTOM - by, [
        ("Phase 2:", "CUDA MPPI controller using the VLA chunk as a sampling prior"),
        ("Phase 3:", "dual-machine stack over ROS 2 / Zenoh, MLX VLM planner"),
        "Asynchronous chunking + compiled 10-action configuration",
        "Trim 28 padded language tokens",
    ], size=14, space=5)
    add_footer(s, n, "D-025 – D-036; docs/plan.md phases 2–3")
    add_notes(s, """
        Four lessons. Algorithmic changes gave the biggest gains, and the only gain in success.
        Compilation removed launch overhead, leaving a compute-bound chunk. Low precision helps
        only compute-bound stages, and it needs calibration. Paired tests reveal effects that
        separate confidence intervals hide. Next, Phase 2 builds a CUDA MPPI controller that
        uses the model's chunk as a sampling prior, and Phase 3 connects both machines over
        ROS 2. Thank you; we welcome your questions.
    """)


# --------------------------------------------------------------------------- appendix

APPENDIX = [
    ("Optimization map", "diag_roadmap",
     "Four levers — do less, launch less, cheaper math, reuse work — each measured on 400 episodes.",
     "D-025 – D-036"),
    ("Roofline", "roofline",
     "After compilation the vision tower sits near the BF16 roof: compute-bound, so only lower "
     "precision can speed it up.", "D-032, D-035; Phase 0 torch_matmul_*, cuda_saxpy records"),
    ("Paired tests for every step", "paired",
     "Only executing fewer actions per chunk changes success significantly (50 → 25: p = 1.7e-08).",
     "D-026 McNemar; report/figures/paired.json"),
    ("Latency distributions and tail", "latency_dist",
     "CUDA graphs tighten the tail: p99 − p50 falls from 4.1 to 1.0 ms.",
     "D-012, D-029; smolvla_chunk_latency_* records"),
    ("Pareto vs memory", "pareto_memory",
     "Every configuration uses less than a third of the 6 GB VRAM; memory never bound us.",
     "smolvla_chunk_latency_* records (peak memory)"),
    ("Success by suite", "suites",
     "Executing 25 actions lifts all four LIBERO suites; LIBERO-10 (long horizon) stays hardest.",
     "smolvla_libero_eval_* records (by_suite)"),
    ("Precision baseline", "precision",
     "The checkpoint as stored is fastest; FP32 is 1.46× slower with 2× memory; FP16 gains nothing.",
     "D-022; smolvla_{libero_eval,chunk_latency}_{native,fp16,tf32,fp32} records"),
    ("Phase 0 hardware measurements", "hardware",
     "Measured ceilings on the 60 W RTX 4050 Laptop: 22.4 TFLOPS BF16 GEMM, 172 GB/s.",
     "D-012; results/phase0/* records"),
    ("TensorRT INT8 pipeline", "diag_trt",
     "Vision tower exported to TensorRT INT8 with SmoothQuant; static scales from 638 LIBERO images.",
     "D-035; smolvla_vision_trt_* records"),
    ("INT8 and SmoothQuant explained", "diag_quant",
     "SmoothQuant shifts activation outliers into the weights so both quantize well to INT8.",
     "D-032, D-035"),
    ("Flow matching steps", "diag_flow",
     "Fewer Euler steps of the flow: 10 → 3 halves latency (2.03×) with success unchanged (p = 0.89).",
     "D-025; *_num_steps* records"),
    ("Action chunking", "diag_chunking",
     "Executing 25 of 50 actions raises success 63.0% → 76.8% at the same per-chunk latency.",
     "D-028; *_n_action_steps* records"),
    ("Compile modes", "compile_modes",
     "All compile modes land within 1.5 ms: the chunk is GPU-bound, not launch-bound.",
     "D-029; docs/progress.md (2026-11-30, optimization 5)"),
    ("Prefix-cache ablation", "prefix_cache",
     "The in-chunk prefix cache is worth 10.0 ms compiled; hoisting expert K/V saves only 0.35 ms.",
     "D-036; smolvla_prefix_cache_* records"),
    ("MLX port and parity", "diag_mlx",
     "Stage-by-stage parity: MLX error stays within 1.3× of PyTorch's own BF16 error.",
     "D-030; *_mlx_native* records"),
    ("Benchmark harness", "diag_harness",
     "Every number is a committed JSON record with git commit, versions and GPU telemetry.",
     "D-012, D-016, D-023"),
]

REPRODUCE = """\
conda env create -f env/linux-64.yml && conda activate sixgig
python scripts/setup_libero.py
python -m vla.libero_eval --precision native                       # baseline, 400 episodes
python -m vla.libero_eval --precision native \\
    --policy-override num_steps=3 --policy-override n_action_steps=25 \\
    --compile reduce-overhead                                      # working configuration
python -m vla.libero_eval ... --trt-vision int8 --compile reduce-overhead   # fastest point
python -m vla.action_drift measure --obs build/drift/obs_seed2000.pt       # drift vs FP32
python scripts/compare_paired.py BASE.json VARIANT.json           # McNemar test
python report/build_figures.py && python report/build_diagrams.py # every chart in this deck"""


def slide_divider(prs, n):
    s = new_slide(prs)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(M), Inches(3.0), Inches(0.09), Inches(1.5))
    bar.name = "accent"
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(RTX)
    bar.line.fill.background()
    add_text(s, 0.85, 2.95, 11.5, 0.9, "Appendix — backup for Q&A", size=36, font=SERIF, name="title")
    add_text(s, 0.85, 3.85, 11.5, 0.6, "A1–A17: figures, ablations and how to reproduce every number",
             size=18, color=MUTED)
    add_footer(s, n)


def slide_appendix(prs, n, idx, title, fig, takeaway, source):
    s = new_slide(prs)
    add_title(s, f"A{idx} · {title}", size=28)
    add_text(s, M, TOP, CONTENT_W, 0.45, takeaway, size=16, color=RTX_DARK, bold=True)
    add_image_fit(s, fig, M, TOP + 0.6, CONTENT_W, BOTTOM - TOP - 0.6)
    add_footer(s, n, source)


def slide_reproduce(prs, n, idx):
    s = new_slide(prs)
    add_title(s, f"A{idx} · Reproduce it", size=28)
    add_text(s, M, TOP, CONTENT_W, 0.45,
             "One conda env, three commands per configuration, one paired test — every chart is rebuilt "
             "from the committed records.", size=16, color=RTX_DARK, bold=True)
    box = add_text(s, M, 2.1, CONTENT_W, 3.9, REPRODUCE, size=13, font=MONO, name="code")
    box.fill.solid()
    box.fill.fore_color.rgb = rgb(PANEL)
    box.line.color.rgb = rgb(RULE)
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.25)
    for p in tf.paragraphs:
        p.space_after = Pt(3)
    add_footer(s, n, "docs/commands.md; D-007, D-008, D-023, D-024, D-026")


# --------------------------------------------------------------------------- build


def build() -> Path:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    slide_title(prs)
    main = [slide_problem, slide_setup, slide_baseline, slide_lever1, slide_lever2, slide_lever3,
            slide_lever4, slide_result, slide_pareto, slide_platforms, slide_conclusions]
    for fn in main:
        fn(prs, len(prs.slides) + 1)
    slide_divider(prs, len(prs.slides) + 1)
    for i, spec in enumerate(APPENDIX, start=1):
        slide_appendix(prs, len(prs.slides) + 1, i, *spec)
    slide_reproduce(prs, len(prs.slides) + 1, len(APPENDIX) + 1)
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    print(f"wrote {build()}")
