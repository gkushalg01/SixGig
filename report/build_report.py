"""Build the two self-contained HTML editions of the Phase 1 report.

    python report/build_report.py

Reads report/src/report.html and report/src/style.css, embeds every figure from
report/figures/ as a data URI, numbers figures, renders the results tables from the
benchmark records, and writes:

    report/SixGig_Phase1_Report.html            technical edition
    report/SixGig_Phase1_Report_Explained.html  newcomer edition (adds explanations,
                                                 hover definitions and a glossary)

Source markup on top of HTML:
    <!--N--> ... <!--/N-->     newcomer edition only
    <!--T--> ... <!--/T-->     technical edition only
    [[term|definition]]        hover definition in the newcomer edition, plain text otherwise
    <figure data-fig="name">   figure from report/figures/name.svg, numbered automatically
    <a class="figref" data-fig="name"></a>   becomes "Figure N"
    {{toc}}, {{table:results}}, {{table:records}}
Run report/build_figures.py and report/build_diagrams.py first.
"""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = HERE / "figures"
sys.path.insert(0, str(HERE))

import build_figures as bf  # noqa: E402  (record loading and paired tests)

EDITIONS = {
    "technical": ("SixGig_Phase1_Report.html", "Technical edition"),
    "explained": ("SixGig_Phase1_Report_Explained.html", "Newcomer edition"),
}

RTX_ROWS = ["base", "fp16", "tf32", "fp32", "s5", "s3", "s2", "a25", "a10", "comp", "trtbf16", "w8a8", "trtfc2", "trt"]
MAC_ROWS = ["mps", "mlx_eager", "mlx", "mlx_s5", "mlx_s3", "mlx_a25_10", "mlx_a25", "mlx_a10"]
PREV = {
    "fp16": "base", "tf32": "base", "fp32": "base", "s5": "base", "s3": "base", "s2": "base", "a25": "s3", "a10": "a25",
    "comp": "a25", "w8a8": "comp", "trt": "comp", "trtfc2": "comp", "trtbf16": "comp", "mlx_eager": "mps", "mlx": "mps", "mlx_s5": "mlx",
    "mlx_s3": "mlx", "mlx_a25_10": "mlx", "mlx_a25": "mlx_s3", "mlx_a10": "mlx_a25",
}
VS = {
    "base": "baseline", "s3": "3 steps", "a25": "3 steps + 25 act.", "comp": "working config", "mps": "MPS",
    "mlx": "MLX compiled", "mlx_s3": "MLX 3 steps", "mlx_a25": "MLX 3 steps + 25 act.",
}
LABEL = {
    "base": "Baseline: checkpoint as stored (BF16 + FP32 proj.), 10 steps, 50 actions, eager",
    "fp16": "FP16 precision", "tf32": "FP32 weights, TF32 matmuls", "fp32": "FP32 precision",
    "s5": "5 denoising steps", "s3": "3 denoising steps", "s2": "2 denoising steps",
    "a25": "3 steps + execute 25 actions", "a10": "3 steps + execute 10 actions",
    "comp": "3 steps + 25 actions + torch.compile (working configuration)",
    "w8a8": "Working config + W8A8 INT8", "trtfc2": "Working config + TensorRT INT8 vision (fc2 in BF16)",
    "trt": "Working config + TensorRT INT8 vision",
    "trtbf16": "Working config + TensorRT BF16 vision",
    "mps": "PyTorch MPS baseline (10 steps, 50 actions)", "mlx_eager": "MLX port, eager", "mlx": "MLX port, compiled",
    "mlx_s5": "MLX, 5 steps", "mlx_s3": "MLX, 3 steps", "mlx_a25_10": "MLX, 10 steps + 25 actions",
    "mlx_a25": "MLX, 3 steps + 25 actions", "mlx_a10": "MLX, 3 steps + 10 actions",
}


def svg_uri(name: str) -> str:
    data = (FIG / f"{name}.svg").read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(data).decode()


def fmt_p(p: float) -> str:
    if p >= 0.01:
        return f"{p:.2g}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10<sup>{int(e)}</sup>"


def results_table() -> str:
    rows = []
    for group, keys, base_key in [("RTX 4050 laptop · CUDA", RTX_ROWS, "base"), ("MacBook M4 Pro · MPS / MLX", MAC_ROWS, "mps")]:
        rows.append(f'<tr class="group"><td colspan="7">{group}</td></tr>')
        base = bf.PTS[base_key]
        for k in keys:
            p = bf.PTS[k]
            if k in PREV:
                lost, gained, pv = bf._paired(PREV[k], k)
                paired = f"vs {html.escape(VS[PREV[k]])}: −{lost} / +{gained}, p = {fmt_p(pv)}"
            else:
                paired = "reference"
            mem = f"{p.mem:,.0f}" + ("*" if p.mem_kind != "peak" else "")
            cls = ' class="hl"' if k in ("comp", "trt", "a10", "mlx_a10") else ""
            rows.append(
                f"<tr{cls}><td>{html.escape(LABEL[k])}</td>"
                f'<td class="r">{p.success:.2f}%<br><span style="color:#6B6A64">{p.ci[0]:.1f}–{p.ci[1]:.1f}</span></td>'
                f'<td class="r">{p.p50:.1f} / {p.p99:.1f}</td>'
                f'<td class="r">{base.p50 / p.p50:.2f}×</td>'
                f'<td class="r">{mem}</td>'
                f'<td class="r">{p.inferences:,}</td>'
                f"<td>{paired}</td></tr>"
            )
    head = ("<thead><tr><th>Configuration</th><th class=\"r\">Success<br>(95% CI)</th><th class=\"r\">In-loop p50 / p99<br>(ms)</th>"
            "<th class=\"r\">Speed-up vs<br>machine baseline</th><th class=\"r\">Peak memory<br>(MiB)</th>"
            "<th class=\"r\">Chunk<br>inferences</th><th>Paired test vs previous step<br>(episodes lost / gained)</th></tr></thead>")
    cap = ('<div class="tablecap">Every configuration evaluated on the same 400 LIBERO episodes. Speed-up is relative to the RTX baseline '
           "(142.6 ms) or the Mac's PyTorch MPS baseline (206.5 ms). Memory is the steady-state peak of the microbenchmark record "
           "(PyTorch allocator on CUDA, including the TensorRT engine and scratch; MLX peak on the Mac); *MPS reports current, not "
           "peak, memory. Highlighted rows are the working configuration and the Pareto-frontier points. Generated from the records "
           "by report/build_report.py.</div>")
    return f'<div class="tablewrap wide"><table>{head}<tbody>{"".join(rows)}</tbody></table>{cap}</div>'


def drift_table() -> str:
    rows = [("native", "PyTorch BF16, eager (the checkpoint's own floor)", None)] + [
        (bf.DRIFT_VARIANT[k], LABEL[k], k) for k in ("comp", "trtbf16", "trtfc2", "trt", "w8a8")
    ]
    out = []
    for v, label, k in rows:
        d = bf.DRIFT[v]
        pos, rot = d["chunk_pos_drift_mm"], d["chunk_rot_drift_deg"]
        p = bf.PTS[k] if k else None
        cls = ' class="hl"' if k == "comp" else ""
        out.append(
            f"<tr{cls}><td>{html.escape(label)}</td>"
            f'<td class="r">{f"{p.p50:.1f}" if p else "—"}</td>'
            f'<td class="r">{f"{p.success:.2f}%" if p else "—"}</td>'
            f'<td class="r">{100 * d["chunk_rel_error"]:.2f}%</td>'
            f'<td class="r">{pos["mean"]:.1f} / {pos["p95"]:.1f} / {pos["max"]:.0f}</td>'
            f'<td class="r">{rot["mean"]:.2f} / {rot["p95"]:.2f}</td>'
            f'<td class="r">{d["gripper_flip_pct"]:.2f}%</td>'
            f'<td class="r">{f"{p.mem:,.0f}" if p else "—"}</td></tr>'
        )
    head = ('<thead><tr><th>Configuration</th><th class="r">In-loop p50<br>(ms)</th><th class="r">Success</th>'
            '<th class="r">Chunk error<br>vs FP32</th><th class="r">Position drift per chunk<br>mean / p95 / max (mm)</th>'
            '<th class="r">Rotation drift<br>mean / p95 (°)</th><th class="r">Gripper<br>flips</th><th class="r">Peak memory<br>(MiB)</th></tr></thead>')
    n = bf.load(bf.DRIFT_PATH)["params"]["n_observations"]
    cap = (f'<div class="tablecap">Open-loop drift against an FP32 policy on {n} held-out LIBERO observations (seed 2000) with identical '
           "flow-matching noise (D-038). Drift is the offset of the commanded end-effector setpoint after the 25 executed actions, "
           "using LIBERO's OSC_POSE scaling (0.05 m and 0.5 rad per action unit per step); gripper flips are executed steps whose "
           "open/close sign differs. Generated from <code>smolvla_action_drift</code> by report/build_report.py.</div>")
    return f'<div class="tablewrap wide"><table>{head}<tbody>{"".join(out)}</tbody></table>{cap}</div>'


def records_table() -> str:
    rows = []
    for k in RTX_ROWS + MAC_ROWS:
        p = bf.PTS[k]
        files = "<br>".join(f'<a href="../{f}"><code>{html.escape(Path(f).name)}</code></a>' for f in p.files())
        rows.append(f"<tr><td>{html.escape(LABEL[k])}</td><td>{files}</td></tr>")
    return ('<div class="tablewrap wide"><table><thead><tr><th>Configuration</th><th>Records in <code>results/phase1/</code> '
            "(evaluation, then microbenchmark)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def toc(body: str) -> str:
    items = []
    for hid, inner in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', body, flags=re.S):
        label = re.sub(r"<[^>]+>", " ", inner)
        label = re.sub(r"\s+", " ", label).strip()
        items.append(f'<a href="#{hid}">{label}</a>')
    return '<nav class="toc"><div class="h">Contents</div>' + "".join(items) + "</nav>"


def render(src: str, edition: str) -> str:
    keep, drop = ("N", "T") if edition == "explained" else ("T", "N")
    src = re.sub(rf"<!--{drop}-->.*?<!--/{drop}-->", "", src, flags=re.S)
    src = re.sub(rf"<!--/?{keep}-->", "", src)

    def term(m: re.Match) -> str:
        word, tip = m.group(1), m.group(2)
        if edition == "explained":
            return f'<span class="term" tabindex="0" data-tip="{html.escape(tip, quote=True)}">{word}</span>'
        return word

    src = re.sub(r"\[\[([^|\]]+)\|([^\]]+)\]\]", term, src)

    sources = json.loads((FIG / "sources.json").read_text())
    order: dict[str, int] = {}

    def figure(m: re.Match) -> str:
        name, cls, caption = m.group(1), m.group(2) or "", m.group(3)
        order[name] = len(order) + 1
        n = order[name]
        alt = html.escape(re.sub(r"<[^>]+>", "", caption).strip(), quote=True)
        src_list = ""
        if name in sources:
            lis = "".join(
                f'<li><a href="../{f}"><code>{html.escape(f)}</code></a></li>' if f.startswith("results/") else f"<li>{html.escape(f)}</li>"
                for f in sources[name]
            )
            src_list = f'<details class="src"><summary>Data: {len(sources[name])} source(s)</summary><ul>{lis}</ul></details>'
        return (f'<figure id="fig-{name}"{cls}><img src="{svg_uri(name)}" alt="{alt}" loading="lazy">'
                f"<figcaption><b>Figure {n}.</b> {caption}</figcaption>{src_list}</figure>")

    src = re.sub(r'<figure data-fig="([^"]+)"( class="[^"]*")?>\s*<figcaption>(.*?)</figcaption>\s*</figure>', figure, src, flags=re.S)
    missing = re.findall(r'<figure data-fig="([^"]+)"', src)
    if missing:
        raise SystemExit(f"unrendered figures: {missing}")

    def figref(m: re.Match) -> str:
        name = m.group(1)
        if name not in order:
            raise SystemExit(f"figref to missing figure {name} in {edition}")
        return f'<a class="figref" href="#fig-{name}">Figure {order[name]}</a>'

    src = re.sub(r'<a class="figref" data-fig="([^"]+)"></a>', figref, src)
    src = src.replace("{{table:results}}", results_table()).replace("{{table:drift}}", drift_table()).replace("{{table:records}}", records_table())
    src = src.replace("{{toc}}", toc(src))
    return src


def main() -> None:
    src = (HERE / "src" / "report.html").read_text()
    css = (HERE / "src" / "style.css").read_text()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    today = dt.date.today().isoformat()
    script = """<script>
const links=[...document.querySelectorAll('nav.toc a')];const map=new Map(links.map(a=>[a.getAttribute('href').slice(1),a]));
const obs=new IntersectionObserver(es=>{es.forEach(e=>{if(e.isIntersecting){links.forEach(a=>a.classList.remove('active'));const a=map.get(e.target.id);if(a)a.classList.add('active');}})},{rootMargin:'-20% 0px -70% 0px'});
document.querySelectorAll('h2[id]').forEach(h=>obs.observe(h));
</script>"""
    for edition, (fname, label) in EDITIONS.items():
        body = render(src, edition)
        other = EDITIONS["explained" if edition == "technical" else "technical"]
        page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Real-time robot AI inside 6 GB · SixGig Phase 1 report ({label})</title>
<meta name="description" content="Optimizing SmolVLA for real-time inference on an RTX 4050 laptop GPU and an Apple M4 Pro.">
<style>{css}</style></head>
<body>
<div class="topbar"><div class="brand">Six<span>Gig</span> · HPC Capstone</div><div class="edition">{label} · <a href="{other[0]}">switch to {other[1].lower()}</a></div></div>
<div class="layout">
{body}
</div>
<footer class="end">Generated by <code>report/build_report.py</code> from commit <code>{commit}</code> on {today}. Every chart is drawn from the JSON records in <code>results/</code>; expand "Data" under a chart to see its sources.</footer>
{script}
</body></html>
"""
        (HERE / fname).write_text(page)
        print(f"wrote report/{fname} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
