# SixGig

SixGig is a robot manipulation stack, run entirely in simulation, that does real-time AI inference and control on a laptop RTX 4050 with 6 GB of VRAM. A MacBook M4 Pro hosts the simulator and a language-model task planner. Every performance claim is backed by a reproducible benchmark file in [`results/`](results/).

> **Status:** Phase 1 is complete and is the HPC capstone submission (D-037). On the RTX 4050 the working configuration scores 76.0% on LIBERO at 43.1 ms per action chunk (3 denoising steps, 25 executed actions, `torch.compile` with CUDA graphs), 3.3× faster than the 63.5% / 142.6 ms baseline. A TensorRT INT8 vision tower is the fastest measured point (27.8 ms, 77.5%, 5.1×), at 3.4× the BF16 floor's open-loop action drift (8.0 against 2.4 mm per chunk, D-038); TensorRT BF16 reaches 39.6 ms at 74.75%. The MLX port on the M4 Pro reaches 81.25% at 113.1 ms. Phases 2 and 3 are future work.

## Capstone deliverables (Phase 1)

| Deliverable | File |
|-------------|------|
| Report, technical edition (self-contained HTML) | [`report/SixGig_Phase1_Report.html`](report/SixGig_Phase1_Report.html) |
| Report, newcomer edition: the same report with plain-language explanations and a glossary | [`report/SixGig_Phase1_Report_Explained.html`](report/SixGig_Phase1_Report_Explained.html) |
| Presentation with speaker notes and backup slides | [`report/SixGig_Phase1_presentation.pptx`](report/SixGig_Phase1_presentation.pptx) |
| Pareto charts (success against latency and memory, both machines) | [`report/figures/pareto_latency.svg`](report/figures/pareto_latency.svg), [`report/figures/pareto_memory.svg`](report/figures/pareto_memory.svg) |
| Every chart and diagram (SVG and PNG), with the records behind each chart | [`report/figures/`](report/figures/), [`sources.json`](report/figures/sources.json) |

Every chart is built from the benchmark records in [`results/`](results/):

```bash
python3 -m venv ~/.venvs/sixgig-report && ~/.venvs/sixgig-report/bin/pip install -r report/requirements.txt
PY=~/.venvs/sixgig-report/bin/python
$PY report/build_figures.py && $PY report/build_diagrams.py && $PY report/build_report.py && $PY report/build_slides.py
```

## Quick start (RTX laptop)

```bash
conda env create -f env/linux-64.yml
conda activate sixgig
python scripts/setup_libero.py    # once per machine: LIBERO config, no prompt
python -m pytest bench/tests -q   # harness unit tests
python -m bench.smoke             # Phase 0 smoke benchmarks -> results/phase0/
python -m vla.libero_eval --precision native --latency-only --results-suite tmp/dev   # Phase 1 check
python scripts/summarize_results.py   # compare the Phase 1 records
```

Reproducing the Phase 1 results (each full run is 400 LIBERO episodes, 28 to 40 minutes):

```bash
python -m vla.libero_eval --precision native                                  # baseline: 63.5%, 142.6 ms
python -m vla.libero_eval --precision native \
    --policy-override num_steps=3 --policy-override n_action_steps=25 \
    --compile reduce-overhead                                                 # working configuration: 76.0%, 43.1 ms
python -m vla.libero_eval --precision native \
    --policy-override num_steps=3 --policy-override n_action_steps=25 \
    --trt-vision int8 --compile reduce-overhead                               # fastest point: 77.5%, 27.8 ms
python scripts/compare_paired.py BASE.json VARIANT.json                       # paired McNemar test
```

Details are in [bench/README.md](bench/README.md), and every regular command is listed in [docs/commands.md](docs/commands.md).

## Components

| ID | Component | Directory |
|----|-----------|-----------|
| P1 | VLA inference optimization: quantization, TensorRT, a port to MLX (Apple's ML framework) | [`vla/`](vla/) |
| P2 | Custom CUDA MPPI controller (sampling-based model-predictive control) for a 7-joint arm | [`mppi/`](mppi/) |
| P5 | Dual-machine stack: a fast controller on the RTX laptop and a slower planner on the Mac | [`system/`](system/) |
| P4 | GPU perception pipeline (stretch goal) | [`perception/`](perception/) |

VLA stands for vision-language-action model: it maps camera images and a text instruction to robot actions.

## Documentation

- [Plan](docs/plan.md): goals, architecture, phases, risks.
- [Decisions](docs/decisions.md): every decision taken, and why.
- [Glossary](docs/glossary.md): everything the project implements or depends on.
- [Progress](docs/progress.md): status and a dated log.
- [Commands](docs/commands.md): commands used regularly, with what each does.

## Repository layout

```text
docs/         project documents
env/          conda environment files (linux-64, osx-arm64)
bench/        benchmark harness
vla/          P1
mppi/         P2
perception/   P4 (stretch goal)
system/       P5 launch files, planner, bridges
report/       capstone report, slides, charts and the scripts that build them
results/      benchmark JSON records
scripts/      helper scripts
```
