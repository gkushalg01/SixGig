# SixGig

SixGig is a robot manipulation stack, run entirely in simulation, that does real-time AI inference and control on a laptop RTX 4050 with 6 GB of VRAM. A MacBook M4 Pro hosts the simulator and a language-model task planner. Every performance claim is backed by a reproducible benchmark file in [`results/`](results/).

> **Status:** Phase 0 is complete on the RTX laptop. Phase 1 optimization is in progress: the RTX working configuration scores 76.0% on LIBERO at 43.1 ms per chunk (3 denoising steps, 25 actions, `torch.compile` with CUDA graphs), 3.3× faster than the 63.5% / 142.6 ms baseline. INT8 weights and activations (W8A8) reach 30.7 ms at 74.0%, and a TensorRT INT8 vision tower reaches 27.8 ms at 77.5% (5.1× the baseline); both are kept as measured points. On MLX, 3 steps score 74.25% at 113.5 ms per chunk with 25 actions and 81.25% at 113.1 ms with 10. See [docs/progress.md](docs/progress.md), "Resume here".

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
results/      benchmark JSON and plots
scripts/      helper scripts
```
