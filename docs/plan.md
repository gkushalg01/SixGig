# Plan

**Project:** SixGig, a dual-machine robotics AI stack built to run in real time inside the RTX 4050's 6 GB of VRAM.

Related documents: [decisions.md](./decisions.md) · [glossary.md](./glossary.md) · [progress.md](./progress.md) · [commands.md](./commands.md)

## Goal

Build a simulation-only robot manipulation stack that shows HPC and GPU skill in AI inference. It should work as a portfolio piece and as a way to learn the stack in depth. Every claim is backed by a reproducible benchmark (D-012).

## Hardware

| Machine | Role | Key facts |
|---------|------|-----------|
| RTX laptop | System 1: inference and control | i7-12650H, RTX 4050 6 GB (sm_89), 23 GB RAM, Ubuntu 22.04, kernel 6.8.0-149, driver 580 (CUDA 13.0) with `nvidia-drm.modeset=0` (D-034) |
| MacBook M4 Pro | System 2 and simulator | 24 GB unified memory, MLX, no CUDA |

## Architecture

```text
 MacBook M4 Pro                                RTX 4050 laptop (6 GB VRAM)
┌──────────────────────────────┐   wired     ┌──────────────────────────────────┐
│ MuJoCo sim + camera render   │── images ──▶│ [P4] TensorRT perception         │
│                              │   state     │ [P1] optimized VLA ─▶ chunk      │
│ VLM planner on MLX (System 2)│── subtask ─▶│        │ sampling prior               │
│   language goal ─▶ subtasks  │             │        ▼                         │
│                              │◀─ actions ──│ [P2] CUDA MPPI (System 1)        │
└──────────────────────────────┘             └──────────────────────────────────┘
```

## Components

| ID | Component | Stands alone as | Phase |
|----|-----------|-----------------|-------|
| P1 | VLA inference optimization | A repo or folder with a Pareto chart on two machines | 1 |
| P2 | CUDA MPPI controller | A C++/CUDA library and ROS 2 node with scaling and profiling results | 2 |
| P5 | Dual-machine integration | The flagship demo | 3 |
| P4 | GPU perception pipeline | Stretch goal | Stretch |

P3 (GPU-parallel RL) and P6 (Gaussian splatting SLAM) are out of scope (D-002).

**Capstone scope (D-037):** the HPC capstone submission is Phase 1 on both machines, as a complete project. Phases 2 and 3 and the P4 stretch goal are presented as future work and stay in this plan for after the capstone.

## Phases

### Phase 0: environment and benchmark harness

- **Driver fix (done 2026-11-18):** the NVIDIA driver loads and `nvidia-smi` shows the RTX 4050 (D-014, D-015). Boot freezes that followed were fixed on 2026-11-27 by moving to driver 580 with `nvidia-drm.modeset=0` (D-034).
- **Done 2026-11-18:** created the `sixgig` conda environment from [`env/linux-64.yml`](../env/linux-64.yml) with Python 3.12 (D-007), torch 2.14.1+cu126 (D-006), the conda-forge CUDA 12.6 toolkit (D-008) and TensorRT 11.4 (D-009).
- **Done 2026-11-18:** built the benchmark harness in [`bench/`](../bench/) (D-016). All four smoke workloads pass and their records are in [`results/phase0/`](../results/phase0/).
- **Remaining:** LIBERO (D-003). Done 2026-11-18 at the start of Phase 1 (D-019, D-021, D-024).
- **Remaining:** ROS 2 Jazzy from RoboStack (D-010), which moves to the start of Phase 2 where the MPPI node first needs it. Installed on the Mac 2026-11-30 (D-010, D-033); still to do on the RTX laptop.
- **Remaining:** the Mac environment (conda, MLX, mlx-vlm, MuJoCo, RoboStack), which has to be run on the Mac. Created 2026-11-19 from [`env/osx-arm64.yml`](../env/osx-arm64.yml); RoboStack added 2026-11-30. The schedule is the Mac plan in [progress.md](./progress.md).

**Exit criteria (met 2026-11-18):** a trivial CUDA kernel, a torch matmul, a TensorRT engine and a MuJoCo episode each run and produce a harness JSON file.

### Phase 1 (P1): VLA inference optimization

Model: `lerobot/smolvla_libero` through lerobot 0.7.0 (D-021), evaluated with the `lerobot-eval` wrapper in [`vla/libero_eval.py`](../vla/libero_eval.py) (D-023).

1. **Baseline (done 2026-11-18):** run the checkpoint as stored (`native`: BF16 backbone with FP32 projections) and the `fp32`, `tf32` and `fp16` modes (D-022). Record LIBERO success rate over the four suites, in-loop and microbenchmark latency percentiles, and peak VRAM. Result: `native` scores 63.5% at 142.6 ms per chunk (p50, in-loop) and 923 MiB. Other precisions do not change success but are slower. Records are in [`results/phase1/`](../results/phase1/).
2. **Optimize step by step** (started 2026-11-18), with each step a separate result file. Policy config changes go through `--policy-override` (D-023). Done so far: the denoising-step sweep (10, 5, 3 and 2 steps) showed no significant change in success (62.0 to 64.5%). 3 steps, at 70.4 ms in-loop p50 (2.03×), is the working default that later steps build on (D-025). Executing 25 instead of 50 actions per chunk then raised success to 76.8% at the same per-chunk latency (10 actions: 80.8%, not significantly better). The working configuration is 3 steps with 25 actions (D-028). `torch.compile` in `reduce-overhead` mode then cut the chunk to 43.1 ms in-loop p50 (1.69×) with no change in success (76.0%, D-029). INT8 weights and activations (W8A8) in the vision tower and VLM then reached 30.7 ms (1.40×) at 74.0%, not a significant change (p = 0.31), but the user kept compiled BF16 as the working configuration and W8A8 as a Pareto point (D-032). A TensorRT INT8 engine for the vision tower (SmoothQuant, static scales calibrated on LIBERO images) then reached 27.8 ms (1.55×) at 77.5% (p = 0.43), and 32.0 ms at 75.75% with the MLP `fc2` kept in BF16. The user again kept compiled BF16; both are Pareto points (D-035). Prefix caching turned out to be in place already: lerobot caches the prefix K/V within a chunk, which is worth 10.0 ms compiled (1.25×), and nothing can be cached across chunks because image and language tokens attend to each other. Hoisting the last per-step prefix work saved 0.35 ms, so the user recorded the step as done with no change (D-036). Success is compared with a paired test (D-026).

   Mandatory steps:
   - `torch.compile` of the whole inference path (done: `reduce-overhead`, D-029);
   - fewer denoising steps (done: 3 steps, D-025);
   - fewer executed actions per chunk (done: 25 of 50, D-028);
   - INT8 quantization (done: W8A8, measured but not adopted, D-032);
   - TensorRT export (done for the vision tower and connector in INT8, measured but not adopted, D-035). BF16 TensorRT gains only about 4% per image, because the tower is already at the BF16 roofline; end to end it reached 39.6 ms (1.09×) at 74.75%, dominated by `int8-fc2-bf16`. FP8 was ruled out on accuracy. Open-loop action drift against FP32 (D-038) shows what success hides: INT8 commands 2.3 to 3.4× the BF16 floor's end-effector offset per chunk, W8A8 5.9×. The action head was not exported: it is about 8 ms of the chunk, and INT8 is slower at its 50 tokens;
   - prefix caching (done: already in lerobot's inference path within a chunk, measured by ablation; no cross-chunk cache is possible, D-036).

   Optional steps, skipped unless prompted otherwise:
   - 4-bit quantization: mainly a VRAM saver, and at 923 MiB peak on 6 GB, VRAM is not the constraint;
   - asynchronous action chunking: hides latency rather than reducing it, and at 43.1 ms per chunk against LIBERO's 1.25 s budget (D-028) there is nothing to hide.
3. **Port to MLX** on the Mac and compare (done, D-030). With 3 denoising steps, MLX scores 74.25% (297/400) at 113.5 ms in-loop p50 with 25 actions and 81.25% (325/400) at 113.1 ms with 10. The matching RTX runs score 76.75% and 80.75%, with no significant paired difference at either point (p = 0.22 and 0.88). On MLX, 10 actions is significantly better than 25 (p = 0.0011).

**Deliverable:** a Pareto chart of success rate against latency and VRAM, for both machines. **Done 2026-12-01** (D-037): [`report/figures/pareto_latency.svg`](../report/figures/pareto_latency.svg) and [`pareto_memory.svg`](../report/figures/pareto_memory.svg), built from the records by [`report/build_figures.py`](../report/build_figures.py), as part of the capstone report and slides in [`report/`](../report/).

### Phase 2 (P2): CUDA MPPI controller

Future work after the capstone (D-037).

1. CUDA kernels in a structure-of-arrays layout for batched rollouts of a 7-DoF arm (Franka Panda kinematics), plus a cost kernel covering goal distance, joint limits, collisions and smoothness.
2. An MPPI update step with a C++ API, wrapped as a ROS 2 node.
3. Baselines: a multithreaded CPU MPPI and, if available, an existing GPU library.
4. Optimization with Nsight Systems and Nsight Compute: memory layout, kernel fusion, precision, CUDA graphs. Each step is documented with before-and-after numbers.

**Deliverable:** curves of rollouts per second and control rate against the number of samples, a roofline view, and a profiling write-up.

### Phase 3 (P5): dual-machine integration

Future work after the capstone (D-037).

1. The Mac hosts the MuJoCo sim and an MLX VLM planner that turns a language goal into JSON subtasks through constrained decoding.
2. The RTX laptop runs the optimized VLA. Its action chunk becomes the sampling prior for CUDA MPPI, which enforces constraints.
3. Transport uses ROS 2 over Zenoh on wired LAN.

**Deliverable:** a per-stage latency budget, long-horizon task success, and a demo video.

### Stretch (P4): GPU perception pipeline

- TensorRT open-vocabulary detection, depth and segmentation, with CUDA pre- and post-processing.
- Zero-copy ROS 2 transport through composable nodes.
- A scheduler that keeps perception, the VLA and MPPI within the 6 GB budget together.

**Deliverable:** a per-stage latency and VRAM table with all models loaded.

### Final: write-up

The capstone write-up for Phase 1 is done (2026-12-01, D-037): the HTML report in two editions, the slides and every chart, built by the scripts in [`report/`](../report/). The items below are for the full project.

- A README with reproducible benchmark commands.
- A combined report and the demo video.
- Every chart linked to its JSON file in `results/`.

## Repository layout (planned)

```text
SixGig/
├── README.md
├── docs/            commands.md, decisions.md, glossary.md, plan.md, progress.md
├── env/             conda environment files for linux-64 and osx-arm64
├── bench/           benchmark harness (Phase 0)
├── vla/             P1: baselines, export, quantization, MLX port
├── mppi/            P2: CUDA/C++ library, CMake, ROS 2 node, CPU baseline
├── perception/      P4 (stretch)
├── system/          P5: launch files, planner, bridges
├── report/          capstone report, slides and the scripts that build every chart from results/
├── results/         benchmark JSON and plots
└── scripts/
```

## Risks

| Risk | Mitigation |
|------|------------|
| The NVIDIA driver stops loading, or boot hangs again, after a kernel or driver update | Re-check `nvidia-smi`, which driver owns each card, and the boot log for "blocked for more than" after every update. Keep `nvidia-drm.modeset=0`; `NVreg_DynamicPowerManagement=0x00` is the next thing to try (D-034). |
| VLM backbone export to TensorRT fails | Use `torch.compile` plus quantization for the backbone and TensorRT for the rest. As of 2026-11-30 only the vision tower is exported (D-035). |
| TensorRT 11 wheel incompatible with driver 570 | Resolved 2026-11-18: TensorRT 11.4 (cu12) builds and runs on driver 570 (D-009), and on driver 580 since 2026-11-27 (D-034). |
| RoboStack Jazzy is missing packages | Use Zenoh transport without ROS 2 for P5 (D-010). |
| Thermal noise in benchmarks | Follow the D-012 recording rules; run plugged in in performance mode. |
| Disk space: 56 GB free after the 15 GB `sixgig` environment; VLA weights, datasets and engines will grow | Store model weights and datasets in one cache directory and prune engines and checkpoints. |
| GPU throughput is capped by the 60 W board power limit, not by compute units | Record power and clock-limit reasons in every run (D-016), and report results as power-limited where they are. |
