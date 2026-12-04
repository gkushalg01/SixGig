# Progress

Newest entries first. Each entry says what was done, what was found, and what comes next. Decision IDs refer to [decisions.md](./decisions.md).

## Resume here

The next session starts from this list. Everything below it is history. Frequently used commands are in [commands.md](./commands.md).

1. **Activate the environment:** `conda activate sixgig` (or prefix commands with `conda run -n sixgig`), then `cd /home/ats/workspace/SixGig`. If `~/.libero/config.yaml` is missing, run `python scripts/setup_libero.py`.
2. **Phase 1 baseline is done** (see the 2026-11-18 log entries below). `native` is the reference: 63.5% success, 142.6 ms p50 per chunk in the loop, 923 MiB peak.
3. **Phase 1 is complete and is the capstone submission (D-037).** The report, slides and charts are in [`report/`](../report/); rebuild them with the commands in [commands.md](./commands.md) ("Report, charts and slides"). History of the optimization work: ([plan.md](./plan.md), Phase 1 step 2). Each step gets its own result file, run with the full 400 episodes (about 33 to 40 minutes per run). Compare latency with `python scripts/summarize_results.py` and success with `python scripts/compare_paired.py` (D-026). Order on the RTX, cheapest first:
   - fewer denoising steps: **done.** 10, 5, 3 and 2 steps all keep success. `num_steps=3` (63.0% at 70.4 ms) is the working default, and later steps stack on it (D-025);
   - `n_action_steps` below 50 on top of 3 steps: **done.** 25 actions gives 76.8%, and 10 gives 80.8%, which is not significantly better than 25. The working configuration is `num_steps=3` with `n_action_steps=25` (D-028). On the Mac (MLX), 3 steps give 74.25% with 25 actions and 81.25% with 10, matching the RTX at both (p = 0.22 and 0.88). On MLX, 10 actions is significantly better than 25 (p = 0.0011), so the evidence for 10 over 25 is now stronger than the RTX's p = 0.064 alone. The user reviewed this and kept 25;
   - `torch.compile`: **done.** `--compile reduce-overhead` keeps success (76.0%, p = 0.78) and cuts the chunk to 43.1 ms in-loop p50, 1.69× faster (D-029). The working configuration is now `--policy-override num_steps=3 --policy-override n_action_steps=25 --compile reduce-overhead`;
   - INT8 quantization: **done, not adopted.** `--quantize w8a8` (INT8 weights and activations in the vision tower, connector and VLM) scores 74.0% at 30.7 ms in-loop p50, 1.40× faster, with no significant change in success (p = 0.31). The user kept compiled BF16 as the working configuration; W8A8 is a Pareto point (D-032);
   - TensorRT: **done, not adopted.** `--trt-vision int8` (the vision tower and connector as a TensorRT INT8 engine, SmoothQuant with static scales calibrated on seed-0 LIBERO images) scores 77.5% at 27.8 ms in-loop p50, 1.55× faster (p = 0.43), with 4.15% action error against FP32 (BF16: 0.84%, W8A8: 4.78%). `int8-fc2-bf16` scores 75.75% at 32.0 ms with 2.89%. The user kept compiled BF16; both are Pareto points (D-035). TensorRT BF16, run end to end on 2026-12-01, scores 74.75% at 39.6 ms (1.09×, p = 0.58) and is dominated by `int8-fc2-bf16`; FP8 was ruled out on accuracy. Commanded end-effector drift per chunk against FP32 (D-038): 1.7 mm compiled BF16, 2.0 mm TensorRT BF16, 5.5 mm `int8-fc2-bf16`, 8.0 mm `int8`, 14.0 mm W8A8;
   - prefix caching: **done, no change.** lerobot already caches the prefix K/V within a chunk, and every record since the baseline uses it. An ablation shows it is worth 10.0 ms compiled (1.25×). Nothing can be cached across chunks: image and language tokens attend to each other, so every prefix K/V depends on the current images. Hoisting the expert's per-step cross-attention K/V projections is bit-identical but saves only 0.35 ms (0.9%). The user recorded the step as done with no inference change (D-036);
   - **all mandatory Phase 1 optimization steps are done.** 4-bit quantization and asynchronous action chunking are optional and skipped unless prompted otherwise. Untested option found on the way: the checkpoint pads the language to 48 tokens (28 of the 177 prefix tokens are padding); `pad_language_to=longest` would drop them (D-036, Alternatives).
   - **Phase 1 deliverables done (2026-12-01, D-037):** the Pareto charts and the capstone report, slides and diagrams in [`report/`](../report/), all built from the committed records. Phase 1 is the capstone submission; Phases 2 and 3 are future work.
4. **Commit only from a clean tree before long runs.** Records capture the git state when they are saved, so editing tracked files during a run marks its records dirty.
5. **Branches (D-031):** `main` is the common branch with both machines' work; `rtx` (RTX laptop) and `mlx` (Mac) are machine branches, all at the same commit as of 2026-11-30. Before editing shared docs, run `git fetch && git merge origin/main` on your machine branch. After committing a result, merge the branch into `main` (merge commit or fast-forward, never rebase) and push both. Before adding a decision, take the next free ID on `origin/main` (the next is D-039).
6. **RTX driver (D-034):** since 2026-11-27 the laptop runs NVIDIA 580.178.04 from Ubuntu's repository on kernel 6.8.0-149, with `nvidia-drm.modeset=0` and without the D-015 parameters. It fixed the boot freezes that began on 2026-11-17. After any reboot or update, run the driver checks in [commands.md](./commands.md) (Health checks). The user chose to keep the cu126 stack (torch 2.14.1+cu126, `tensorrt-cu12`) although the driver now supports CUDA 13.
7. **Mac:** the MPS baseline is done (64.0%, 206.5 ms in-loop p50). The MLX port (D-030) scores 64.8% at 159.5 ms in-loop p50 with the compiled graph (1.29x MPS), 63.8% at 133.0 ms with 5 denoising steps (1.55x MPS) and 65.2% at 122.1 ms with 3 steps. At 10 denoising steps, `n_action_steps=25` raises success to 74.8%. At 3 steps, success is 74.25% at 113.5 ms with 25 actions (the RTX working configuration before `torch.compile`) and 81.25% at 113.1 ms with 10. The MLX action-count points for the Pareto chart are now complete. ROS 2 Jazzy from RoboStack is installed in the Mac environment and passes a cross-process topic check (D-010). numpy is pinned to conda's 2.2.6 with Accelerate BLAS to avoid a duplicate `libomp` (D-033). The remaining Mac task before Phase 3 is the wired-LAN round trip, which needs the cable (Mac plan below). `--compile` is PyTorch-only and is rejected with `--backend mlx`; the MLX graph is already compiled with `mx.compile` (D-030). The vision tower is at the GPU's compute roofline and quantization does not speed it up (see the 2026-11-27 log). MLX and MPS harness records made before the merge have no `episode_successes`; their lerobot `eval_info.json` files are committed under `results/phase1/lerobot_eval_info/` for `compare_paired.py` instead. See the latest log entry and **Mac plan** below.

Still open from Phase 0: ROS 2 on the RTX laptop (Phase 2). The Mac has it since 2026-11-30.

## Mac plan

What to run on the MacBook M4 Pro, and when. The Mac and the RTX laptop work in parallel until Phase 3.

| When | Mac task | Depends on | Hands back to the RTX side |
|------|----------|------------|----------------------------|
| **Done 2026-11-19** | Created the `sixgig` environment from [`env/osx-arm64.yml`](../env/osx-arm64.yml); MPS, MLX, MuJoCo `cgl` rendering and harness tests pass | Nothing | Environment versions recorded in the log below |
| **Done 2026-11-19** | Ran the full 400-episode SmolVLA baseline on PyTorch MPS: 64.0% success, 206.5 ms in-loop p50, 879 MiB current allocated memory | MPS evaluator and `cgl` rendering support | Records in [`results/phase1/`](../results/phase1/) |
| **Done 2026-11-27** | Ported SmolVLA to MLX (Phase 1 step 3, D-030): 64.8% success at 185.2 ms in-loop p50 | Mac baseline | Records in [`results/phase1/`](../results/phase1/) |
| **Done 2026-11-30** | Optimize on MLX: compiled graph (159.5 ms, bit-identical), 5 steps (133.0 ms, 63.8%), 3 steps (122.1 ms, 65.2%), 10 steps with 25 actions (74.8%), 3 steps with 25 actions (113.5 ms, 74.25%), 3 steps with 10 actions (113.1 ms, 81.25%) | MLX port | MLX points for the Pareto chart, with matching RTX comparisons at 3 steps and 25 or 10 actions |
| **Done 2026-11-30** | Installed ROS 2 Jazzy `ros-base` from RoboStack into the Mac environment; `ros2 topic list` and a cross-process `pub`/`echo` check pass (D-010, D-033) | Mac environment | D-010 holds on macOS. `rmw_zenoh_cpp` is published for both platforms, so Phase 3 can use ROS 2 over Zenoh |
| Before Phase 3 | Connect the two machines with a wired LAN cable or adapter and measure round-trip time with `ping` | Nothing | Network latency for the Phase 3 budget (D-011) |
| Phase 3 | Run the MuJoCo sim, camera rendering and the MLX planner on the Mac, talking to the RTX laptop | Phase 1 optimization, Phase 2 CUDA MPPI | — |

## Status

| Todo | Phase | Status | Blocked by |
|------|-------|--------|------------|
| Fix the GPU driver (user action) | 0 | Done | — |
| Scaffold the repo and documents | 0 | Done | — |
| Set up the environment and benchmark harness (RTX laptop) | 0 | Done | — |
| Install LIBERO | 1 | Done | — |
| Install ROS 2 Jazzy from RoboStack (RTX laptop) | 2 | Pending | — |
| Set up the Mac environment | 0 | Done 2026-11-19 | — |
| Baseline a small VLA | 1 | Done | — |
| Optimize VLA inference | 1 | Done; Pareto charts done 2026-12-01 | — |
| Port the VLA to MLX | 1 | Done; MLX step and action-count sweep done 2026-11-30 | — |
| Build the CUDA MPPI controller | 2 | Pending | ROS 2 (for the node only; the CUDA library can start now) |
| Integrate the dual-machine stack | 3 | Pending | VLA optimization, CUDA MPPI, Mac environment |
| GPU perception pipeline (stretch) | Stretch | Pending | Environment and harness |
| Capstone write-up: report (two editions), slides, charts | Final | Done 2026-12-01 (D-037) | — |
| Write-up and demo (full project) | Final | Pending | Dual-machine integration |

## Log

### 2026-12-01: TensorRT BF16 end to end; action drift (D-038)

**Done**

- Ran the full 400-episode protocol for `--trt-vision bf16` on top of 3 steps, 25 actions and `--compile reduce-overhead`. Until now TensorRT BF16 had only the per-image check. From commit `254c773`; the tree had uncommitted docs edits, so the records are marked dirty (no code differed). 31 minutes, on AC power.
- Added [`vla/action_drift.py`](../vla/action_drift.py) (D-038), with a test of the drift arithmetic ([`bench/tests/test_action_drift.py`](../bench/tests/test_action_drift.py)). `capture` saved 323 preprocessed observations from seed-2000 rollouts (1 episode per task, working configuration, eager) to `build/drift/obs_seed2000.pt`; `measure` replayed them through FP32 and six variants with fixed noise. Record: `results/phase1/smolvla_action_drift-20261201T222159.json`.

| Variant | Success (400 eps) | Paired vs compiled BF16 (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 | Chunk error (D-035) | Position drift per chunk, mean / p95 | Rotation drift, mean | Gripper flips (steps) |
|---------|-------------------|--------------------------------------------|-------------------|--------------------|---------------------|--------------------------------------|----------------------|-----------------------|
| PyTorch BF16, eager (floor) | — | — | — | — | 0.86% | 2.4 / 4.8 mm | 0.25° | 0.06% |
| Compiled BF16 (working configuration) | 76.0% (304) | — | 43.1 / 44.1 ms | 41.5 ms | 0.55% | 1.7 / 3.2 mm | 0.17° | 0.02% |
| `--trt-vision bf16` | 74.75% (299) | 29 / 24, p = 0.58 | 39.6 / 40.7 ms | 38.4 ms | 0.68% | 2.0 / 4.0 mm | 0.23° | 0.05% |
| `--trt-vision int8-fc2-bf16` | 75.75% (303) | 25 / 24, p = 1.0 | 32.0 / 32.8 ms | 30.5 ms | 2.19% | 5.5 / 10.9 mm | 0.63° | 0.10% |
| `--trt-vision int8` | 77.5% (310) | 17 / 23, p = 0.43 | 27.8 / 28.5 ms | 27.0 ms | 3.38% | 8.0 / 16.9 mm | 0.92° | 0.28% |
| `--quantize w8a8` (D-032) | 74.0% (296) | 28 / 20, p = 0.31 | 30.7 / 31.8 ms | 30.8 ms | 4.35% | 14.0 / 29.0 mm | 1.56° | 0.24% |

**Found**

- **TensorRT BF16 is 1.09× compiled BF16 end to end** (39.6 against 43.1 ms) with no significant change in success (299 against 304, p = 0.58; against `int8`, p = 0.19). The 3.5 ms saving is more than the per-image check's 0.1 ms per image suggests, at the same mean SM clock; not profiled further. `int8-fc2-bf16` dominates it on latency, success and memory, so it is not a Pareto point.
- **Memory:** the BF16 engine is 193 MiB with 18 MiB of scratch, so TensorRT BF16 uses 718 + 211 = 929 MiB at steady state, the same as compiled BF16 (922 MiB). The in-loop record's 1,023 MiB is again the export transient.
- **Drift orders the variants the way image-feature error does,** and success hides it. Both BF16 variants sit at the checkpoint's own eager-BF16 floor (2.4 mm per chunk). TensorRT INT8 commands 2.3× (`int8-fc2-bf16`) to 3.4× (`int8`) the floor's end-effector offset by the time a chunk is re-planned, and W8A8 5.9×, with a worst chunk of 80 mm. Re-planning every 1.25 s corrects it in LIBERO.
- **D-035's action error holds up.** On 323 instead of 48 observations the same statistic gives the same ranking, 9 to 35% lower.

**Next**

- Nothing pending from this step. The report, slides and charts are rebuilt with the new records.

### 2026-12-01: capstone deliverables for Phase 1

**Done**

- The user chose to submit Phase 1 as the complete capstone project, with Phases 2 and 3 as future work (D-037). Updated [plan.md](./plan.md), [commands.md](./commands.md) and the README.
- Added [`report/`](../report/), all built from the committed records with a separate Python environment ([`report/requirements.txt`](../report/requirements.txt)):
  - `build_figures.py`: 16 data charts, including the Phase 1 Pareto charts (success against in-loop latency and against peak memory, both machines). It recomputes every paired McNemar test from the records with `scripts/compare_paired.py` and lists each chart's sources in `figures/sources.json`;
  - `build_diagrams.py`: 13 explanatory diagrams (the closed loop, SmolVLA's architecture, flow matching, action chunking, the KV cache, compilation, INT8 and SmoothQuant, the TensorRT pipeline, the protocol, the harness, the MLX port, the optimization map and the future architecture);
  - `build_report.py`: the report as two self-contained HTML files, `SixGig_Phase1_Report.html` (technical) and `SixGig_Phase1_Report_Explained.html` (the same report with plain-language explanations, hover definitions and a glossary), following the capstone's recommended structure. The results table is generated from the records;
  - `build_slides.py`: `SixGig_Phase1_presentation.pptx`, 12 main slides for the 7-minute talk with speaker notes, and backup slides for the viva.

**Found**

- Every paired p-value recomputed from the records matches the ones in this log and in decisions.md.
- The working configuration's GPU averages 21 W and 15% utilization over a full evaluation: the CPU-side simulation dominates evaluation time, so latency matters for control rate, not evaluation time.

**Next**

- Present on 2026-12-06; submit the report, code and slides after the presentation.
- After the capstone: Phase 2 (CUDA MPPI), as in [plan.md](./plan.md).

### 2026-11-30: Phase 1 optimization 8: prefix caching (already in place)

**Done**

- Read lerobot's SmolVLA inference path (`sample_actions`, `embed_prefix`, `SmolVLMWithExpertModel`) to see what the prefix cache covers and what could still be reused.
- Added [`vla/prefix_cache.py`](../vla/prefix_cache.py), which times `sample_actions` in three variants: `cache` (lerobot as is), `nocache` (the prefix recomputed at every denoising step) and `hoist` (the expert's cross-attention K/V projections of the cached prefix computed once per chunk). Inputs have the real shapes: random pixels, the tokenized prompt of libero_spatial task 0 padded as the preprocessor does, random state, fixed noise.
- Recorded all three, eager and `reduce-overhead`, at 3 denoising steps from commit `7e6546a` with a clean tree, on AC power: `results/phase1/smolvla_prefix_cache_*.json`, 200 iterations each, GPU at 53 to 70 °C.

| Variant | Eager p50 | `reduce-overhead` p50 / p99 | Output vs `cache` |
|---------|-----------|-----------------------------|-------------------|
| `cache` (working configuration) | 62.3 ms | 40.0 / 40.7 ms | — |
| `nocache` | 69.4 ms | 50.0 / 50.6 ms | 0.55% relative error (eager 0.69%) |
| `hoist` | 62.0 ms | 39.7 / 40.4 ms | bit-identical |

**Found**

- **Prefix caching was already on.** The checkpoint has `use_cache=True`: the prefix runs through the VLM once per chunk, and each denoising step reads its K/V from a `DynamicCache`. Every Phase 1 record since the baseline uses it. It is worth 10.0 ms per chunk compiled (1.25×) and 7.1 ms eager.
- **No cross-chunk reuse is possible.** Images and language share `att_mask` 0, so attention runs both ways between them, and every prefix K/V depends on the current images. Only the state token, last, is causal.
- **What is left is small.** The 8 cross-attention layers re-project the cached prefix K/V through the expert's `k_proj`/`v_proj` at each step. Hoisting it is bit-identical and saves 0.35 ms compiled (0.9%), consistently across repeats (0.28 to 0.35 ms in scratch runs). Inductor does not merge the repeated projections on its own, or `hoist` would gain nothing.
- **The prefix is 177 tokens**: 2 × 64 image tokens, 48 language tokens (padded; `pad_language_to=max_length`) and 1 state token. LIBERO prompts are 5 to 22 tokens, so 28 of the 177 are masked padding for task 0. Dropping it is a separate, untested option.
- **The user recorded the step as done with no inference change** (D-036). All mandatory Phase 1 optimization steps are now done.

**Next**

- See **Resume here** above: the Phase 1 Pareto chart, then Phase 2.

### 2026-11-30: Phase 1 optimization 7: TensorRT INT8 vision tower

**Done**

- The user chose TensorRT's low-precision paths (INT8 or FP8) and kept the cu126 stack (D-034).
- Simulated FP8 and INT8 variants of the vision tower on real LIBERO images, then built real engines for the best ones. Scratch scripts, outside the repository.
- Added [`vla/trt_vision.py`](../vla/trt_vision.py) and `--trt-vision {bf16,int8,int8-fc2-bf16}` in [`vla/libero_eval.py`](../vla/libero_eval.py) (D-035). The vision tower and connector are exported with the legacy ONNX exporter, given SmoothQuant and INT8 Q/DQ nodes by graph surgery, built as a strongly typed engine and run as a torch custom op inside the compiled graph. Added a test that the Q/DQ graph matches an independent SmoothQuant INT8 computation, and keeps a linear in float when asked ([`bench/tests/test_quantize.py`](../bench/tests/test_quantize.py)). The test fails if the smoothing direction is flipped.
- Captured 638 vision inputs from seed-0 rollouts (1 episode per task) for calibration, and 646 from seed 2000 as a held-out set. Committed the calibration as [`results/phase1/calibration/smolvla_vision_act_amax_seed0.json`](../results/phase1/calibration/smolvla_vision_act_amax_seed0.json) and the per-image checks as `results/phase1/smolvla_vision_trt_*.json`.
- Ran the full 400-episode protocol for `int8` and `int8-fc2-bf16` on top of 3 steps, 25 actions and `--compile reduce-overhead`, from commit `9cb7f47` with a clean tree, on AC power. 28 minutes each.

| Variant | Success (400 eps) | Spatial / Object / Goal / Long | Paired vs compiled BF16 (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Action error vs FP32 |
|---------|-------------------|--------------------------------|--------------------------------------------|-------------------|--------------------------|------------------|----------------------|
| `..._compile_reduce_overhead` (working configuration) | 76.0% (304) | 72 / 84 / 80 / 68% | — | 43.1 / 44.1 ms | 41.5 / 42.2 ms | 3,405 | 0.84% |
| `..._trt_vision_int8_compile_reduce_overhead` | 77.5% (310) | 77 / 81 / 83 / 69% | 17 / 23, p = 0.43 | **27.8 / 28.5 ms** | 27.0 / 27.9 ms | 3,405 | 4.15% |
| `..._trt_vision_int8_fc2_bf16_compile_reduce_overhead` | 75.75% (303) | 74 / 81 / 82 / 66% | 25 / 24, p = 1.0 | 32.0 / 32.8 ms | 30.5 / 31.3 ms | 3,413 | 2.89% |
| `..._w8a8_compile_reduce_overhead` (D-032) | 74.0% (296) | 73 / 80 / 77 / 66% | 28 / 20, p = 0.31 | 30.7 / 31.8 ms | 30.8 / 31.8 ms | 3,453 | 4.78% |

**Found**

- **Per image** (64 held-out images, compiled PyTorch BF16 at 12.1 ms and 0.63% image-feature error against FP32): TensorRT `int8` 6.5 ms and 4.4%; `int8-fc2-bf16` 8.2 ms and 3.0%; TensorRT `bf16` 12.0 ms and 0.81%.
- **FP8 is accuracy-limited.** E4M3 ran at 7.1 ms per image, but its image-feature error stayed between 5.8% and 6.7% under every scaling tried (per-tensor, per-token, smoothed). The 3-bit mantissa, not the range, is the limit.
- **Static INT8 needs SmoothQuant.** Unsmoothed per-tensor INT8 gave 14% image-feature error on real images (22% on noise), against 4.0% for W8A8's per-token scales. α = 0.9 gave 4.5%, and keeping all 12 `fc2` layers in BF16 gave 2.8%. Keeping any single `fc2` in BF16 gained under 0.2 points: the sensitivity is spread across the layers.
- **The calibration generalizes.** Calibrated on seed 0, the held-out (seed 2000) error matches the in-sample simulation, and the calibration file regenerates bit-identically.
- **TensorRT inside the CUDA graph works.** As a custom op, the engine launch is captured by `reduce-overhead` and replays exactly; the compiled path has 0 graph breaks.
- **`int8` beats W8A8 on every axis measured:** 27.8 against 30.7 ms, 4.15% against 4.78% action error, and 310 against 296 successes (31 gained, 17 lost, p = 0.059).
- **Memory:** PyTorch's steady-state peak is 718 MiB (the tower moves to the CPU), plus the TensorRT engine (106 MiB) and scratch (11 MiB), against 922 MiB for compiled BF16. The in-loop record's 1,023 MiB is the one-time export transient.
- **The user kept compiled BF16 as the working configuration.** Both INT8 variants are Pareto points (D-035).

**Next**

- See **Resume here** above: prefix caching is the last mandatory Phase 1 step.

### 2026-11-30: driver 580 recorded (D-034); TensorRT prototype

**Done**

- Found that the RTX laptop's driver and boot setup had changed without a docs update. On 2026-11-27, in a separate session, driver 570.124.04 was replaced with Ubuntu's 580.178.04 and GRUB was changed to `quiet splash nvidia-drm.modeset=0`. Recorded this as D-034, which supersedes D-015 and the driver part of D-005, and updated [plan.md](./plan.md), [commands.md](./commands.md), [glossary.md](./glossary.md) and [`env/linux-64.yml`](../env/linux-64.yml).
- Checked the stack on 580: `nvidia-smi` reports CUDA 13.0; `i915` owns `card1` and `nvidia` owns `card2`; the current boot logged `Initialized nvidia-drm` with no hung tasks. The harness tests pass (14, 2 MLX tests skipped), and the quick smoke suite (`tmp/smoke-580`) passes 4/4.
- Ran a latency-only check at 3 denoising steps (eager) into `tmp/driver580`: 63.8 ms microbenchmark p50, against 66.7 ms on 570 (2026-11-19).
- Prototyped TensorRT for the vision tower and connector with scratch scripts (not committed, no harness records): legacy TorchScript ONNX export, strongly typed BF16 engine (D-017), timed with CUDA events on a side stream.

**Found**

- **Driver history.** The boot freezes began when enrolling the key and disabling Secure Boot (D-005, D-014) let the NVIDIA module load at boot, before any benchmark ran. `nv_drm_load` deadlocked on about 26 of 32 boots, and `i915`/`xe` only waited behind it, so D-015 was a misdiagnosis. The user upgraded to 580 to fix it (D-034).
- **Records span two drivers.** Every RTX record up to 2026-11-19 is on 570 with kernel 6.8.0-57; every one from 2026-11-27 on is on 580 with kernel 6.8.0-149. Microbenchmark p50 at 3 steps varies 63.8 to 70.1 ms on 580 alone with GPU temperature (58 to 76 °C), which covers the 570 result, so no driver effect is visible (D-034).
- **`torch-tensorrt` is out on cu12.** Its 2.14.0 release installs `tensorrt_cu13` 11.1.0.106. Driver 580 could run it, but it would sit next to the cu12 stack.
- **Exporting the vision tower.** The dynamo ONNX exporter needs `onnxscript`, which is not installed. The legacy exporter fails on BF16 SDPA ("ScalarType ComplexDouble"), so the export uses the vision tower's `eager` attention. TensorRT still fuses it into one MHA kernel per layer (`_gemm_mha_v2`), and the remaining layers are BF16 GEMMs plus fused LayerNorm and GELU kernels. With the all-ones patch mask lerobot passes, the position ids are `arange(1024)`, which the export wrapper uses; its output is bit-identical to `embed_image`.
- **Vision tower, per image (batch 1):** TensorRT BF16 11.4 ms, compiled PyTorch 12.0 ms (both `max-autotune-no-cudagraphs` and `reduce-overhead`), eager SDPA 13.8 ms. Two images in one batch-2 call take 23.4 against 23.7 to 24.0 ms. Engine build takes about 11 s, and the engine is 193 MiB. Relative error against an FP32 reference: TensorRT 1.21%, PyTorch BF16 0.90% (SDPA) and 0.96% (eager attention).
- **The vision tower is at the BF16 roofline.** One image is about 212 GFLOP, so 11.4 ms is about 18.6 TFLOPS. The quick smoke suite's BF16 matmul reaches 25.7 TFLOPS, so no BF16 compiler has much left to gain.
- **Compiled chunk breakdown** (`reduce-overhead`, synthetic inputs of the real shapes): 34.1, 39.6 and 47.6 ms at 1, 3 and 6 denoising steps. That is about 2.7 ms per step (the action head, about 8 ms at 3 steps) and about 31 ms fixed (vision about 24 ms, VLM prefix about 7 ms).
- BF16 TensorRT engines for the vision tower and action head could therefore save about 2 to 3.5 ms per chunk (5 to 9%). Lower-precision TensorRT (INT8 or FP8) is what could cut compute, and would be compared with W8A8 (D-032).

**Next**

- The user chooses the TensorRT scope and whether to move to CUDA 13 now that the driver allows it.
- Reboot a few more times on 580 to confirm the freeze is gone (D-034).

### 2026-11-30: merged the Mac's MLX 25-action and ROS 2 work into `rtx`; D-032 collision

**Done**

- Merged `origin/mlx` (`a7f71ab` to `bc66b2c`) into `rtx` with a merge commit, then fast-forwarded `main` and `mlx` to it (D-031). The only conflicts were in this file (Resume here item 6 and the log); both sides' log entries are kept, newest first.
- Both branches had taken D-032. The RTX's W8A8 decision was committed first (16:31 and 17:14, against 17:33) and is cited in [`vla/quantize.py`](../vla/quantize.py) and `vla/libero_eval.py`, so it keeps D-032. The Mac's numpy and BLAS decision is now **D-033**, in the docs and [`env/osx-arm64.yml`](../env/osx-arm64.yml). Commit messages on both branches still say D-032.
- The Mac's D-032 had an index row but no section, and the RTX's had a section but no index row. Added both index rows and wrote the D-033 section from the Mac's log entry below.

**Next**

- See **Resume here** above. The next free decision ID is D-034.

### 2026-11-30: ROS 2 Jazzy on the Mac

**Done**

- Installed `ros-jazzy-ros-base` 0.11.0 from the `robostack-jazzy` channel into the Mac `sixgig` environment (D-010). It added 221 MB and 199 ROS packages. Added it to [`env/osx-arm64.yml`](../env/osx-arm64.yml).
- Saved the environment state before the change (`conda list --explicit` and `pip freeze`) outside the repository for rollback.
- Checked ROS 2: `ros2 topic list` shows `/parameter_events` and `/rosout`. A `std_msgs/String` published with `ros2 topic pub` reached `ros2 topic echo` in another process. The default RMW is `rmw_fastrtps_cpp`.
- Checked that the existing stack still works: `pip check` is clean, the harness tests pass (18), `vla.mlx_parity --seed 0` passes, and a short MLX LIBERO run (working configuration, `--latency-only`) gives 113.4 ms in-loop p50, the same as the full run before the install (113.5 ms).

**Found**

- **RoboStack replaces pip numpy.** Unpinned, the solver installs conda `numpy` 2.5.5 over lerobot's pip-installed 2.2.6. Pinning `numpy=2.2.6` keeps the version.
- **Duplicate OpenMP runtime.** conda-forge's numpy 2.2.6 linked OpenBLAS and `llvm-openmp`. Importing torch with it then aborted with "OMP: Error #15", because torch's wheel ships its own `libomp.dylib`. Switching conda's BLAS to Accelerate (`libblas=*=*accelerate`) fixed it. The pip wheel already used Accelerate (D-033).
- **Zenoh is available.** `ros-jazzy-rmw-zenoh-cpp` 0.2.13 is published for osx-arm64 and linux-64, so Phase 3's ROS 2 over Zenoh has packages on both machines. It is not installed yet.

**Next**

- Mac: measure the wired-LAN round trip once the machines are connected (Mac plan).
- RTX laptop: install RoboStack Jazzy at the start of Phase 2. Do a dry run there first to check whether it replaces pip numpy or adds a second `libomp` there too.

### 2026-11-30: Phase 1 optimization 6: INT8 quantization (W8A8)

**Done**

- Profiled one compiled chunk of the working configuration with synthetic inputs of the real shapes: 38.3 ms of GPU kernel time in a 39.1 ms chunk, led by GEMMs (about 75%, mostly BF16) and memory-efficient attention (15%). Eager, with a sync between stages: vision tower and connector 12.5 ms per image, VLM prefix 9.8 ms, each denoising step 9.1 ms.
- Benchmarked compiled dynamic W8A8 GEMMs (`torch._int_mm`) against BF16 at the model's shapes: 1.77 to 1.84× on the vision MLP, 1.48× on vision attention projections, 1.33 to 1.39× on the VLM prefix, 0.91× on the 50-token action expert.
- Added `--quantize w8a8` to [`vla/libero_eval.py`](../vla/libero_eval.py), implemented in [`vla/quantize.py`](../vla/quantize.py) (D-032), with tests in [`bench/tests/test_quantize.py`](../bench/tests/test_quantize.py). It replaces the 185 linears of the vision tower, connector and VLM text model, after the precision conversion and before `--compile`. The expert stays BF16, at the user's choice. A latency-only check had 0 graph breaks.
- Ran the full 400-episode protocol with `--quantize w8a8 --compile reduce-overhead` on top of 3 steps and 25 actions, from commit `0f9ed6d` with a clean tree, on AC power. 30 minutes. Records: `results/phase1/smolvla_*_native_num_steps3_n_action_steps25_w8a8_compile_reduce_overhead-*.json`.

| Variant | Success (400 eps) | Spatial / Object / Goal / Long | Paired vs compiled BF16 (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Peak allocated |
|---------|-------------------|--------------------------------|--------------------------------------------|-------------------|--------------------------|------------------|----------------|
| `..._compile_reduce_overhead` (working configuration) | 76.0% (304) | 72 / 84 / 80 / 68% | — | 43.1 / 44.1 ms | 41.5 / 42.2 ms | 3,405 | 925 MiB |
| `..._w8a8_compile_reduce_overhead` | 74.0% (296) | 73 / 80 / 77 / 66% | 28 / 20, p = 0.31 | **30.7 / 31.8 ms** | 30.8 / 31.8 ms | 3,453 | 672 MiB (990 MiB while converting) |

**Found**

- **W8A8 is 1.40× faster** than compiled BF16 (43.1 to 30.7 ms in-loop p50) and 4.6× faster than the 10-step baseline. Against eager 3 steps / 25 actions, success is 296 against 307 (36 lost, 25 gained, p = 0.20).
- **Success drops 2 points, not significantly.** With about 50 discordant episodes the test only detects differences of roughly 6 points (D-026), so a small regression is possible.
- **Numerical error is about 6× BF16's.** On a real LIBERO observation, against an FP32 reference: image features 3.6% (BF16 0.6%), layer-15 prefix V 6.3% (1.3%), actions 3.9% (0.6%). The most sensitive linears are vision `fc2`, VLM `down_proj` and VLM q/k/v (D-032).
- **Memory:** steady-state peak 672 MiB against 922 MiB. The in-loop record shows 990 MiB because its peak counter covers the one-time weight conversion (measured at 989.6 MiB).
- **The user kept compiled BF16 as the working configuration.** W8A8 is a Pareto point.

**Next**

- See **Resume here** above.

### 2026-11-30: MLX, 3 denoising steps and 25 actions per chunk

**Done**

- Ran the full 400-episode protocol on the compiled MLX backend with `--policy-override num_steps=3 --policy-override n_action_steps=25`, on the `mlx` branch from commit `c655765` with a clean tree and on AC power. Evaluation took 32.5 minutes.
- Records: [`smolvla_libero_eval_mlx_native_num_steps3_n_action_steps25-20261130T161023.json`](../results/phase1/smolvla_libero_eval_mlx_native_num_steps3_n_action_steps25-20261130T161023.json) and [`smolvla_chunk_latency_mlx_native_num_steps3_n_action_steps25-20261130T164258.json`](../results/phase1/smolvla_chunk_latency_mlx_native_num_steps3_n_action_steps25-20261130T164258.json). The harness record has per-episode outcomes, so no `eval_info.json` copy is needed for `compare_paired.py`.

| Variant | Success (400 eps) | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Peak memory |
|---------|-------------------|--------------------------------|-------------------|--------------------------|------------------|-------------|
| MLX, 3 steps, 25 actions | 74.25% (297; 95% CI 69.7-78.3%) | 74 / 74 / 83 / 66% | 113.5 / 126.7 ms | 113.6 / 114.2 ms | 3,448 | 1,433 MiB |
| RTX, 3 steps, 25 actions (eager) | 76.75% (307; 95% CI 72.4-80.6%) | 74 / 79 / 86 / 68% | 72.9 / 77.0 ms | 70.1 / 70.9 ms | 3,381 | 924 MiB |

**Found**

- **Same success as the RTX at 25 actions.** Against the matching eager RTX run, MLX gained 22 and lost 32 episodes, exact paired p = 0.22. Against the compiled RTX working configuration (304/400), p = 0.41.
- **On MLX, 10 actions is significantly better than 25.** Against the MLX 3-step, 10-action run (325/400), 25 actions lost 49 and gained 21 episodes, p = 0.0011. On the RTX the same comparison went the same way but was not significant (p = 0.064, D-028).
- **25 actions beat 50.** Against the MLX 3-step, 50-action run (261/400), 25 actions gained 66 and lost 30 episodes, p = 0.00031.
- **Denoising steps still do not matter.** Against the MLX 10-step, 25-action run (299/400), 3 steps gained 21 and lost 23 episodes, p = 0.88. This isolates the action-count effect that the previous entry could not.
- **Chunk latency does not depend on the action count:** 113.5 ms with 25 actions against 113.1 ms with 10. With 25 actions, the loop runs 3,448 chunk inferences instead of 7,774.

**Next**

- The user reviewed the 10-action MLX result and kept 25 actions in the working configuration (D-028). 10 still needs about 2.3× more inferences.
- The MLX action-count points for the Pareto chart are complete. Remaining Mac tasks are ROS 2 from RoboStack and the wired-LAN round trip, both before Phase 3 (Mac plan).

### 2026-11-30: `main` is the common branch again

**Done**

- Fast-forwarded `main` from `85481f0` to `1a9d8d6`, the `mlx` merge that already contained all of `rtx`. No conflicts. Harness tests pass on the RTX laptop (11 passed, 2 MLX-only skipped).
- Recorded the branch workflow as D-031, superseding D-027: `main` is the common branch, `rtx` and `mlx` stay as machine branches merged into it. Brought `rtx` and `mlx` to the same commit as `main` and pushed all three.

**Next**

- Each machine continues on its own branch from `origin/main` (see Resume here, item 5).

### 2026-11-30: merged the RTX `torch.compile` work into `mlx`

**Done**

- Merged `origin/rtx` (`ff3e7df`, `e8e6244`: the `--compile` hook and its full run) into `mlx` with a merge commit (D-027).
- The RTX had used D-029 for `torch.compile`, which collided with the Mac's MLX-port decision (renumbered to D-029 in the previous merge, which was not pushed yet). The RTX's D-029 keeps its number, because it is pushed and cited in [`vla/compile.py`](../vla/compile.py) and `vla/libero_eval.py`. The MLX port is now **D-030**.
- [`vla/libero_eval.py`](../vla/libero_eval.py) now has both the Mac's `--backend mlx`/`--device mps` support and the RTX's `--compile`. `--compile` with `--backend mlx` is rejected: it would wrap the PyTorch `sample_actions` that the MLX backend replaces.

**Found**

- The RTX working configuration is now 3 steps, 25 actions and `--compile reduce-overhead`: 76.0% at 43.1 ms in-loop p50 (D-029).
- The two machines agree at 3 steps and 10 actions (RTX 80.8%, MLX 81.25%, p = 0.88, see the next entry).

**Next**

- See **Resume here** above.

### 2026-11-30: MLX, 3 denoising steps and 10 actions per chunk

**Done**

- Ran the full 400-episode protocol on the compiled MLX backend with `--policy-override num_steps=3 --policy-override n_action_steps=10`, from commit `48b5d0e` with a clean tree and on AC power. Evaluation took 39.3 minutes.
- Records: [`smolvla_libero_eval_mlx_native_num_steps3_n_action_steps10-20261130T125736.json`](../results/phase1/smolvla_libero_eval_mlx_native_num_steps3_n_action_steps10-20261130T125736.json) and [`smolvla_chunk_latency_mlx_native_num_steps3_n_action_steps10-20261130T133705.json`](../results/phase1/smolvla_chunk_latency_mlx_native_num_steps3_n_action_steps10-20261130T133705.json).

| Variant | Success (400 eps) | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Peak memory |
|---------|-------------------|--------------------------------|-------------------|--------------------------|------------------|-------------|
| MLX, 3 steps, 10 actions | 81.25% (325; 95% CI 77.1-84.8%) | 82 / 86 / 87 / 70% | 113.1 / 123.9 ms | 113.3 / 113.8 ms | 7,774 | 1,433 MiB |
| RTX, 3 steps, 10 actions | 80.75% (323) | 76 / 90 / 88 / 69% | 73.1 / 77.0 ms | 69.9 / 72.1 ms | 7,837 | 924 MiB |

**Found**

- Against MLX's 3-step, 50-action run (261/400), 10 actions gained 85 and lost 21 episodes, exact paired p = 2.6e-10.
- Against the matching RTX 3-step, 10-action run, MLX gained 22 and lost 20 episodes, p = 0.88.
- The previous MLX 25-action run used 10 denoising steps, not 3. It scored 299/400; against it, this run gained 48 and lost 22 episodes, p = 0.0025. The difference cannot be attributed to action count alone because both settings changed.

**Next**

- Run the 3-step, 25-action MLX configuration for a same-step-count comparison.

### 2026-11-30: Phase 1 optimization 5: `torch.compile`

**Done**

- Added `--compile MODE` to [`vla/libero_eval.py`](../vla/libero_eval.py), implemented in [`vla/compile.py`](../vla/compile.py) (D-029). It compiles `sample_actions` after the precision conversion, and first rewrites the SmolVLM vision position ids with `torch.where` to remove the one graph break.
- Checked lerobot's own `compile_model` override first: 42.5 ms microbenchmark p50, but with the vision embeddings falling back to eager. With the hook, an 8-task check (`libero_spatial` and `libero_10`, tasks 0 to 3) showed 0 graph breaks, one compiled graph and no recompiles between tasks.
- Swept the four compile modes with latency-only runs into `results/tmp/dev/` (same session, working configuration):

  | Mode | In-loop p50 / p99 | Microbenchmark p50 / p99 | Peak allocated | Cold compile |
  |------|-------------------|--------------------------|----------------|--------------|
  | eager | 67.5 / 68.4 ms | 63.0 / 65.0 ms | 924 MiB | — |
  | `default` | 44.1 / 45.1 ms | 41.4 / 42.0 ms | 948 MiB | about 50 s |
  | `reduce-overhead` | 42.9 / 43.1 ms | 40.0 / 40.8 ms | 925 MiB | about 46 s |
  | `max-autotune-no-cudagraphs` | 44.1 / 44.4 ms | 41.7 / 42.8 ms | 948 MiB | about 96 s |
  | `max-autotune` | 43.1 / 43.6 ms | 41.0 / 42.0 ms | 949 MiB | about 67 s |

- The user chose `reduce-overhead`. Ran the full 400-episode protocol with it, from commit `ff3e7df` with a clean tree, on AC power. 31 minutes (4.6 s per episode). Records: `results/phase1/smolvla_*_native_num_steps3_n_action_steps25_compile_reduce_overhead-*.json`.

| Variant | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | Paired vs eager 25 actions (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Peak allocated |
|---------|-------------------|--------------|--------------------------------|-----------------------------------------------|-------------------|--------------------------|------------------|----------------|
| `native` (10 steps, 50 actions, baseline) | 63.5% (254) | 58.7 to 68.1% | 61 / 69 / 73 / 51% | — | 142.6 / 158.3 ms | 145.9 / 147.9 ms | 1,960 | 923 MiB |
| `native_num_steps3_n_action_steps25` (eager) | 76.8% (307) | 72.4 to 80.6% | 74 / 79 / 86 / 68% | — | 72.9 / 77.0 ms | 70.1 / 70.9 ms | 3,381 | 924 MiB |
| `..._compile_reduce_overhead` | **76.0%** (304) | 71.6 to 79.9% | 72 / 84 / 80 / 68% | 26 / 23, p = 0.78 | **43.1 / 44.1 ms** | 41.5 / 42.2 ms | 3,405 | 925 MiB |

**Found**

- **`torch.compile` does not change success** (p = 0.78 against eager) and makes the chunk **1.69× faster** in the loop (72.9 to 43.1 ms p50) and in the microbenchmark (70.1 to 41.5 ms). Against the 10-step baseline it is 3.31× faster, with success up 12.5 points (23 lost, 73 gained, p = 3.1e-07).
- **p99 tightens:** the in-loop p99 is now 1.0 ms above p50, against 4.1 ms eager.
- **All modes are within 1.5 ms of each other.** CUDA graphs are captured (the whole `sample_actions` replays as one graph) but save only about 1 ms over `default`, so after fusion the chunk is bound by GPU work, not by kernel launches. Autotuning brought nothing.
- **Memory is unchanged** at 925 MiB. `default` and `max-autotune` use about 25 MiB more.
- **Compile cost:** the first chunk took 46 to 96 s with a cold inductor cache and 7.4 s in the full run, where the cache was warm from the sweep. The in-loop warm-up discards it.
- The in-loop to microbenchmark gap shrank to 1.6 ms. `libero_spatial` task 5 is still 0/10.
- The system clock moved from 2026-11-27 to 2026-11-30 during the session, so the full-run records carry the 2026-11-30 date.

### 2026-11-30: merged the RTX and Mac lines, paired comparisons across machines

**Done**

- Merged `origin/rtx` (`d676e0b`) into `mlx` with a merge commit (D-027). Both sides had added a D-025; the RTX's D-025 to D-028 keep their numbers and the Mac's MLX-port decision became D-029 (renumbered again to D-030 in the next merge).
- Committed the lerobot `eval_info.json` files of the six curated Mac runs (MPS baseline, both MLX baselines, MLX 5 and 3 steps, MLX `n_action_steps=25`) under `results/phase1/lerobot_eval_info/`, so `compare_paired.py` can pair them (D-026).

| Base | Variant | Success | Lost / gained, p |
|------|---------|---------|------------------|
| RTX `native` (63.5%) | MPS `native` | 64.0% | 40 / 42, p = 0.91 |
| RTX `native` | MLX `native` (compiled) | 64.8% | 41 / 46, p = 0.67 |
| RTX `native` | MLX `num_steps3` | 65.2% | 40 / 47, p = 0.52 |
| MLX `native` (64.8%) | MLX `num_steps5` | 63.8% | 32 / 28, p = 0.70 |
| MLX `native` | MLX `num_steps3` | 65.2% | 29 / 31, p = 0.90 |
| MLX `native` | MLX `n_action_steps25` (10 steps) | 74.8% | 29 / 69, **p = 6.6e-05** |
| MLX `n_action_steps25` (10 steps) | RTX `num_steps3_n_action_steps25` | 76.8% | 24 / 32, p = 0.35 |

**Found**

- **The backends agree on success.** MPS and MLX match the RTX baseline episode by episode as closely as RTX variants match each other (about 80% of episodes agree, the rest split evenly). The MLX port does not cost accuracy.
- **The 25-action gain reproduces on the Mac**, with the same significance as on the RTX, and the two machines' 25-action runs do not differ significantly.

**Next**

- See **Resume here** above.

### 2026-11-27: MLX: 3 denoising steps, and 25 executed actions per chunk

**Done**

- Ran the full protocol on the compiled MLX graph with `--policy-override num_steps=3` and, separately, `--policy-override n_action_steps=25`, both from commit `d745cdf` with a clean tree on AC power. They took 32 and 34 minutes. `n_action_steps=10` was started and then stopped before it wrote any records, because the user decided it is not needed.
- Records: [`smolvla_libero_eval_mlx_native_num_steps3-20261127T114419.json`](../results/phase1/smolvla_libero_eval_mlx_native_num_steps3-20261127T114419.json), [`smolvla_chunk_latency_mlx_native_num_steps3-20261127T121553.json`](../results/phase1/smolvla_chunk_latency_mlx_native_num_steps3-20261127T121553.json), [`smolvla_libero_eval_mlx_native_n_action_steps25-20261127T121611.json`](../results/phase1/smolvla_libero_eval_mlx_native_n_action_steps25-20261127T121611.json), [`smolvla_chunk_latency_mlx_native_n_action_steps25-20261127T125033.json`](../results/phase1/smolvla_chunk_latency_mlx_native_n_action_steps25-20261127T125033.json).

| MLX, native | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | s per episode |
|---|---|---|---|---|---|---|---|
| 10 steps, 50 actions | 64.8% (259) | 59.9-69.3% | 64 / 67 / 77 / 51% | 159.5 / 167.7 ms | 150.9 / 151.5 ms | 1932 | 4.96 |
| 5 steps, 50 actions | 63.8% (255) | 58.9-68.3% | 57 / 67 / 83 / 48% | 133.0 / 141.5 ms | 124.7 / 125.3 ms | 1955 | 4.88 |
| 3 steps, 50 actions | 65.2% (261) | 60.5-69.8% | 63 / 69 / 81 / 48% | 122.1 / 131.1 ms | 113.7 / 119.3 ms | 1930 | 4.71 |
| 10 steps, 25 actions | **74.8% (299)** | 70.3-78.8% | 72 / 76 / 87 / 64% | 151.7 / 165.7 ms | 151.6 / 152.1 ms | 3404 | 5.13 |

MLX peak memory is 1433 MiB in all four runs.

**Found**

- **3 denoising steps keep success** (65.2%, within noise of 10 steps). In-loop p50 falls another 8% from 5 steps (133.0 -> 122.1 ms). The expert's share is now small, so the vision tower dominates even more.
- **Executing 25 of the 50 predicted actions raises success by 10 points** (64.8% -> 74.8%). The 95% intervals do not overlap, and every suite improves, with the largest gain on `libero_10` (51 -> 64%). This supports D-021's guess that executing fewer actions per chunk explains part of the gap to the paper's numbers.
- Re-planning twice as often costs 1.76x as many chunk inferences (3404 against 1932), not 2x, because more episodes succeed and end early. For the same reason, wall time per episode rises only 3% (4.96 -> 5.13 s). Per-chunk latency is unchanged, as expected.

**Next**

- Combine the two on MLX: `num_steps=3` with `n_action_steps=25`, which should keep about 75% at about 122 ms per chunk.
- RTX: `num_steps=3` and `n_action_steps=25`, for matching Pareto points.


### 2026-11-27: MLX optimization 2: 5 denoising steps

**Done**

- Ran the full protocol with the compiled MLX graph and `--policy-override num_steps=5`, from commit `a7e2627` with a clean tree, 33 minutes. Records: [`smolvla_libero_eval_mlx_native_num_steps5-20261127T035918.json`](../results/phase1/smolvla_libero_eval_mlx_native_num_steps5-20261127T035918.json), [`smolvla_chunk_latency_mlx_native_num_steps5-20261127T043158.json`](../results/phase1/smolvla_chunk_latency_mlx_native_num_steps5-20261127T043158.json).

| Variant (native precision) | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Memory |
|---|---|---|---|---|---|---|
| MLX, 10 steps | 64.8% (259) | 59.9-69.3% | 64 / 67 / 77 / 51% | 159.5 / 167.7 ms | 150.9 / 151.5 ms | 1433 MiB peak |
| MLX, 5 steps | 63.8% (255) | 58.9-68.3% | 57 / 67 / 83 / 48% | 133.0 / 141.5 ms | 124.7 / 125.3 ms | 1433 MiB peak |
| RTX 4050, 5 steps (reference) | 64.5% (258) | 59.7-69.0% | 61 / 68 / 76 / 53% | 91.3 / 96.7 ms | 85.9 ms | 924 MiB peak |

**Found**

- As on the RTX, 5 steps keep success within noise. Latency falls 16.6% in the loop (159.5 -> 133.0 ms), which matches removing five of the ten ~5 ms compiled expert steps.
- The Mac is now 1.55x faster than its PyTorch MPS baseline (206.5 -> 133.0 ms) at the same success. At 5 steps the remaining time is mostly the vision tower, which is at the GPU's compute roofline, so further MLX gains need fewer image tokens or overlap with execution (asynchronous chunking), not faster kernels.

**Next**

- `num_steps=3` and `n_action_steps` below 50, run on both machines with the same overrides so the Pareto chart has matching points.


### 2026-11-27: MLX optimization 1: compiled graph, bit-identical

**Done**

- **Profiled** one chunk of the MLX network (`sample_actions`, 170 ms eager): vision tower and connector 88 ms (51%), VLM prefix 15 ms (9%), 10 expert steps of 7 ms (41%). lerobot's CPU-side image resizing and the conversion to MLX take under 1 ms, so moving resizing into MLX would gain nothing.
- **Three changes, all bit-identical to eager output** (checked on the checkpoint and by a unit test):
  - the cross-attention layers' K/V projections of the prefix do not depend on the denoising step, so they run once per chunk instead of 10 times (lerobot recomputes them every step): 170.9 -> 167.9 ms;
  - `mx.compile` of the expert step, which is bound by kernel launches (50 tokens per step): -> 156.5 ms;
  - `mx.compile` of the vision tower and the VLM prefix, which also fuses the FP32-then-round GELU/LayerNorm (D-030) into single kernels: -> 148.1 ms, p99 148.4 ms. Peak memory falls from 2000 to 1433 MiB because intermediates are no longer materialized.
- The evaluator resets MLX's peak counter after converting the weights and records `mlx_compiled`.

**Found**

- **The vision tower is at the GPU's compute roofline.** Measured MLX matmul throughput on this M4 Pro is 5.3 TFLOPS in BF16 and FP16 (4.8 in FP32) at the vision tower's shapes. The compiled tower does about 430 GFLOP (348 in projections and MLPs, 77 in attention over 2 x 1024 tokens) in 80 ms, about 5.4 TFLOPS. FP16 instead of BF16 is no faster.
- **Weight quantization does not help speed here.** At the vision tower's 2048 rows, 8- and 4-bit quantized matmuls are 7-10% slower than BF16 (dequantization overhead on compute-bound work). The expert's 720-wide inputs are not divisible by MLX's quantization group sizes (32/64/128), so its main projections cannot be quantized at all. Quantization stays a memory-footprint option only.

- **Full run** from commit `2330ce5` with a clean tree, 33 minutes. Success reproduced **259/400 exactly, with identical per-task counts**, as expected from bit-identical outputs and seeded episodes:

| MLX, native, 10 steps | Success | In-loop p50 / p99 | Microbenchmark p50 / p99 | MLX peak / active memory |
|---|---|---|---|---|
| Eager (`cfa9e05`) | 64.8% (259) | 185.2 / 193.5 ms | 175.2 / 177.0 ms | 2000 / 775 MiB |
| Compiled (`2330ce5`) | 64.8% (259), same per task | 159.5 / 167.7 ms | 150.9 / 151.5 ms | 1433 / 775 MiB |

  Records: [`smolvla_libero_eval_mlx_native-20261127T032513.json`](../results/phase1/smolvla_libero_eval_mlx_native-20261127T032513.json), [`smolvla_chunk_latency_mlx_native-20261127T035825.json`](../results/phase1/smolvla_chunk_latency_mlx_native-20261127T035825.json). The record name is unchanged; `metrics.mlx_compiled` and the commit tell the two runs apart.
- MLX is now 1.29x faster than PyTorch MPS in the loop (159.5 against 206.5 ms) and 1.12x slower than the RTX 4050 (142.6 ms).

**Next**

- `num_steps=5` on MLX, which removes half of the expert's 41%, for comparison with the RTX result (64.5% at 91.3 ms).


### 2026-11-27: SmolVLA ported to MLX

**Done**

- Added [`vla/mlx_smolvla.py`](../vla/mlx_smolvla.py), an MLX implementation of SmolVLA's network, and [`vla/mlx_backend.py`](../vla/mlx_backend.py), which runs a lerobot policy's network in MLX. `vla/libero_eval.py --backend mlx` uses it; lerobot keeps pre/post-processing and noise sampling on the CPU (D-030).
- Added [`vla/mlx_parity.py`](../vla/mlx_parity.py), a stage-by-stage comparison with lerobot against a PyTorch FP32 reference, and unit tests for RoPE, pixel shuffle, masks, the timestep embedding and the patch embedding. 17 tests pass.
- Parity (relative L2 error vs FP32, seed 0; PyTorch-native / MLX): image features 0.94% / 0.99%, prefix K layer 15 1.05% / 1.08%, velocity at step 0 0.68% / 0.61%, step 9 1.27% / 1.25%. Every stage on seeds 0, 3 and 5 is within 1.3x of PyTorch-native.
- Latency-only smoke (`tmp/mac-dev`, 3 short episodes): 183.5 ms in-loop p50 and 173.7 ms microbenchmark p50, against 209.6 and 200.6 ms for PyTorch MPS. The network alone takes about 156 ms when called directly; the rest is lerobot's CPU-side image resizing and input conversion.

**Found**

- **Fidelity details** that the port has to copy from lerobot, not from the model config: RoPE wavelength 10 000 instead of the config's 100 000; image features scaled by `sqrt(960)` rounded to BF16 (31.0) but language by the exact 30.98; the timestep rounded to FP32 before the FP64 sinusoid; the cross-attention layers project the cached post-RoPE VLM keys through the expert's own 320->320 K/V projections.
- **Rounding:** PyTorch evaluates GELU, SiLU and LayerNorm on BF16 tensors in FP32 and rounds once. MLX rounds after each primitive, which made the vision MLP's error 1.4x PyTorch's until those ops were computed in FP32.
- **Closed-loop actions are not a parity test** on random inputs: lerobot's own BF16 model on CPU ends 10% away from FP32 on seed 3 while MPS ends 0.5% away, and MLX ends ~10% away on 3 of 8 seeds. Per-step (teacher-forced) errors match PyTorch on every seed. Task success is the end-to-end check.
- MLX reports a real peak: about 1.4 GiB for the network in a standalone run, versus no peak counter on MPS.

- **Full run** from commit `cfa9e05` with a clean tree, 34 minutes (5.1 s per episode):

| Backend (native precision, 10 steps) | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Memory |
|---|---|---|---|---|---|---|
| PyTorch MPS | 64.0% (256) | 59.2-68.6% | 57 / 67 / 82 / 50% | 206.5 / 224.6 ms | 205.7 / 216.4 ms | 879 MiB current |
| MLX | 64.8% (259) | 59.9-69.3% | 64 / 67 / 77 / 51% | 185.2 / 193.5 ms | 175.2 / 177.0 ms | 2000 MiB peak, 775 MiB active |
| RTX 4050 CUDA (reference) | 63.5% (254) | | | 142.6 / 158.3 ms | 145.9 / 147.9 ms | 924 MiB peak |

  Records: [`smolvla_libero_eval_mlx_native-20261127T024335.json`](../results/phase1/smolvla_libero_eval_mlx_native-20261127T024335.json), [`smolvla_chunk_latency_mlx_native-20261127T031747.json`](../results/phase1/smolvla_chunk_latency_mlx_native-20261127T031747.json).
- Success matches PyTorch within noise, which is the end-to-end confirmation that closed-loop parity cannot give (see Found). MLX is 1.12x faster than MPS in the loop and 1.17x in the microbenchmark.
- The 2000 MiB MLX peak comes from eager inference materializing intermediates (775 MiB of weights stay resident); see the next entry for the compiled graph.

**Next**

- Optimize on MLX (next entry).


### 2026-11-27: Phase 1 optimization 4: execute 10 actions per chunk, and choice of 25

**Done**

- Ran the full 400-episode protocol with `num_steps=3` and `n_action_steps=10` in `native` precision, from commit `cd5481f` with a clean tree, on AC power. 37 minutes (5.5 s per episode, more than before because of the extra inferences). Records: `results/phase1/smolvla_*_native_num_steps3_n_action_steps10-*.json`.
- The user chose 25 actions per chunk for the working configuration (D-028).

| Variant | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | Paired vs 25 actions (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Peak allocated |
|---------|-------------------|--------------|--------------------------------|------------------------------------------|-------------------|--------------------------|------------------|----------------|
| `native_num_steps3` (50 actions) | 63.0% (252) | 58.2 to 67.6% | 64 / 67 / 72 / 49% | 76 / 21, p = 1.7e-08 | 70.4 / 77.3 ms | 66.7 / 68.5 ms | 1,968 | 923 MiB |
| `native_num_steps3_n_action_steps25` | 76.8% (307) | 72.4 to 80.6% | 74 / 79 / 86 / 68% | — | 72.9 / 77.0 ms | 70.1 / 70.9 ms | 3,381 | 923 MiB |
| `native_num_steps3_n_action_steps10` | **80.8%** (323) | 76.6 to 84.3% | 76 / 90 / 88 / 69% | 25 / 41, p = 0.064 | 73.1 / 77.0 ms | 69.9 / 72.1 ms | 7,837 | 923 MiB |

**Found**

- **10 actions is the best success so far, 80.8%**, 17.3 points above the 10-step baseline (paired p = 4.2e-13). Most of the gain over 25 actions is in `libero_object` (79 to 90%); the other suites move by 2 points or less.
- **The gain from 25 to 10 actions is not significant** (p = 0.064), while it costs 2.3× more chunk inferences. Success rises steeply from 50 to 25 actions and then levels off.
- **Per-chunk latency does not depend on `n_action_steps`** (70.4, 72.9 and 73.1 ms in the loop), so the cost is only in how often inference runs.
- At 20 Hz control, a 10-action chunk must arrive within 500 ms and a 25-action chunk within 1.25 s. The current 73 ms fits both, with room for heavier optimizations to trade some latency for memory.
- `libero_spatial` task 5 is still 0/10, and `libero_10` tasks 0 and 4 are at 3/10.

**Next**

- See **Resume here** above.

### 2026-11-27: Phase 1 optimization 3: execute 25 actions per chunk instead of 50

**Done**

- Ran the full 400-episode protocol with `num_steps=3` and `n_action_steps=25` in `native` precision, from commit `7212874` with a clean tree, on AC power. 32 minutes (4.7 s per episode). Records: `results/phase1/smolvla_*_native_num_steps3_n_action_steps25-*.json`. This is the first record with per-episode outcomes stored in it (D-026).
- `compare_paired.py` now prints p-values with two significant figures, so very small values no longer show as `0.00`.

| Variant | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | Paired vs `native_num_steps3` (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 / p99 | Chunk inferences | Peak allocated |
|---------|-------------------|--------------|--------------------------------|---------------------------------------------------|-------------------|--------------------------|------------------|----------------|
| `native` (10 steps, 50 actions, baseline) | 63.5% (254) | 58.7 to 68.1% | 61 / 69 / 73 / 51% | not significant, p = 0.89 (previous entry) | 142.6 / 158.3 ms | 145.9 / 147.9 ms | 1,960 | 923 MiB |
| `native_num_steps3` (50 actions) | 63.0% (252) | 58.2 to 67.6% | 64 / 67 / 72 / 49% | — | 70.4 / 77.3 ms | 66.7 / 68.5 ms | 1,968 | 923 MiB |
| `native_num_steps3_n_action_steps25` | **76.8%** (307) | 72.4 to 80.6% | 74 / 79 / 86 / 68% | 21 / 76, **p = 1.7e-08** | 72.9 / 77.0 ms | 70.1 / 70.9 ms | 3,381 | 923 MiB |

**Found**

- **Re-planning every 25 actions raises success by 13.8 points**, the first significant change in Phase 1. Against the 10-step baseline it is 21 lost and 74 gained, p = 4.2e-08. The 95% interval no longer overlaps the baseline's. This is consistent with D-021: the checkpoint's own setting of 50 open-loop actions was the main reason for its low score.
- **Every suite improves**, most of all long-horizon `libero_10` (49 to 68%) and `libero_goal` (72 to 86%). `libero_spatial` task 5 is still 0/10.
- **Per-chunk latency is unchanged** within noise (72.9 against 70.4 ms in the loop), as expected: the chunk is the same size, it is just executed for half as long. **Inference per episode rises** by about 1.7× (3,381 against 1,968 chunks), less than 2× because successful episodes end earlier. Evaluation wall time even fell slightly, because successes end sooner than the step limit.
- For a real-time controller this is the trade-off to watch: at 25 actions per chunk, the policy must return within the time 25 actions take to execute, not 50.

**Next**

- See **Resume here** above.

### 2026-11-27: Phase 1 optimization 2: denoising-step sweep finished, 3 steps chosen

**Done**

- Resumed on the RTX laptop while the Mac benchmarks. Mac commits on its `main` are not pushed, so RTX work now goes on the local branch `rtx` (D-027).
- Ran the full 400-episode protocol with `num_steps=3` and `num_steps=2` in `native` precision on 2026-11-19, from commit `85481f0` with a clean tree. 34 and 33 minutes (5.0 and 4.9 s per episode), on AC power. Records: `results/phase1/smolvla_*_native_num_steps{3,2}-*.json`.
- Added [`scripts/compare_paired.py`](../scripts/compare_paired.py): an exact McNemar test on matched episodes (D-026). The wrapper now stores per-episode outcomes (`episode_successes`) in each record. The lerobot `eval_info.json` files of the seven earlier full runs are committed under `results/phase1/lerobot_eval_info/`, so the paired numbers can be reproduced.
- Chose 3 steps as the working default for the remaining Phase 1 steps (D-025, the user's choice).

| Variant | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | Paired vs `native` (base-only / variant-only, p) | In-loop p50 / p99 | Microbenchmark p50 / p99 | Peak allocated |
|---------|-------------------|--------------|--------------------------------|--------------------------------------------------|-------------------|--------------------------|----------------|
| `native` (10 steps, baseline) | 63.5% (254) | 58.7 to 68.1% | 61 / 69 / 73 / 51% | — | 142.6 / 158.3 ms | 145.9 / 147.9 ms | 923 MiB |
| `native_num_steps5` | 64.5% (258) | 59.7 to 69.0% | 61 / 68 / 76 / 53% | 30 / 34, p = 0.71 | 91.3 / 96.7 ms | 85.9 / 87.7 ms | 923 MiB |
| `native_num_steps3` | **63.0%** (252) | 58.2 to 67.6% | 64 / 67 / 72 / 49% | 29 / 27, p = 0.89 | **70.4 / 77.3 ms** | 66.7 / 68.5 ms | 923 MiB |
| `native_num_steps2` | 62.0% (248) | 57.2 to 66.6% | 59 / 63 / 74 / 52% | 33 / 27, p = 0.52 | 61.7 / 66.3 ms | 57.5 / 60.9 ms | 923 MiB |

**Found**

- **Success does not depend on the step count between 2 and 10.** All paired p-values are 0.52 or above. About 85% of episodes have the same outcome as the baseline; the rest split almost evenly. The precision modes behave the same way against `native` (fp16 p = 0.35, fp32 p = 1.00, tf32 p = 0.89).
- **Latency is linear in the step count.** A least-squares fit over the four points gives about 41 ms fixed plus 10.2 ms per step in the loop (residuals under 1 ms), and 33 ms plus 11.2 ms per step in the microbenchmark. The earlier two-point fit (26 + 12 ms) underestimated the fixed part.
- **Speed-up over the baseline (in-loop p50):** 1.56× at 5 steps, 2.03× at 3 and 2.31× at 2. At 3 steps the fixed prefix (image encoding and VLM) is already about 58% of the chunk time, so fewer steps have little left to give; `torch.compile`, quantization and TensorRT on the backbone are the next levers.
- **In-loop stays about 4 ms above the microbenchmark** at 2, 3 and 5 steps, the reverse of the 10-step baseline (D-023).
- `libero_spatial` task 5 scores 0/10 at every step count and precision, which confirms it is a checkpoint weakness.
- Memory is unchanged at 923 MiB: the step count only changes how often the action expert runs.

**Next**

- See **Resume here** above.

### 2026-11-19: Mac environment and MPS baseline

**Done**

- Created `sixgig` from [`env/osx-arm64.yml`](../env/osx-arm64.yml) on macOS 26.6.2 arm64 with Python 3.12.16.
- LeRobot 0.7.0 gates `hf-libero` behind a Linux-only extra. Added `hf-libero==0.1.5` explicitly to the Mac environment; its dry-run resolution selected MuJoCo 3.8.1 and robosuite 1.4.0.
- Verified torch 2.14.1 reports MPS available, MLX 0.32.4 selects `Device(gpu, 0)`, mlx-vlm is 0.7.12, and MuJoCo 3.8.1 renders with `MUJOCO_GL=cgl`.
- `pip check` is clean; all 12 benchmark and evaluator tests pass.
- Installed the Mac LIBERO dependency and wrote `~/.libero/config.yaml`.
- Added `--device mps` to the evaluator, using MPS synchronization and current-memory counters. macOS defaults to MuJoCo `cgl`; MPS does not expose a peak-memory counter like CUDA.
- The latency-only MPS smoke completed: 209.6 ms in-loop p50, 200.6 ms microbenchmark p50, and 879 MiB current allocated memory. It reported 2/3 successes, which is not a meaningful success estimate. Scratch records are under `results/tmp/mac-dev/`.
- The full 400-episode baseline completed in 38m34s: 64.0% success (256/400; 95% Wilson interval 59.2%-68.6%), with 206.5 ms in-loop p50 / 224.6 ms p99 and 205.7 ms microbenchmark p50 / 216.4 ms p99. MPS current allocated memory was 879 MiB; driver-allocated memory was 1308 MiB.
- Curated records: [`smolvla_libero_eval_mps_native-20261119T204746.json`](../results/phase1/smolvla_libero_eval_mps_native-20261119T204746.json) and [`smolvla_chunk_latency_mps_native-20261119T212630.json`](../results/phase1/smolvla_chunk_latency_mps_native-20261119T212630.json).

**Next**

- Port SmolVLA to MLX on the Mac (Phase 1 step 3); start with the vision encoder and language backbone through mlx-vlm, then the action expert.

### 2026-11-18: Phase 1 optimization 1: 5 denoising steps instead of 10

**Done**

- Ran the full 400-episode protocol with `--policy-override num_steps=5` in `native` precision, from commit `37f564c` with a clean tree. It took 32 minutes (4.8 s per episode). Records: `results/phase1/smolvla_*_native_num_steps5-*.json`.

| Variant | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Peak allocated |
|---------|-------------------|--------------|--------------------------------|-------------------|--------------------------|----------------|
| `native` (10 steps, baseline) | 63.5% (254) | 58.7 to 68.1% | 61 / 69 / 73 / 51% | 142.6 / 158.3 ms | 145.9 / 147.9 ms | 923 MiB |
| `native_num_steps5` | **64.5%** (258) | 59.7 to 69.0% | 61 / 68 / 76 / 53% | **91.3 / 96.7 ms** | 85.9 / 87.7 ms | 923 MiB |

**Found**

- **Success is unchanged:** 64.5% against 63.5%, with almost identical 95% intervals. The same `libero_spatial` task 5 scores 0/10 in both runs, so it is a checkpoint weakness, not noise.
- **Latency drops 1.56× in the loop** (142.6 to 91.3 ms p50) **and 1.70× in the microbenchmark.** Memory is unchanged: the denoising loop reuses the same buffers.
- **Cost model:** the two microbenchmark points fit about 26 ms of fixed cost (image encoding and the VLM prefix, run once per chunk with the KV cache) plus about 12 ms per denoising step. So 10 steps spend about 82% of the time in the action expert. This predicts about 62 ms for 3 steps and 50 ms for 2. Below that, the fixed prefix dominates, and quantization or TensorRT of the backbone is what helps.
- **In-loop p50 is now above the microbenchmark** (91.3 against 85.9 ms), the reverse of the baseline (D-023). The gap is about 5 ms in both runs, in opposite directions, so the two measures should keep being reported separately.

**Next**

- See **Resume here** above.

### 2026-11-18: Phase 1 optimization started: policy overrides, commands reference, Mac plan

**Done**

- Added `--policy-override KEY=VALUE` and `--tag` to [`vla/libero_eval.py`](../vla/libero_eval.py) (D-023). Overrides are forwarded to `lerobot-eval` as `--policy.KEY=VALUE`, and record names get a suffix such as `_num_steps5`.
- Checked it with a latency-only run of `num_steps=5` into `results/tmp/dev/`: the record reports `denoise_steps: 5`, and the microbenchmark p50 fell from 145.9 ms to 80.0 ms. The 3 short episodes say nothing about success yet.
- Added [`scripts/summarize_results.py`](../scripts/summarize_results.py), which prints one line per record: success, p50/p99, peak memory, denoising steps, `n_action_steps` and commit.
- Added [commands.md](./commands.md), a reference of the commands used in the project.
- Drafted [`env/osx-arm64.yml`](../env/osx-arm64.yml) for the Mac: Python 3.12, torch 2.14.1 (MPS), MuJoCo 3.8.1, lerobot 0.7.0, mlx 0.32.4 and mlx-vlm 0.7.12. All pinned versions have macOS arm64 wheels for Python 3.12 (torch needs macOS 14 or newer), and mlx-vlm's `transformers>=5.14` fits lerobot's `>=5.22,<5.23`. It has not been created on a Mac yet.
- Added the **Mac plan** above.
- Health check after resuming: `pip check` is clean, the 8 harness tests pass, and the quick smoke suite (`tmp/smoke`) passes 4/4 with numbers matching Phase 0.

**Next**

- See **Resume here** above.

### 2026-11-18: Phase 1 baseline: SmolVLA on LIBERO in four precision modes

**Done**

- Got the evaluation wrapper working (D-023). The output-directory fix and the stored-dtype precision modes (D-022) both worked on the first run.
- Fixed `--latency-only`: one episode can succeed after 2 chunk inferences, fewer than the 3 warm-up calls, so it now runs 3 short episodes.
- The microbenchmark now runs under `torch.inference_mode()`, like lerobot's rollout loop. This made no measurable difference.
- Ran latency-only checks for all four modes into the gitignored `results/tmp/dev/` and deleted the records of the earlier failed runs.
- Ran the full baseline: 4 suites × 10 tasks × 10 episodes = 400 episodes per mode, seed 1000, batch size 1. Each mode took 34 to 40 minutes, about 5 to 6 s per episode, and 2.5 hours in total. On AC power, with no other GPU load.
- Records are in [`results/phase1/`](../results/phase1/), two per mode, all with a clean tree. They were produced from commit `8c7d1ce`. After the runs, that commit was reworded to `33e4f24` to remove a co-author trailer (D-018). The tree is identical.
- D-022 is now Accepted. D-021 and D-023 have new consequences.

**Phase 1 baseline results (RTX 4050 Laptop, 60 W cap)**

| Mode | Success (400 eps) | 95% interval | Spatial / Object / Goal / Long | In-loop p50 / p99 | Microbenchmark p50 / p99 | Peak allocated |
|------|-------------------|--------------|--------------------------------|-------------------|--------------------------|----------------|
| `native` (BF16 + FP32 projections) | **63.5%** (254) | 58.7 to 68.1% | 61 / 69 / 73 / 51% | **142.6 / 158.3 ms** | 145.9 / 147.9 ms | **923 MiB** |
| `fp16` | 61.5% (246) | 56.6 to 66.1% | 59 / 64 / 75 / 48% | 148.3 / 168.1 ms | 155.7 / 159.4 ms | 975 MiB |
| `tf32` | 63.0% (252) | 58.2 to 67.6% | 59 / 70 / 80 / 43% | 180.3 / 201.6 ms | 185.9 / 190.4 ms | 1797 MiB |
| `fp32` | 63.7% (255) | 58.9 to 68.3% | 65 / 67 / 74 / 49% | 208.6 / 225.6 ms | 218.6 / 232.3 ms | 1797 MiB |

Each in-loop row has about 1,960 timed chunk inferences, after discarding 3 warm-up calls. The microbenchmark uses 100 calls after 10 warm-up calls.

**Found**

- **Precision does not affect success.** All four 95% intervals overlap, and the spread between modes (2.2 points) is well inside the interval width.
- **`native` BF16 is the fastest and smallest.** `fp32` is 1.46× slower and `tf32` 1.26× slower. They also double the memory. `fp32` hit the 60 W power cap at 90 °C in the microbenchmark.
- **FP16 brings nothing over BF16** on Ada. It is 4% slower and uses 52 MiB more, presumably from casts at the FP32 projection boundaries. There is no reason to prefer it.
- **Inference is a small part of rollout time.** One chunk inference (about 143 ms) covers 50 environment steps, which take about 1.1 s at 45 steps/s. Optimizing latency matters for real-time control rate, not for evaluation time.
- **Success is well below the SmolVLA paper.** Our 63.5% compares with about 87% average in the paper. `libero_10` (long-horizon) is weakest at 51%, and one `libero_spatial` task scored 0/10. The checkpoint revision, rename map and policy settings all match the training config (D-021), so this is recorded as the measured baseline, not a setup bug.
- **Microbenchmark vs in-loop:** the microbenchmark p50 is consistently 2 to 5% higher than in-loop p50 (D-023). The 3-sample in-loop numbers from latency-only checks vary by ±10 ms, so they only show that a mode runs.

**Next**

- See **Resume here** above.

### 2026-11-18: Phase 1 started: LIBERO, SmolVLA and the evaluation wrapper (paused)

**Done**

- Installed `lerobot[smolvla,libero]==0.7.0` into `sixgig`.
  - It brought transformers 5.22.2, robosuite 1.4.0, hf-libero 0.1.5 and accelerate 1.16.
  - numpy went from 2.5.5 to 2.2.6, and MuJoCo was pinned to 3.8.1 (D-019).
  - `pip check` is clean, and [`env/linux-64.yml`](../env/linux-64.yml) is updated.
- Moved CMake from conda to pip, 4.1.3 (D-020).
- Re-ran the Phase 0 smoke suite after the install into the scratch suite `tmp/after-lerobot`. All four pass, with numbers matching Phase 0.
- Added [`scripts/setup_libero.py`](../scripts/setup_libero.py), which writes LIBERO's config without the stdin prompt (D-024).
- Chose the policy `lerobot/smolvla_libero`, pinned to revision `a24f1f3804` (D-021).
- Checked the stock pipeline end to end with plain `lerobot-eval` on `libero_spatial` task 0, 2 episodes and seed 1000: **2/2 successes** (Wilson 95% interval 34% to 100%).
  - The evaluation took 127 s, about 63 s per episode including model load and warm-up.
  - Rollout ran at about 45 to 49 environment steps per second, and the second episode succeeded around step 79.
  - Output is in `results/tmp/lerobot-eval-check/run3/`, with 2 videos.
- Wrote the Phase 1 code (D-022, D-023). It has not yet completed a run:
  - [`vla/precision.py`](../vla/precision.py): precision modes.
  - [`vla/libero_eval.py`](../vla/libero_eval.py): wraps `lerobot-eval`, adds in-loop chunk timing and a microbenchmark, and writes harness records.
- Downloads so far: about 2.8 GB in the Hugging Face cache (checkpoint and SmolVLM2 tokenizer files) plus LIBERO assets in `~/.cache/libero/assets`. About 56 GB of disk is free.

**Found**

- **LIBERO prompts on first import:** it asks on stdin and fails under `conda run`. Fixed by D-024.
- **Camera names don't match:** `lerobot-eval` needs the camera rename map (D-021), or it stops with "Checkpoint feature missing from the simulator".
- **Checkpoint is mixed precision:** 446.8M parameters are BF16 and 3.3M are FP32 (projections). Casting the whole policy to BF16 failed with "mat1 and mat2 must have the same dtype". Led to D-022.
- **Output directory:** lerobot creates its output directory only when it saves videos. With videos disabled, writing `task_descriptions.json` failed. Fixed in the wrapper, not yet re-run.
- **Model config:** chunk size 50, `n_action_steps` 50, 10 flow-matching steps, KV cache on (`use_cache`), 512×512 padded image resize. These are the defaults Phase 1 starts optimizing from.

**Next**

- See **Resume here** above.

### 2026-11-18: Phase 0 environment and benchmark harness

**Done**

- Created the `sixgig` conda environment from [`env/linux-64.yml`](../env/linux-64.yml). It takes 15 GB.

  | Component | Version |
  |-----------|---------|
  | Python | 3.12.16 |
  | torch / torchvision | 2.14.1+cu126 / 0.29.1+cu126 (cuDNN 9.10.2) |
  | nvcc | 12.6.85, conda-forge |
  | Host compiler | GCC 13.4, conda-forge |
  | CMake | 4.5.0 |
  | TensorRT | 11.4.0.106 (`tensorrt-cu12`) |
  | MuJoCo | 4.0.1 |
  | numpy | 2.5.5 |

- Built the benchmark harness in [`bench/`](../bench/) (D-016), with 8 unit tests that pass.
- Wrote four smoke workloads. All pass from commit `7729dc9` with a clean tree. Records are in [`results/phase0/`](../results/phase0/).
- Confirmed D-008 and D-009, and recorded D-016 (harness design), D-017 (strongly typed TensorRT networks) and D-018 (no co-author trailer). Added glossary entries for the harness and environment.
- Removed the Copilot `Co-authored-by` trailer from all commits at the user's request (D-018). The file contents are unchanged.

**Phase 0 results (RTX 4050 Laptop, 60 W cap, on AC power)**

| Workload | p50 | p99 | Headline |
|----------|-----|-----|----------|
| CUDA SAXPY, 2²⁵ floats, CUDA events | 2.34 ms | 2.71 ms | 172 GB/s, 90% of the theoretical 192 GB/s; zero error |
| torch GEMM 4096³ FP32 | 25.1 ms | 25.5 ms | 5.5 TFLOPS |
| torch GEMM 4096³ TF32 | 12.9 ms | 13.3 ms | 10.7 TFLOPS |
| torch GEMM 4096³ FP16 | 6.27 ms | 6.28 ms | 21.9 TFLOPS |
| torch GEMM 4096³ BF16 | 6.15 ms | 6.20 ms | 22.4 TFLOPS |
| TensorRT FP16 MLP, 4×1024, batch 64 | 32.2 µs | 33.5 µs | 16.7 TFLOPS; build 1.3 s; max error 0.0068 vs PyTorch |
| MuJoCo 7-DoF arm, 10k steps, CPU | 9.4 µs/step | 10.7 µs/step | 106k steps/s, 212× real time |

**Found**

- **Power-limited:** every heavy GPU run hit the 60 W board cap (`sw_power_cap`). FP32 and TF32 GEMMs also showed `sw_thermal`, with SM clocks dropping to about 1700 MHz. Peak temperature was about 61 °C. GEMM throughput on this laptop is set by power, not by compute units, so later phases should report results as power-limited where they are.
- **Power glitch filter works:** an earlier full run rejected 6 readings of 590 W during SAXPY. The final run had none.
- **Dirty flag bug, fixed:** benchmark output under `results/` made the tree look dirty. The check now ignores `results/`. The first set of records was moved to the gitignored `results/tmp/superseded-dirty-flag/` and the suite was re-run.
- **No `trtexec`:** the `tensorrt-cu12` wheel does not include it (D-009).
- **No platform profile:** this laptop exposes no ACPI platform profile, so `platform_profile` is recorded as null. The CPU governor is `powersave` with energy-performance preference `performance`.

**Next**

- Phase 1: install LIBERO and baseline a small VLA (SmolVLA-class) in FP32 and FP16.
- Phase 2: start the CUDA MPPI library. ROS 2 is needed only for the node.
- Mac: set up the environment there.

### 2026-11-18: GPU driver working after a display freeze

**Done**

- The user got the NVIDIA driver loading. `nvidia-smi` shows the RTX 4050 Laptop GPU with 6141 MiB, driver 570.124.04 and CUDA 12.8. The display server uses about 4 MiB of it.
- Verified the machine state:
  - The signing key is enrolled, and Secure Boot is disabled (D-014).
  - Kernel parameters `i915.force_probe=46a3 modprobe.blacklist=xe` are set permanently in GRUB (D-015).
  - `i915` drives the Intel iGPU (`card1`) and `nvidia` drives the RTX 4050 (`card2`). PRIME mode is on-demand.
- Recorded D-014 and D-015, marked D-005 as partly superseded, and added glossary entries for `i915`/`xe`, kernel parameters and PRIME on-demand.

**Found**

- **Cause of the freeze:** boot logs from 2026-11-17 to 18 show `xe` trying to claim the Alder Lake-P iGPU (46a3), which it does not officially support on kernel 6.8, followed by hung tasks and a boot that stopped logging after about 14 seconds. Blacklisting `xe` fixed it.
- `xe.blacklist=1`, tried in one boot, is not a valid kernel parameter and was ignored. `modprobe.blacklist=xe` is the correct form.
- **Power readings spike:** `nvidia-smi` sometimes reports 590 W against a 60 W cap. Of three samples one second apart, the first read 590.01 W and the next two read about 12.6 W. So the harness (D-012) must reject impossible power samples instead of averaging them. Compute capability is confirmed as 8.9 (sm_89).

**Next**

- Create the `sixgig` conda environment and build the benchmark harness.

### 2026-11-17: repository scaffold

**Done**

- Created the git repo at `/home/ats/workspace/SixGig` with the planned layout (`docs/`, `env/`, `bench/`, `vla/`, `mppi/`, `perception/`, `system/`, `results/`, `scripts/`).
- Added `README.md` and a `.gitignore` that keeps model weights, TensorRT engines, ONNX files, build outputs and profiler captures out of git.
- Added the four project documents to `docs/` (D-013).

**Next**

- User: enroll the Secure Boot key (D-005). All GPU work in Phase 0 waits on this.
- After the driver loads: create the `sixgig` conda environment and build the benchmark harness.

### 2026-11-17: planning and environment audit

**Done**

- Shortlisted six projects. Chose the flagship (P5 built from P1 and P2) with P4 as the stretch goal (D-002).
- Audited the RTX laptop:
  - Ubuntu 22.04.5, kernel 6.8.0-57, i7-12650H, 23 GB RAM.
  - 21 GB free on the root disk (82% used).
  - CUDA toolkit 12.1 at `/usr/local/cuda`; cuDNN 9.8 present.
  - No ROS 2. No TensorRT command-line tool. Only the `base` conda environment exists.
- Surveyed PyPI versions as of today:

  | Package | Version |
  |---------|---------|
  | torch | 2.15.0 (CUDA 13 builds only); newest CUDA 12 build is 2.14.1+cu126 |
  | lerobot | 0.7.0 (Python 3.12+, torch below 2.16) |
  | mujoco, mujoco-mjx, mujoco-warp | 4.0.1 |
  | tensorrt-cu12, tensorrt-cu13 | 11.4.0.106 |
  | transformers | 5.23.0 |
  | onnxruntime-gpu | 1.32.0 |
  | mlx | 0.32.4 |
  | mlx-vlm | 0.7.12 |
  | warp-lang | 1.19.0 |
  | eclipse-zenoh | 1.10.2 |

- Recorded decisions D-001 to D-013.

**Found**

- **Blocker:** the NVIDIA driver (570.124.04) does not load. Secure Boot is on, and the DKMS-built module is signed with a key that is not enrolled ("Key was rejected by service"). The fix is in D-005 and needs sudo plus a reboot.
- System Python is 3.10, below what lerobot, torch 2.15 and MuJoCo 4 need. A conda environment is required (D-007).

**Next**

- User: enroll the Secure Boot key and confirm that `nvidia-smi` works.
- Scaffold the repository with these documents (done in the entry above).
