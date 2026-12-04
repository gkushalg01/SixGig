# Commands

Commands used regularly in this project, with what each one does. Run them from the repository root with the `sixgig` environment active unless a section says otherwise. Add new commands here when a phase introduces them (D-013).

Related documents: [plan.md](./plan.md) · [progress.md](./progress.md) · [decisions.md](./decisions.md)

## Every session (RTX laptop)

| Command | What it does |
|---------|--------------|
| `conda activate sixgig` | Activates the project environment (Python 3.12, torch 2.14.1+cu126, CUDA 12.6 toolkit, lerobot). |
| `cd ~/workspace/SixGig` | Goes to the repository root. Every command below assumes it. |
| `conda run --no-capture-output -n sixgig <cmd>` | Runs one command in the environment without activating it. `--no-capture-output` streams output live. |
| `git status --short` | Shows uncommitted changes. Commit before long runs so records are not marked dirty (D-016). |
| `nvidia-smi` | Shows GPU memory, temperature, power and running processes. Check the GPU is idle before benchmarking. |
| `cat /sys/class/power_supply/A*/online` | Prints `1` on AC power. Benchmarks for the record must run plugged in (D-012). |

## One-time setup and environment maintenance

| Command | What it does |
|---------|--------------|
| `conda env create -f env/linux-64.yml` | Creates the `sixgig` environment on the RTX laptop (about 15 GB). |
| `conda env update -f env/linux-64.yml --prune` | Brings an existing environment in line with the file after it changes. |
| `python scripts/setup_libero.py` | Writes `~/.libero/config.yaml` without LIBERO's stdin prompt. Once per machine (D-024). `--force` overwrites it. |
| `pip check` | Reports broken or conflicting package requirements. Run after any install. |
| `pip list \| grep -iE "torch\|lerobot\|mujoco\|transformers\|tensorrt"` | Shows the versions of the key packages. |

## Health checks

| Command | What it does |
|---------|--------------|
| `python -m pytest bench/tests -q` | Runs the benchmark harness unit tests. |
| `python -m bench.smoke --quick --suite tmp/smoke` | Short runs of the four Phase 0 workloads (CUDA kernel, torch GEMM, TensorRT, MuJoCo) into a scratch suite. Use after driver, kernel or environment changes. |
| `python -m bench.smoke` | Full Phase 0 smoke suite into `results/phase0/`. `--only cuda,trt` runs a subset. |
| `nvidia-smi --query-gpu=name,memory.used,temperature.gpu,power.draw,clocks.sm --format=csv -l 1` | Prints GPU state every second. Useful in a second terminal during long runs. A 590 W power reading is a known glitch (D-016). |
| `lsmod \| grep -E "nvidia\|i915\|xe"` | Shows which graphics drivers loaded. `i915` and `nvidia` should be present; `xe` may load but binds no device (D-034). |
| `for c in /sys/class/drm/card?; do echo $c $(basename $(readlink $c/device/driver)); done` | Shows which driver owns each card: `i915` for the iGPU (`card1`) and `nvidia` for the RTX 4050 (`card2`). |
| `cat /proc/cmdline` | The kernel command line. Should contain `nvidia-drm.modeset=0` (D-034). |
| `journalctl -b -k \| grep -E "Initialized nvidia-drm\|blocked for more"` | After a reboot: `Initialized nvidia-drm` should appear and no "blocked for more than" lines (the 570 boot deadlock, D-034). |

## Phase 1: VLA evaluation (`vla/libero_eval.py`)

Every run writes two records: `smolvla_libero_eval_<variant>` (task success and in-loop chunk latency) and `smolvla_chunk_latency_<variant>` (microbenchmark). lerobot's own output goes to the gitignored `results/tmp/lerobot-eval/`.

| Command | What it does |
|---------|--------------|
| `python -m vla.libero_eval --precision native --latency-only --results-suite tmp/dev` | Quick check (about 1 minute): 3 short episodes on one task, then the microbenchmark. Shows the setup works and gives a rough latency. Success rate is not meaningful. |
| `python -m vla.libero_eval --precision native` | Full baseline-protocol run: 4 suites × 10 tasks × 10 episodes = 400 episodes, seed 1000, into `results/phase1/`. Takes 35 to 40 minutes. |
| `python -m vla.libero_eval --precision fp32` | Same, in another precision mode. Modes: `native`, `fp32`, `tf32`, `fp16` (D-022). |
| `python -m vla.libero_eval --precision native --policy-override num_steps=5` | Overrides a policy config field for the run. Here: 5 flow-matching (denoising) steps instead of 10. The record name gets the suffix `_num_steps5`. |
| `python -m vla.libero_eval --precision native --policy-override num_steps=3 --policy-override n_action_steps=25` | 3 denoising steps, 25 of the 50 actions executed per chunk (D-025, D-028), eager. |
| `python -m vla.libero_eval --precision native --policy-override num_steps=3 --policy-override n_action_steps=25 --compile reduce-overhead` | The working configuration from 2026-11-30: the same, with `torch.compile` and CUDA graphs (D-029). Later optimizations build on it. The first chunk compiles for about 45 s with a cold cache. |
| `... --compile default` | Other compile modes: `default`, `reduce-overhead`, `max-autotune-no-cudagraphs`, `max-autotune`. The record name gets `_compile_<mode>`, and `metrics.compile` holds the graph-break count, which should be 0. |
| `python -m vla.libero_eval --precision native --policy-override num_steps=3 --policy-override n_action_steps=25 --quantize w8a8 --compile reduce-overhead` | The working configuration with INT8 weights and activations in the vision tower, connector and VLM linears (D-032), applied before compiling. CUDA only. The record name gets `_w8a8`, and `metrics.quantize` counts the replaced linears. Measured point, not the working configuration. |
| `python -m vla.libero_eval --precision native --policy-override num_steps=3 --policy-override n_action_steps=25 --trt-vision int8 --compile reduce-overhead` | The working configuration with the vision tower and connector as a TensorRT INT8 engine (SmoothQuant, static scales; D-035). Modes: `bf16`, `int8`, `int8-fc2-bf16`. The first run builds the engine (about 20 s) into the gitignored `build/trt/`. The record name gets `_trt_vision_<mode>`, and `metrics.trt_vision` holds the engine size and the number of INT8 linears. Measured points: `int8` 27.8 ms at 77.5%, `int8-fc2-bf16` 32.0 ms at 75.75%, `bf16` 39.6 ms at 74.75%; none is the working configuration. |
| `TORCH_LOGS=recompiles,graph_breaks python -m vla.libero_eval ... --compile default` | Prints every dynamo graph break and recompile, with its reason and source line. |
| `python -m vla.libero_eval --precision native --policy-override n_action_steps=10` | Executes 10 of the 50 actions in each chunk before predicting the next one (D-021). |
| `... --policy-override num_steps=5 --policy-override n_action_steps=25 --tag fast` | Combines overrides; `--tag` replaces the automatic record-name suffix. |
| `python -m vla.libero_eval --precision native --suites libero_spatial --task-ids 0 --episodes 2 --results-suite tmp/dev` | A small custom run: one suite, one task, two episodes. |
| `... --videos 4` | Saves the first 4 episodes as videos under `results/tmp/lerobot-eval/<variant>-<time>/videos/`. |
| `python -m vla.libero_eval --help` | Lists every option. |

## Phase 1: TensorRT vision tower (`vla/trt_vision.py`)

| Command | What it does |
|---------|--------------|
| `python -m vla.trt_vision capture --seed 0 --out build/trt/images_seed0.pt` | Runs 1 LIBERO episode per task (40 episodes, about 5 minutes) with the working configuration and saves every image that reaches the vision tower (638 for seed 0, about 1 GB). Seed 0 is for calibration; the evaluation uses 1000 to 1009 (D-035). |
| `python -m vla.trt_vision calibrate --images build/trt/images_seed0.pt` | Writes the per-channel activation maxima the INT8 engine is built from to `results/phase1/calibration/smolvla_vision_act_amax_seed0.json`. Regenerates the committed file bit-identically. |
| `python -m vla.trt_vision check --mode int8 --images build/trt/images_seed2000.pt` | Builds or loads the engine and writes `smolvla_vision_trt_<mode>` to `results/phase1/`: per-image latency against compiled PyTorch, and image-feature error against FP32 on 64 held-out images. Capture the held-out images first with `capture --seed 2000`. Use `--results-suite tmp/dev` for scratch runs. |
| `rm -rf build/trt/*.engine` | Deletes the cached engines. They rebuild on the next run, for example after a TensorRT or driver change. |

## Phase 1: action drift (`vla/action_drift.py`)

| Command | What it does |
|---------|--------------|
| `python -m vla.action_drift capture --seed 2000 --out build/drift/obs_seed2000.pt` | Runs 1 LIBERO episode per task (40 episodes, about 5 minutes) in the working configuration, eager, and saves every preprocessed observation that reaches the policy (323 for seed 2000, about 250 MB, camera frames stored losslessly as uint8). Seed 2000 is held out from calibration (0) and evaluation (1000 to 1009) (D-038). |
| `python -m vla.action_drift measure --obs build/drift/obs_seed2000.pt` | Replays the observations through FP32 eager (the reference) and every deployed variant (BF16 eager and compiled, W8A8, TensorRT `bf16` / `int8` / `int8-fc2-bf16`) with the same flow-matching noise, and writes `smolvla_action_drift` to `results/phase1/`: chunk error, commanded end-effector drift per chunk in mm and degrees (OSC_POSE scaling), per-step error and gripper flips. About 3.5 minutes. `--limit 4 --results-suite tmp/dev` is a quick check. |

## Phase 1: prefix-caching ablation (`vla/prefix_cache.py`)

| Command | What it does |
|---------|--------------|
| `for v in cache nocache hoist; do python -m vla.prefix_cache --variant $v --compile reduce-overhead; done` | Times `sample_actions` at 3 denoising steps on real-shaped inputs, one process per variant: lerobot's in-chunk prefix cache, the prefix recomputed every step, and the expert's cross-attention K/V projections hoisted out of the loop (D-036). Writes `smolvla_prefix_cache_<variant>_num_steps3_compile_reduce_overhead` to `results/phase1/`, each with its output error against `cache`. About 1 minute per variant. Drop `--compile` for eager; use `--results-suite tmp/dev` for scratch runs. |

## Results

| Command | What it does |
|---------|--------------|
| `python scripts/summarize_results.py` | One line per record in `results/phase1/`: success, p50/p99 latency, peak memory, denoising steps, `n_action_steps`, commit. A `*` after the commit means the tree was dirty. |
| `python scripts/summarize_results.py results/tmp/dev --name num_steps` | Same, for any suite directory, filtered by record name. |
| `python scripts/compare_paired.py BASE.json VARIANT.json [...]` | Paired comparison of success, episode by episode, with the exact McNemar p-value (D-026). Takes harness records (from 2026-11-27 on) or lerobot `eval_info.json` files; those of the earlier runs are in `results/phase1/lerobot_eval_info/`. |
| `rm -rf results/tmp/*` | Deletes scratch records and lerobot output. Everything under `results/tmp/` is gitignored. |
| `du -sh ~/.cache/huggingface ~/.cache/libero results/tmp` | Disk used by model downloads, LIBERO assets and scratch output. |
| `df -h /` | Free disk space (about 49 GB on 2026-11-18). |

## Report, charts and slides (`report/`)

These run from any Python 3.10+ with [`report/requirements.txt`](../report/requirements.txt) installed, outside the `sixgig` environment (D-037). On the RTX laptop a venv exists at `~/.venvs/sixgig-report`.

| Command | What it does |
|---------|--------------|
| `python3 -m venv ~/.venvs/sixgig-report && ~/.venvs/sixgig-report/bin/pip install -r report/requirements.txt` | Creates the report environment (once per machine). |
| `python report/build_figures.py` | Builds every data chart from `results/` into `report/figures/` (SVG and PNG), plus `sources.json` (the records behind each chart), `data.json` and `paired.json` (every paired test). |
| `python report/build_diagrams.py` | Builds the explanatory diagrams (`report/figures/diag_*`). |
| `python report/build_report.py` | Writes the two self-contained HTML reports: `report/SixGig_Phase1_Report.html` (technical) and `report/SixGig_Phase1_Report_Explained.html` (newcomer edition). The text is in `report/src/report.html`. |
| `python report/build_slides.py` | Writes the presentation, `report/SixGig_Phase1_presentation.pptx`, with speaker notes. |

## Git

| Command | What it does |
|---------|--------------|
| `git --no-pager log --oneline -10` | Recent commits. Records store the commit they ran from. |
| `git add -A && git commit -m "..."` | Commits code, docs and curated results together (D-013). No co-author trailer (D-018). |
| `git fetch && git switch rtx && git merge origin/main` | RTX laptop work goes on the `rtx` branch, Mac work on `mlx` (D-031). Merge `origin/main` into your branch before editing shared docs. |
| `git switch main && git merge --no-ff rtx && git push origin main rtx` | Brings a finished result from a machine branch into the common `main` (use `mlx` on the Mac). Never rebase or force-push `main`. |
| `git --no-pager diff --stat` | Summary of uncommitted changes. |

## Mac (MacBook M4 Pro)

The `sixgig` environment has been created and verified on Apple silicon. See [progress.md](./progress.md), "Mac plan".

| Command | What it does |
|---------|--------------|
| `xcode-select --install` | Installs Apple's command-line build tools (compilers, git). Once per Mac. |
| `curl -LO https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-arm64.sh && bash Miniforge3-MacOSX-arm64.sh` | Installs Miniforge, a conda distribution that defaults to conda-forge. |
| `git clone ats@<laptop-ip>:workspace/SixGig ~/workspace/SixGig` | Clones the repository from the RTX laptop over SSH (the laptop runs an SSH server; its LAN address was 192.168.0.103 on 2026-11-18, check with `hostname -I`). There is no GitHub remote yet. Later updates: `git pull`. |
| `conda env create -f env/osx-arm64.yml` | Creates the Mac `sixgig` environment: torch (MPS backend), MuJoCo 3.8.1, lerobot 0.7.0, MLX, mlx-vlm and ROS 2 Jazzy `ros-base` from RoboStack (D-010). |
| `conda install -n sixgig -c conda-forge -c robostack-jazzy ros-jazzy-ros-base "numpy=2.2.6" "libblas=*=*accelerate"` | Adds ROS 2 to an existing Mac environment created before 2026-11-30. The numpy and BLAS pins keep lerobot's numpy and avoid a second `libomp` next to torch's (D-033). |
| `ros2 topic list` | Checks the ROS 2 install. Should list `/parameter_events` and `/rosout`. |
| `ros2 topic echo --once /sixgig_check std_msgs/msg/String` and, in a second shell, `ros2 topic pub --times 5 /sixgig_check std_msgs/msg/String "{data: hello}"` | Checks that a message crosses between two processes. The echo prints `data: hello` and exits. Stop the background daemon afterwards with `ros2 daemon stop`. |
| `conda env update -f env/osx-arm64.yml --prune` | Updates the existing Mac environment from the checked-in spec, including the explicit `hf-libero` dependency. |
| `python scripts/setup_libero.py` | LIBERO config, same as on Linux. |
| `python -m vla.libero_eval --device mps --precision native` | Runs the full Mac baseline (400 episodes). This is a long run; commit source changes first so benchmark records are clean. |
| `python -m vla.libero_eval --backend mlx --precision native --latency-only --results-suite tmp/mac-dev` | Short LIBERO check with the network in MLX (D-030). lerobot's processing runs on the CPU; records are named `*_mlx_<precision>` and report MLX peak memory. |
| `python -m vla.libero_eval --backend mlx --precision native` | Full 400-episode run with the MLX backend (about 35 minutes). `--policy-override` works as with PyTorch. |
| `python -m vla.libero_eval --backend mlx --precision native --policy-override num_steps=3 --policy-override n_action_steps=10` | Reproduces the 3-step, 10-action MLX evaluation (81.25%, 113.1 ms in-loop p50 on 2026-11-30). With `n_action_steps=25` it reproduces the 3-step, 25-action run (74.25%, 113.5 ms), the RTX working configuration before `torch.compile`. |
| `python scripts/compare_paired.py results/phase1/smolvla_libero_eval_native_num_steps3_n_action_steps10-20261127T025658.json results/phase1/smolvla_libero_eval_mlx_native_num_steps3_n_action_steps10-20261130T125736.json` | Compares the matching RTX and MLX 3-step, 10-action runs episode by episode (D-026). |
| `python scripts/compare_paired.py results/phase1/smolvla_libero_eval_native_num_steps3_n_action_steps25-20261127T022240.json results/phase1/smolvla_libero_eval_mlx_native_num_steps3_n_action_steps25-20261130T161023.json` | The same comparison for the 3-step, 25-action runs (p = 0.22). |
| `python -m vla.mlx_parity --seed 0` | Compares the MLX port with lerobot's PyTorch model stage by stage against an FP32 reference (D-030). Prints `PASS` when MLX's error stays within 1.5x of PyTorch-native's. Takes about a minute. |
| `python -c "import torch; print(torch.backends.mps.is_available())"` | Checks that PyTorch can use the Apple GPU. Should print `True`. |
| `python -c "import mlx.core as mx; print(mx.default_device(), mx.ones(3) * 2)"` | Checks that MLX runs on the GPU. Should print `Device(gpu, 0)`. |
| `MUJOCO_GL=cgl python -c "import mujoco; m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body><geom size=\".1\"/></body></worldbody></mujoco>'); r = mujoco.Renderer(m); r.update_scene(mujoco.MjData(m)); print(r.render().shape)"` | Checks that MuJoCo renders offscreen on macOS (`cgl` replaces Linux's `egl`). Should print `(240, 320, 3)`. |
| `python -m pytest bench/tests -q` | Harness, evaluator and MLX-port unit tests. They do not need the GPU; the MLX tests are skipped where MLX is not installed (Linux). |
| `python -m vla.libero_eval --device mps --precision native --latency-only --results-suite tmp/mac-dev` | Short SmolVLA/MPS smoke test; macOS defaults to MuJoCo `cgl`. MPS reports current allocated memory, not a peak. |
| `sudo powermetrics --samplers gpu_power -i 1000` | Apple GPU power and frequency every second, the Mac's counterpart to `nvidia-smi`. |
