# Decisions

Each decision gets a numbered entry, and entries are never deleted. When a decision changes, add a new entry and mark the old one `Superseded by D-NNN`.

Status values:

- **Accepted:** decided and in effect.
- **Proposed:** the intended choice, still to be confirmed by a check in the named phase.
- **Superseded:** replaced by a later entry.

| ID | Decision | Status |
|----|----------|--------|
| [D-001](#d-001-simulation-only) | Simulation only | Accepted |
| [D-002](#d-002-flagship-scope) | Flagship scope: dual-machine stack from P1 and P2, P4 as stretch | Accepted |
| [D-003](#d-003-mujoco-based-simulation-not-isaac) | MuJoCo-based simulation, not Isaac Sim or Isaac Lab | Accepted |
| [D-004](#d-004-small-vla-models) | Small VLA models (about 0.5B to 3B parameters) | Accepted |
| [D-005](#d-005-keep-nvidia-driver-570-and-enroll-the-secure-boot-key) | Keep NVIDIA driver 570 and enroll the Secure Boot key | Superseded by D-014 and D-034 |
| [D-006](#d-006-pytorch-2141-with-cuda-126) | PyTorch 2.14.1 with CUDA 12.6 | Accepted |
| [D-007](#d-007-python-312-in-a-conda-environment) | Python 3.12 in a conda environment | Accepted |
| [D-008](#d-008-cuda-126-toolkit-inside-the-conda-environment) | CUDA 12.6 toolkit inside the conda environment | Accepted |
| [D-009](#d-009-tensorrt-from-the-cuda-12-wheel) | TensorRT from the CUDA 12 wheel | Accepted |
| [D-010](#d-010-ros-2-jazzy-through-robostack-on-both-machines) | ROS 2 Jazzy through RoboStack on both machines | Proposed; holds on macOS |
| [D-011](#d-011-split-work-across-the-two-machines-by-strength) | Split work across the two machines by strength | Accepted |
| [D-012](#d-012-benchmark-discipline) | Benchmark discipline | Accepted |
| [D-013](#d-013-living-project-documents) | Living project documents in `docs/` | Accepted |
| [D-014](#d-014-run-with-secure-boot-disabled) | Run with Secure Boot disabled | Accepted |
| [D-015](#d-015-force-i915-for-the-intel-igpu-and-blacklist-xe) | Force `i915` for the Intel iGPU and blacklist `xe` | Superseded by D-034 |
| [D-016](#d-016-benchmark-harness-design) | Benchmark harness design | Accepted |
| [D-017](#d-017-strongly-typed-tensorrt-networks) | Strongly typed TensorRT networks | Accepted |
| [D-018](#d-018-no-copilot-co-author-trailer-in-commits) | No Copilot co-author trailer in commits | Accepted |
| [D-019](#d-019-mujoco-381-for-libero-compatibility) | MuJoCo 3.8.1 for LIBERO compatibility | Accepted |
| [D-020](#d-020-cmake-from-pip-not-conda) | CMake from pip, not conda | Accepted |
| [D-021](#d-021-smolvla-libero-checkpoint-and-lerobot-070) | SmolVLA LIBERO checkpoint through lerobot 0.7.0 | Accepted |
| [D-022](#d-022-precision-modes-convert-by-stored-dtype) | Precision modes convert by stored dtype | Accepted |
| [D-023](#d-023-wrap-lerobot-eval-instead-of-reimplementing-it) | Wrap `lerobot-eval` instead of reimplementing it | Accepted |
| [D-024](#d-024-non-interactive-libero-setup) | Non-interactive LIBERO setup | Accepted |
| [D-025](#d-025-three-denoising-steps-as-the-phase-1-working-default) | Three denoising steps as the Phase 1 working default | Accepted |
| [D-026](#d-026-paired-mcnemar-test-for-success-comparisons) | Paired McNemar test for success comparisons | Accepted |
| [D-027](#d-027-rtx-work-on-a-local-rtx-branch-while-the-mac-benchmarks) | RTX work on a local `rtx` branch while the Mac benchmarks | Superseded by D-031 |
| [D-028](#d-028-execute-25-actions-per-chunk-in-the-working-configuration) | Execute 25 actions per chunk in the working configuration | Accepted |
| [D-029](#d-029-torchcompile-through-a-wrapper-hook-in-reduce-overhead-mode) | `torch.compile` through a wrapper hook, in `reduce-overhead` mode | Accepted |
| [D-030](#d-030-mlx-port-of-the-smolvla-network-only) | MLX port of the SmolVLA network only | Accepted |
| [D-031](#d-031-main-as-the-common-branch-rtx-and-mlx-as-machine-branches) | `main` as the common branch, `rtx` and `mlx` as machine branches | Accepted |
| [D-032](#d-032-w8a8-int8-quantization-as-a-measured-point-not-the-working-configuration) | W8A8 INT8 quantization as a measured point, not the working configuration | Accepted |
| [D-033](#d-033-conda-numpy-226-with-accelerate-blas-in-the-mac-environment) | Conda numpy 2.2.6 with Accelerate BLAS in the Mac environment | Accepted |
| [D-034](#d-034-nvidia-driver-580-from-ubuntus-repository-with-nvidia-drmmodeset0) | NVIDIA driver 580 from Ubuntu's repository, with `nvidia-drm.modeset=0` | Accepted |
| [D-035](#d-035-tensorrt-int8-vision-tower-with-smoothquant-as-measured-points-not-the-working-configuration) | TensorRT INT8 vision tower with SmoothQuant, as measured points, not the working configuration | Accepted |
| [D-036](#d-036-prefix-caching-is-lerobots-in-chunk-kv-cache-nothing-further-is-cached) | Prefix caching is lerobot's in-chunk KV cache; nothing further is cached | Accepted |
| [D-037](#d-037-submit-phase-1-as-the-complete-capstone-project) | Submit Phase 1 as the complete capstone project; Phases 2 and 3 become future work | Accepted |
| [D-038](#d-038-action-drift-open-loop-motor-command-error-against-fp32-in-controller-units) | Action drift: open-loop motor-command error against FP32, in controller units | Accepted |

---

## D-001: Simulation only

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:** No physical robot is available.
- **Decision:** Everything runs in simulation. Results are reported as simulated task success and measured compute performance.
- **Alternatives considered:** Buying a low-cost arm (SO-101 class). Rejected for now to keep the focus on compute.
- **Consequences:** No sim-to-real claims. Hardware-specific ROS 2 drivers are out of scope.

## D-002: Flagship scope

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:** The goals are a portfolio piece that shows HPC and GPU skill, and deeper knowledge of the stack. Six candidate projects were shortlisted (P1 to P6).
- **Decision:** Build P5, a dual-machine stack, from two components that also stand alone: P1 (VLA inference optimization) and P2 (a custom CUDA MPPI controller). P4 (GPU perception pipeline) is the only stretch goal.
- **Alternatives considered:**
  - A single project in more depth. Rejected because the flagship covers more of the stated interests while P1 and P2 still provide depth.
  - P3 (GPU-parallel RL). Dropped: many similar public repos exist.
  - P6 (Gaussian splatting SLAM). Dropped: memory-hungry on 6 GB and the least related to inference.
- **Consequences:** P1 and P2 each produce publishable results, so the project remains presentable if the integration phase slips.

## D-003: MuJoCo-based simulation, not Isaac

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:** The RTX 4050 has 6 GB of VRAM, which is below the documented minimum for Isaac Sim and Isaac Lab. The Mac has no CUDA at all.
- **Decision:** Use MuJoCo (4.0.1 on PyPI as of 2026-11-17; pinned to 3.8.1 by D-019), plus a MuJoCo-based manipulation benchmark (LIBERO or equivalent).
- **Alternatives considered:**
  - Isaac Sim or Isaac Lab. Rejected on VRAM.
  - Genesis or ManiSkill. Kept as fallbacks if LIBERO integration fails.
- **Consequences:** The simulator runs on the CPU and can be hosted on the Mac, which leaves the full 6 GB of VRAM for inference.

## D-004: Small VLA models

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:** A 7B-class VLA fits in 6 GB only with 4-bit quantization and runs too slowly for closed-loop control.
- **Decision:** Target small VLAs (SmolVLA-class, about 0.5B parameters) and quantized models of about 3B. Phase 0 picks the exact model from what lerobot 0.7.0 supports.
- **Alternatives considered:** A 4-bit 7B VLA. Rejected for latency, but kept as one data point on the Pareto chart if it fits.
- **Consequences:** The project's angle is "real-time on 6 GB", not "biggest model".

## D-005: Keep NVIDIA driver 570 and enroll the Secure Boot key

- **Date:** 2026-11-17
- **Status:** Superseded. The Secure Boot part by D-014: the key was enrolled, but the machine runs with Secure Boot disabled. The driver part by D-034: driver 570 was replaced with 580 on 2026-11-27.
- **Context:** Driver 570.124.04 is installed and was built by DKMS for kernel 6.8.0-57. Secure Boot is enabled. The module is signed with a local key (`/var/lib/shim-signed/mok/MOK.der`) that is not enrolled, so the kernel rejects it ("Key was rejected by service") and `nvidia-smi` fails.
- **Decision:** Keep driver 570 and enroll the existing key. The user does this because it needs sudo and a reboot:
  1. Run `sudo mokutil --import /var/lib/shim-signed/mok/MOK.der` and set a one-time password.
  2. Reboot, then in the blue MOK Manager screen choose Enroll MOK, then Continue, then Yes, and enter the password.
  3. After the reboot, check with `mokutil --test-key /var/lib/shim-signed/mok/MOK.der` and `nvidia-smi`.
- **Alternatives considered:**
  - Upgrade the driver to 580 or newer for CUDA 13. This still needs the key enrolled, and adds risk.
  - Disable Secure Boot in the BIOS. This weakens the security of the machine.
- **Consequences:** CUDA support tops out at 12.8, which constrains D-006, D-008 and D-009. Future kernel updates are re-signed with the same key automatically.

## D-006: PyTorch 2.14.1 with CUDA 12.6

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:**
  - PyTorch 2.15.0 ships only CUDA 13.2 and 13.4 builds, which need a newer driver than 570.
  - Driver 570 supports CUDA up to 12.8.
  - The newest build at or below 12.8 is torch 2.14.1+cu126; cu129 builds need driver 575 or newer.
  - lerobot 0.7.0 requires torch between 2.7 and 2.16.
- **Decision:** Install torch 2.14.1+cu126 with the matching torchvision.
- **Alternatives considered:** torch 2.15 with CUDA 13. Requires a driver upgrade; rejected in D-005.
- **2026-11-30:** driver 580 (D-034) supports CUDA 13.0, so the driver no longer rules out CUDA 13 builds. torch 2.14.1+cu126 still runs on it and is kept until the user decides otherwise.
- **Consequences:** The stack is one minor version behind the newest PyTorch, which does not matter for this project.

## D-007: Python 3.12 in a conda environment

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:**
  - System Python is 3.10.12.
  - lerobot 0.7.0 requires Python 3.12 or newer.
  - torch 2.15, MuJoCo 4.0.1 and transformers 5.x require 3.11 or newer.
  - Miniconda is already installed.
- **Decision:** Create a conda environment named `sixgig` with Python 3.12 on the RTX laptop, and an equivalent one on the Mac.
- **Alternatives considered:**
  - uv virtual environments. Not installed, and conda also supplies the non-Python dependencies D-008 and D-010 need.
  - Docker. Adds friction for GPU profiling.
- **Consequences:** Nothing is installed into system Python, and no sudo is needed for packages.

## D-008: CUDA 12.6 toolkit inside the conda environment

- **Date:** 2026-11-17
- **Status:** Accepted. Confirmed 2026-11-18: conda-forge `cuda-nvcc` 12.6.85 with conda-forge GCC 13.4 builds and runs the sm_89 SAXPY smoke kernel with zero error.
- **Context:** The system toolkit at `/usr/local/cuda` is 12.1, while torch uses the CUDA 12.6 runtime. Custom kernels for P2 and P4 should be built with a matching `nvcc`, and Ada GPUs (sm_89) are supported from 12.1 onward.
- **Decision:** Install `cuda-nvcc` and the CUDA 12.6 libraries from conda-forge into the `sixgig` environment. Builds target `sm_89`.
- **Alternatives considered:**
  - Use the system 12.1 toolkit. Mismatched versions risk ABI problems when building torch extensions.
  - Install 12.6 system-wide. Needs sudo.
- **Consequences:**
  - CMake must find the environment's toolkit, not `/usr/local/cuda`.
  - Activating the environment sets `NVCC_PREPEND_FLAGS=-ccbin=<env>/x86_64-conda-linux-gnu-c++`, so nvcc always uses the conda GCC 13 rather than the system GCC 11.
  - Build commands must run inside the activated environment (or `conda run -n sixgig`).

## D-009: TensorRT from the CUDA 12 wheel

- **Date:** 2026-11-17
- **Status:** Accepted. Confirmed 2026-11-18: `tensorrt-cu12` 11.4.0.106 builds and runs an FP16 engine on driver 570 whose output matches PyTorch. The TensorRT 10.x fallback is not needed.
- **Context:** TensorRT 11.4.0.106 is published as both `tensorrt-cu12` and `tensorrt-cu13`. Driver 570 supports CUDA 12 only.
- **Decision:** Use `tensorrt-cu12` 11.4 from pip. Phase 0 checks that it runs on driver 570 and with the CUDA 12.6 runtime. If not, fall back to the newest TensorRT 10.x release built for CUDA 12.
- **Alternatives considered:** Installing TensorRT from the system tarball or apt. Needs sudo and is harder to reproduce.
- **Consequences:** The wheel does not include the `trtexec` command-line tool, so engines are built from Python or C++.
  - **2026-11-30:** `tensorrt-cu12` 11.4 still builds and runs on driver 580 (D-034); the quick smoke suite passes. The driver now also supports `tensorrt-cu13`. `torch-tensorrt` 2.14.0 would install `tensorrt_cu13` 11.1.0.106 next to the cu12 wheels, so it is not installed.

## D-010: ROS 2 Jazzy through RoboStack on both machines

- **Date:** 2026-11-17
- **Status:** Proposed. To be confirmed at the start of Phase 2, when the MPPI node first needs ROS 2. Holds on macOS (2026-11-30); Linux is still to be installed.
- **Context:**
  - ROS 2 is not installed.
  - Native ROS 2 Humble on Ubuntu 22.04 is tied to Python 3.10, which conflicts with D-007.
  - Native ROS 2 on macOS is impractical.
- **Decision:** Install ROS 2 Jazzy from RoboStack (conda-forge packages) into the conda environments on both the Linux and Mac machines.
- **Alternatives considered:**
  - Native Humble with a separate ML process bridged over Zenoh. Two Python worlds to maintain.
  - Docker with Ubuntu 24.04 and Jazzy. Awkward on the Mac.
- **Consequences:** One environment definition per machine. If RoboStack packages are missing, the fallback is a ROS-free transport (Zenoh) for P5, with ROS 2 used only on Linux.
  - **Mac result 2026-11-30:** `ros-jazzy-ros-base` 0.11.0 from the `robostack-jazzy` channel installs into the existing `sixgig` environment (Python 3.12, 221 MB). `ros2 topic list` works, and a `std_msgs/String` published by `ros2 topic pub` reaches `ros2 topic echo` in another process over the default `rmw_fastrtps_cpp`. Importing `rclpy` next to torch, MLX, MuJoCo and lerobot works, once numpy and BLAS are pinned as in D-033. `ros-jazzy-rmw-zenoh-cpp` 0.2.13 is published for both osx-arm64 and linux-64, so ROS 2 over Zenoh (Phase 3) has packages on both machines. It is not installed yet.

## D-011: Split work across the two machines by strength

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:**
  - The RTX 4050 has CUDA and TensorRT but only 6 GB of VRAM.
  - The M4 Pro has 24 GB of unified memory, MLX and strong CPU cores, but no CUDA.
- **Decision:**
  - The Mac runs the simulator, camera rendering, and the VLM planner (System 2) on MLX.
  - The RTX laptop runs only inference and control (System 1): the optimized VLA, CUDA MPPI and, as a stretch, perception.
  - The machines are linked over wired LAN.
- **Alternatives considered:** Everything on one machine. That would waste the Mac and push the planner into the 6 GB VRAM.
- **Consequences:** End-to-end latency includes the network, so it must be measured as a separate stage.

## D-012: Benchmark discipline

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:** Laptop GPUs throttle with temperature and power mode, so unmanaged runs give noisy numbers.
- **Decision:** Every benchmark run records:
  - the git commit and environment versions;
  - power mode, plugged-in state, GPU clocks, temperature and power draw;
  - warm-up iterations, which are excluded from results;
  - latency p50, p95 and p99, peak VRAM and, where relevant, task success over a fixed set of seeds.

  Results are written as JSON under `results/` and plotted from there.
- **Alternatives considered:** Ad-hoc timing. Not reproducible.
- **Consequences:** Every claim in the README links to a results file.

## D-013: Living project documents

- **Date:** 2026-11-17
- **Status:** Accepted
- **Context:** The user asked for a decision log, a glossary, a plan and a progress log.
- **Decision:** Keep four documents in `docs/`: `decisions.md` (numbered records with context, decision, alternatives and consequences), `glossary.md`, `plan.md` and `progress.md`.
  - Any new choice gets a decision entry.
  - Any new component or technique gets a glossary entry.
  - Any finished step or blocker updates `progress.md`.
  - Any scope change updates `plan.md`.
- **Alternatives considered:** Documents at the repo root, or a compact decision table only. The user chose `docs/` and the numbered format.
- **Consequences:** Documentation is updated in the same commit as the change it describes.

## D-014: Run with Secure Boot disabled

- **Date:** 2026-11-18
- **Status:** Accepted. Supersedes the Secure Boot part of D-005.
- **Context:**
  - D-005 planned to enroll the local signing key so the NVIDIA module would load with Secure Boot on.
  - The key is now enrolled: `mokutil --test-key` reports "already enrolled".
  - Secure Boot is disabled, according to `mokutil --sb-state` and every boot log from the evening of 2026-11-17 onwards.
  - With it disabled, the kernel loads the module without checking its signature. It logs "module verification failed ... tainting kernel", which is expected and harmless here.
  - The display freeze fixed by D-015 happened during the same work, so the machine was only just stable.
- **Decision:** Keep Secure Boot disabled for now. Driver 570.124.04 loads, and `nvidia-smi` reports the RTX 4050 with 6141 MiB and CUDA 12.8.
- **Alternatives considered:** Re-enable Secure Boot now that the key is enrolled. This should work, because DKMS signs the module with that key. It is postponed because it means another firmware change and reboot on a machine that has only just stopped freezing.
- **Consequences:**
  - No effect on the project's software stack; D-006 to D-009 are unchanged.
  - Re-enabling Secure Boot later is an optional hardening step. If it is done, `nvidia-smi` must be re-checked afterwards.
  - **2026-11-30:** since D-034 the NVIDIA modules are prebuilt and signed by Canonical, so re-enabling Secure Boot no longer depends on the local key. D-034 also found that the boot freezes began when this change let the NVIDIA module load at boot for the first time.

## D-015: Force `i915` for the Intel iGPU and blacklist `xe`

- **Date:** 2026-11-18
- **Status:** Superseded by D-034. The diagnosis was wrong: `i915` and `xe` were victims of an NVIDIA driver deadlock, not its cause, and the boots that succeeded with these parameters were luck. The parameters were removed on 2026-11-27.
- **Context:**
  - The laptop is a hybrid system: an Intel Alder Lake-P UHD iGPU (PCI ID `8086:46a3`) drives the internal panel, and the RTX 4050 runs in PRIME on-demand mode.
  - Kernel 6.8.0-57 includes two Intel graphics drivers: `i915` and the newer `xe`.
  - In boots that also had `nomodeset`, `xe` tried to claim the iGPU and logged that 46a3 "is not officially supported by xe driver in this kernel version".
  - The desktop then froze: one boot logged hung tasks, and a normal boot stopped logging after about 14 seconds.
  - `xe.blacklist=1`, tried in one boot, is not a valid parameter; the kernel logged "unknown parameter 'blacklist' ignored".
- **Decision:** Set `GRUB_CMDLINE_LINUX_DEFAULT="quiet splash i915.force_probe=46a3 modprobe.blacklist=xe"` in `/etc/default/grub`.
  - `modprobe.blacklist=xe` stops `xe` from loading.
  - `i915.force_probe=46a3` makes `i915` claim the iGPU.

  Since this change, `i915` drives the iGPU (`card1`), `nvidia` drives the dGPU (`card2`), and the system boots and stays up.
- **Alternatives considered:**
  - `nomodeset`. This disables kernel modesetting for every GPU, which leaves the panel without acceleration. It is only for recovery.
  - `xe.force_probe=46a3` with `i915.force_probe=!46a3`, as the kernel message suggests. This would use a driver that is experimental for this GPU on this kernel.
  - `modprobe.blacklist=xe` alone. One boot with only this option already had `i915` loaded, so `i915.force_probe=46a3` may be redundant on this kernel. It is kept because the combination is the one verified to be stable.
- **Consequences:**
  - The parameters are permanent through GRUB and apply to every kernel installed.
  - After a kernel upgrade, check that `i915` still drives the iGPU and that `nvidia-smi` works.
  - Drop the `xe` blacklist only if a future kernel officially supports 46a3 under `xe` and the switch is tested.
  - The NVIDIA compute stack is unaffected. The laptop panel stays on the Intel iGPU, so the display server holds only about 4 MiB of the 6 GB of VRAM.

## D-016: Benchmark harness design

- **Date:** 2026-11-18
- **Status:** Accepted
- **Context:** D-012 sets what every benchmark must record. Every phase needs the same harness, and some workloads time themselves on the GPU (CUDA events) instead of on the host.
- **Decision:** A small Python package, `bench/`, that every phase imports.
  - A `Benchmark` context manager writes one JSON record per run to `results/<suite>/<name>-<timestamp>.json`. It writes the record even when the run fails, with `status: "error"`.
  - Latency comes either from `measure()` (host clock, with an optional device synchronize after each call) or from `add_samples()` (times measured elsewhere, such as CUDA events). Each record says which, in `latency_source`.
  - All raw samples are stored alongside p50, p95 and p99, so the statistics can be recomputed.
  - A background thread samples NVML every 50 ms: power, temperature, clocks, utilization, memory, performance states and clock-limit reasons.
  - Power readings above 1.5 times the enforced limit are dropped and counted, because of this laptop's 590 W glitch.
  - The git dirty check ignores `results/`, so benchmark output does not mark the source tree dirty.
  - Suites may nest (for example `tmp/quick`). `results/tmp/` is gitignored for scratch runs. Only curated suites such as `results/phase0/` are committed.
  - The statistics use the standard library only, so the harness has no hard dependencies beyond `nvidia-ml-py`.
- **Alternatives considered:**
  - `pytest-benchmark`. It has no GPU telemetry, and its JSON layout does not match D-012.
  - Nsight Systems for every run. It is too heavy for routine runs and is kept for profiling in Phase 2.
- **Consequences:**
  - Every number in the README can be traced to a JSON file.
  - Records include the commit and dirty flag, so benchmarks for the record should run from a committed tree.

## D-017: Strongly typed TensorRT networks

- **Date:** 2026-11-18
- **Status:** Accepted
- **Context:** Recent TensorRT releases deprecate builder precision flags such as FP16 in favour of strongly typed networks. In those networks, precision follows the tensor types the model declares.
- **Decision:** Create TensorRT networks with `NetworkDefinitionCreationFlag.STRONGLY_TYPED` and set precision through tensor and weight types. The Phase 0 smoke test builds its network with the TensorRT network API. The ONNX export path is first exercised in Phase 1, on real models.
- **Alternatives considered:** Weakly typed networks with `BuilderFlag.FP16`. This uses the deprecated flags, and TensorRT is then free to choose layer precisions itself, which makes results harder to explain.
- **Consequences:** In Phase 1, models are cast or quantized to the target precision before export, so each engine's precision is stated explicitly, not chosen by the builder.

## D-018: No Copilot co-author trailer in commits

- **Date:** 2026-11-18
- **Status:** Accepted
- **Context:** The user asked for the assistant's `Co-authored-by` trailer to be removed from all commits.
- **Decision:** Commits are authored by the user only, with no co-author trailer. The three earlier commits were rewritten with `git filter-branch --msg-filter` to remove it. The repository had no remote, and the rewritten tree was checked to be identical to the original.
- **Alternatives considered:** None. This was a direct instruction.
- **Consequences:** Commit hashes from before 2026-11-18 02:00 changed. The scaffold commit `4486bb6` is now `973e576`, and the driver-fix commit `738508c` is now `1398db3`.

## D-019: MuJoCo 3.8.1 for LIBERO compatibility

- **Date:** 2026-11-18
- **Status:** Accepted. Supersedes the MuJoCo version in D-003.
- **Context:** `hf-libero` 0.1.5, the LIBERO package lerobot installs, requires `mujoco<3.9` and `robosuite==1.4.0`. Phase 0 used MuJoCo 4.0.1.
- **Decision:** Pin `mujoco==3.8.1`, the newest release below 3.9 with Python 3.12 wheels.
- **Alternatives considered:**
  - Keep MuJoCo 4 in a second environment just for the MPPI work. Two environments for one simulator adds friction with no current benefit.
  - Patch LIBERO to accept MuJoCo 4. Untested against robosuite 1.4.0's rendering and physics.
- **Consequences:**
  - The Phase 0 smoke suite re-run on 3.8.1 (scratch suite `tmp/after-lerobot`) matched the 4.0.1 results, for example 106k steps per second for the 7-DoF arm.
  - The Phase 0 records in `results/phase0/` stay as they are; they record MuJoCo 4.0.1 in their environment block.
  - Revisit when LIBERO supports MuJoCo 4.

## D-020: CMake from pip, not conda

- **Date:** 2026-11-18
- **Status:** Accepted
- **Context:** lerobot 0.7.0 depends on the pip `cmake` package, pinned below 4.2. Installing it over conda's CMake 4.5 would leave two copies writing to the same `bin/cmake`.
- **Decision:** Remove CMake from the conda part of [`env/linux-64.yml`](../env/linux-64.yml) and install `cmake>=3.29,<4.2` from pip. Installed version: 4.1.3.
- **Alternatives considered:** Keep conda's CMake and let pip overwrite it. Then the environment file would not describe what is actually installed.
- **Consequences:** Phase 2 CMake builds use CMake 4.1.3, which is new enough for CUDA 12.6 and sm_89.

## D-021: SmolVLA LIBERO checkpoint through lerobot 0.7.0

- **Date:** 2026-11-18
- **Status:** Accepted. Refines D-004.
- **Context:** D-004 chose a SmolVLA-class model. LIBERO success needs a checkpoint fine-tuned on LIBERO.
- **Decision:**
  - Policy: `lerobot/smolvla_libero` (Apache-2.0, about 450M parameters, 865 MiB file), pinned to Hub revision `a24f1f3804`.
  - It was fine-tuned from `lerobot/smolvla_base` on the `lerobot/libero` dataset for 25k steps, with a SmolVLM2-500M backbone cut to 16 layers.
  - It predicts 50-action chunks with 10 flow-matching steps, from two 256×256 cameras and an 8-dimensional state.
  - Library: `lerobot[smolvla,libero]==0.7.0`. This pulled in transformers 5.22.2, robosuite 1.4.0 and hf-libero 0.1.5, and downgraded numpy to 2.2.6. `pip check` reports no conflicts.
- **Alternatives considered:**
  - `HuggingFaceVLA/smolvla_libero`. Fewer downloads, and it is not the checkpoint lerobot's own documentation uses.
  - Larger VLAs such as pi0. Ruled out by D-004.
- **Consequences:**
  - The policy needs a camera rename map from LIBERO's names to its own: `observation.images.image` → `camera1` and `observation.images.image2` → `camera2`. Without it, `lerobot-eval` stops with "Checkpoint feature missing from the simulator".
  - lerobot also installs `wandb`, which brings in `cwevals`, an evaluation client from CoreWeave. Neither is used by this project.
  - Revision `a24f1f3804` is the Hub PR #1 fix that corrected the state width (6 to 8) and camera metadata. It is the latest commit on `main` as of 2026-11-18.
  - Measured success under lerobot's documented protocol is 63.5%, well below the SmolVLA paper's LIBERO numbers (around 87% average). The rename map and policy settings match the checkpoint's `train_config.json` (chunk size 50, `n_action_steps` 50, 10 denoising steps), and no lerobot-published number for this checkpoint was found. Phase 1 measures changes relative to this baseline. Executing fewer actions per chunk, as lerobot's Pi0.5 reproduction does with `n_action_steps=10`, is a candidate to test.
  - **Measured 2026-11-27:** with 3 denoising steps, `n_action_steps=25` raises success from 63.0% to 76.8% (paired p = 1.7e-08, D-026). More than half of the gap to the paper comes from open-loop execution of the full 50-action chunk, not the setup.
  - **Measured 2026-11-27 (MLX):** at 10 denoising steps, `n_action_steps=25` raises success from 64.8% to 74.8% (95% intervals do not overlap), at 1.76x the chunk inferences.
  - **Measured 2026-11-30 (MLX):** at 3 denoising steps, `n_action_steps=10` scores 81.25% (325/400), versus 65.25% (261/400) with 50 actions; paired p = 2.6e-10. Details are in [progress.md](./progress.md).
  - **Measured 2026-11-30 (MLX):** at 3 denoising steps, `n_action_steps=25` scores 74.25% (297/400); paired p = 0.00031 against 50 actions and 0.0011 against 10.

## D-022: Precision modes convert by stored dtype

- **Date:** 2026-11-18
- **Status:** Accepted 2026-11-18, after all four modes completed the 400-episode LIBERO baseline. Implemented in [`vla/precision.py`](../vla/precision.py).
- **Context:**
  - The checkpoint is already mixed precision. 446.8M parameters are BF16: the vision encoder, language model and action expert.
  - 3.3M parameters are FP32: the state, action and time projections and some action-expert attention projections.
  - A first attempt that cast the whole policy to BF16 failed with "mat1 and mat2 must have the same dtype": lerobot feeds FP32 state into the projection layers and does not cast inputs itself.
- **Decision:** Convert parameters and buffers according to their stored dtype instead of casting the whole module. Four modes:

  | Mode | Conversion |
  |------|------------|
  | `native` | none: the checkpoint as stored, BF16 backbone with FP32 projections |
  | `fp32` | every tensor to FP32, TF32 off |
  | `tf32` | every tensor to FP32, TF32 tensor-core matmuls on |
  | `fp16` | BF16 tensors to FP16; FP32 projections unchanged |

  `native` is the Phase 1 baseline, because it is how the model was trained and released. This replaces the plan's "FP32 and FP16 baseline" wording.
- **Alternatives considered:** `torch.autocast`, through lerobot's `--policy.use_amp`. Autocast decides precision per operation, so the precision of each layer could not be stated, which conflicts with the explicit-precision approach of D-017.
- **Consequences:**
  - FP16 risks overflow in activations that were trained in BF16. Its success rate must be measured, not assumed.
  - **Verified 2026-11-18:** all four modes run. `fp16` converts the 446.8M BF16 parameters and keeps the 3.3M FP32 ones, with no mixed-dtype errors.
  - **Measured:** precision does not change task success. All four success rates fall between 61.5% and 63.7%, with overlapping 95% intervals. `native` is the fastest mode, so it stays the baseline. Full numbers are in [progress.md](./progress.md).

## D-023: Wrap `lerobot-eval` instead of reimplementing it

- **Date:** 2026-11-18
- **Status:** Accepted
- **Context:** Success rates are only comparable with published SmolVLA numbers if the environment setup, seeds, preprocessing and episode lengths match lerobot's.
- **Decision:** [`vla/libero_eval.py`](../vla/libero_eval.py) calls lerobot's `eval_main` unchanged and adds three hooks:
  1. **Precision:** after `make_policy`, convert the policy to the requested precision (D-022).
  2. **In-loop timing:** wrap the policy's `_get_action_chunk` and time every chunk inference, with a CUDA synchronize before and after. The first 3 calls are treated as warm-up.
  3. **Microbenchmark:** after the evaluation, replay the first real LIBERO observation through `predict_action_chunk` for 10 warm-up and 100 timed calls, under `torch.inference_mode()` like lerobot's rollout loop.

  `--latency-only` runs 3 episodes of at most 200 steps on `libero_spatial` task 0. A successful episode can end after 2 chunk inferences, and one episode would not get past the 3 warm-up calls.

  Each run writes two harness records, `smolvla_libero_eval_<mode>` and `smolvla_chunk_latency_<mode>`.

  Evaluation settings:
  - batch size 1 and `MUJOCO_GL=egl`;
  - start seed 1000;
  - default suites `libero_spatial`, `libero_object`, `libero_goal` and `libero_10`;
  - lerobot's own output goes to the gitignored `results/tmp/lerobot-eval/`.
- **Alternatives considered:** A custom LIBERO rollout loop. It would be easier to time, but its success rates could not be compared with lerobot's.
- **Consequences:**
  - The hooks depend on lerobot internals (`make_policy`, `eval_policy_all` and `_get_action_chunk`). A lerobot upgrade may break them.
  - lerobot creates its output directory only as a side effect of saving videos, so the wrapper creates it itself.
  - Microbenchmark p50 runs 2% to 5% above in-loop p50 in every mode, likely because back-to-back calls keep the GPU under sustained load, while in the rollout it idles during the roughly 1 s of simulation between chunks. Compare modes within one measure, not across the two.
  - **Added 2026-11-18:** `--policy-override KEY=VALUE` (repeatable) forwards `--policy.KEY=VALUE` to `lerobot-eval`, which applies it on top of the checkpoint config. Records are named `<mode>_<tag>`, where the tag defaults to the overrides (for example `smolvla_libero_eval_native_num_steps5`), and store the overrides in `params.policy_overrides`. Checked with `num_steps=5`: the record reports `denoise_steps: 5`.

## D-024: Non-interactive LIBERO setup

- **Date:** 2026-11-18
- **Status:** Accepted
- **Context:** On first import, `libero.libero` asks a question on stdin when `~/.libero/config.yaml` is missing. Under `conda run` or any script, that fails with `EOFError`.
- **Decision:** [`scripts/setup_libero.py`](../scripts/setup_libero.py) writes the same default config without importing LIBERO, and `vla/libero_eval.py` refuses to run if the config is missing.
- **Alternatives considered:** Piping "N" into the first import. This is fragile and hides the setup step.
- **Consequences:**
  - The setup script must be run once per machine.
  - LIBERO downloads its scene assets to `~/.cache/libero/assets` the first time an environment is built.

## D-025: Three denoising steps as the Phase 1 working default

- **Date:** 2026-11-27
- **Status:** Accepted
- **Context:**
  - The denoising-step sweep ran the full 400-episode protocol at 10, 5, 3 and 2 steps in `native` precision. Success was 63.5%, 64.5%, 63.0% and 62.0%, and in-loop p50 was 142.6, 91.3, 70.4 and 61.7 ms.
  - No step count differs from the 10-step baseline in a paired test (D-026): p = 0.71, 0.89 and 0.52.
  - Latency fits about 41 ms fixed plus 10.2 ms per step (in-loop). Below 3 steps, each further step saves only about 10 ms, while the fixed prefix becomes most of the cost.
- **Decision:** Later Phase 1 optimizations (`n_action_steps`, `torch.compile`, quantization, TensorRT) are applied on top of `num_steps=3` and stack cumulatively. Each step is still compared with the 10-step `native` baseline and with the previous step.
- **Alternatives considered:**
  - 2 steps. It is 9 ms faster, but its success is the lowest of the sweep. Quantization and TensorRT add their own accuracy risk, so the user chose the step count with more margin.
  - Keeping 10 steps and testing each optimization in isolation. Clearer attribution, but the resulting numbers would not describe the configuration that will actually be deployed.
- **Consequences:**
  - The working configuration runs at 70.4 ms in-loop p50, 2.03× faster than the baseline, at 924 MiB peak.
  - Records for later steps include `num_steps3` in their names, through the automatic tag or `--tag`.
  - 2 steps stays on the Pareto chart as a measured point.

## D-026: Paired McNemar test for success comparisons

- **Date:** 2026-11-27
- **Status:** Accepted
- **Context:**
  - Every Phase 1 variant runs the same 400 episodes, with the same tasks and seeds. The 95% intervals of all variants so far overlap, but independent intervals ignore this pairing and are weaker evidence.
  - Per-episode outcomes were only in lerobot's gitignored `eval_info.json`, so a paired claim could not be reproduced from `results/` (D-012).
- **Decision:**
  - Compare success between variants with the exact two-sided McNemar test on matched episodes, using [`scripts/compare_paired.py`](../scripts/compare_paired.py).
  - From 2026-11-27, harness records store `episode_successes` for each task in `metrics.per_task`.
  - For the seven full runs made before that change, lerobot's `eval_info.json` files (40 KB each) are committed under `results/phase1/lerobot_eval_info/`. The script reads either format.
- **Alternatives considered:**
  - Comparing 95% intervals only. Needs much larger differences to detect anything.
  - Re-running the old variants to get the new record field. About 4 hours of GPU time for no new information.
- **Consequences:**
  - A variant counts as "no change in success" when p ≥ 0.05. With about 60 discordant episodes, only differences of roughly 6 points or more would be detected, so small regressions can still go unnoticed.
  - All variants measured so far (precision modes and step counts) have p ≥ 0.35 against `native`.

## D-027: RTX work on a local `rtx` branch while the Mac benchmarks

- **Date:** 2026-11-27
- **Status:** Superseded by D-031
- **Context:** Mac benchmarking has started and has made commits on the Mac's `main` that are not pushed yet. The RTX laptop's `main` matches `origin/main` at `85481f0`. Both sides edit the same documents in `docs/`.
- **Decision:** Commit RTX work to a local branch `rtx`, started from `85481f0`, and do not push it to `origin/main`. Merge the two lines once the Mac work is pushed.
- **Alternatives considered:**
  - Commit on local `main` without pushing. Equivalent, but a named branch makes the divergence explicit.
  - Push to `origin/main`. This would force the Mac to resolve conflicts in the shared docs before it can push.
- **Consequences:**
  - Records from the RTX side store `rtx` commit hashes, which stay valid after the merge if it is a merge commit rather than a rebase.
  - Expect conflicts in `docs/progress.md` (Resume here, Status, Log) and possibly `docs/commands.md` when merging. Keep both sides' log entries, newest first.
  - **Merged 2026-11-30** on the `mlx` branch. Both sides had used D-025, so the Mac's MLX-port decision was renumbered to D-029. The next RTX push also added a D-029 (`torch.compile`), before the first merge was pushed, so in a second merge on 2026-11-30 the MLX port became D-030. Before adding a decision, take the next free ID across both branches.

## D-028: Execute 25 actions per chunk in the working configuration

- **Date:** 2026-11-27
- **Status:** Accepted. Extends D-025.
- **Context:**
  - The checkpoint predicts 50-action chunks and by default executes all 50 before predicting again. With 3 denoising steps (D-025), executing fewer actions per chunk gave:

    | `n_action_steps` | Success (400 eps) | Paired p vs 50 | Chunk inferences | In-loop p50 |
    |------------------|-------------------|----------------|------------------|-------------|
    | 50 | 63.0% | — | 1,968 | 70.4 ms |
    | 25 | 76.8% | 1.7e-08 | 3,381 | 72.9 ms |
    | 10 | 80.8% | 1.4e-14 | 7,837 | 73.1 ms |

  - 10 against 25 is not significant: 25 lost and 41 gained, p = 0.064 (D-026).
  - LIBERO runs at 20 Hz, so a chunk must be ready within 1.25 s at 25 actions and 500 ms at 10. Both budgets are far above the 73 ms chunk latency.
  - **Mac results 2026-11-30:** with 3 steps on MLX, 10 actions score 81.25% (325/400) at 113.1 ms in-loop p50 and 25 actions score 74.25% (297/400) at 113.5 ms. Each matches the RTX run with the same settings (paired p = 0.88 at 10 actions and 0.22 at 25). On MLX, 10 against 25 is significant: 49 gained and 21 lost, p = 0.0011.
- **Decision:** The working configuration for the remaining Phase 1 steps is `num_steps=3` and `n_action_steps=25`, passed as `--policy-override num_steps=3 --policy-override n_action_steps=25`.
- **Alternatives considered:**
  - 10 actions. It has the highest success, but the gain over 25 is not significant, and it needs 2.3× more inferences. With synchronous chunking, inference blocks about 13% of wall time instead of about 5%. The user chose 25.
  - Keep 50. It is clearly worse on success.
- **Consequences:**
  - The reference point for the next steps is 76.8% success at 72.9 ms in-loop p50 and 923 MiB.
  - 10 actions stays on the Pareto chart as a measured point. It is the candidate to revisit once asynchronous chunking hides inference latency.
  - The Mac results add measured MLX points but do not change the choice of 25 actions as the working configuration. The MLX 10-against-25 result (p = 0.0011) strengthens the case for 10; on 2026-11-30 the user reviewed it and kept 25.
  - Later records carry `num_steps3_n_action_steps25` in their names, unless `--tag` is set.

## D-029: `torch.compile` through a wrapper hook, in `reduce-overhead` mode

- **Date:** 2026-11-30
- **Status:** Accepted. Extends D-023, D-025 and D-028.
- **Context:**
  - lerobot has its own `compile_model` and `compile_mode` config fields. They work as `--policy-override` values, but compile inside the model constructor, before the wrapper's precision conversion and the quantization steps that come next.
  - With them, dynamo hit a graph break in transformers' `SmolVLMVisionEmbeddings.forward`: boolean-mask indexing of the position ids calls `nonzero`, whose output shape depends on the data, so the whole function fell back to eager.
  - lerobot always passes `patch_attention_mask=None`, so the mask is all ones.
  - Latency-only sweep of the working configuration (D-028), microbenchmark p50: eager 63.0 ms, `default` 41.4 ms, `reduce-overhead` 40.0 ms, `max-autotune` 41.0 ms and `max-autotune-no-cudagraphs` 41.7 ms. Peak allocated memory stayed within 921 to 949 MiB.
- **Decision:**
  - [`vla/compile.py`](../vla/compile.py) compiles `policy.model.sample_actions` (prefix, KV cache and the denoising loop) after `apply_precision`, through `--compile MODE` in [`vla/libero_eval.py`](../vla/libero_eval.py).
  - Before compiling, it replaces `SmolVLMVisionEmbeddings.forward` with a copy that sets the position ids with `torch.where` instead of boolean-mask indexing. The result is the same, and the whole inference path compiles as one graph with no breaks.
  - Records store the mode in `params.compile_mode` and dynamo counters (graph breaks, compiled graphs) in `metrics.compile`. The record-name suffix gets `_compile_<mode>`.
  - The working configuration adds `--compile reduce-overhead` (CUDA graphs), the user's choice: the fastest mode, with the smallest p99 and no extra memory.
- **Alternatives considered:**
  - lerobot's `compile_model`. Compiles before our hooks, and keeps the graph break.
  - `default`. About 1 ms slower, without CUDA graphs.
  - `max-autotune`. Slower to compile (about 67 s against 46 s cold) and no faster here.
  - `torch._dynamo.config.capture_dynamic_output_shape_ops`. Traces `nonzero` instead of removing it, keeping a device-to-host sync.
- **Consequences:**
  - Full 400-episode run: 76.0% success (paired against eager 3 steps / 25 actions: 26 lost, 23 gained, p = 0.78) at 43.1 ms in-loop p50, 1.69× faster than eager and 3.31× faster than the 10-step baseline.
  - CUDA graphs save only about 1 ms over `default`, so the compiled chunk is bound by GPU work, not kernel launches. Further gains have to cut compute: quantization, TensorRT, or fewer image tokens.
  - The first chunk compiles for 46 to 96 s depending on the mode when the inductor cache is cold, and about 7 s when it is warm. The in-loop warm-up discards it, but `first_chunk_ms` in a record depends on the cache state.
  - The microbenchmark recompiles once, because its replayed batch holds inference-mode tensors; its warm-up calls absorb this.
  - The patch depends on transformers' `SmolVLMVisionEmbeddings` internals. A transformers upgrade must re-check it, and `metrics.compile.graph_breaks` should stay 0.

## D-030: MLX port of the SmolVLA network only

- **Date:** 2026-11-27
- **Status:** Accepted
- **Context:** Phase 1 step 3 compares SmolVLA on MLX with PyTorch on MPS and on the RTX. mlx-vlm has no SmolVLA action expert, and LIBERO evaluation already runs through `lerobot-eval` (D-023).
- **Decision:**
  - [`vla/mlx_smolvla.py`](../vla/mlx_smolvla.py) reimplements only the network: vision tower, connector, the 16-layer VLM prefix with its K/V cache, the action expert and the Euler loop. Parameter names mirror the checkpoint, so weights load strictly.
  - [`vla/mlx_backend.py`](../vla/mlx_backend.py) converts the loaded lerobot policy's own parameters (so `--precision` carries over) and replaces `VLAFlowMatching.sample_actions`. lerobot keeps processors, image resizing, tokenization, noise sampling (the same torch RNG stream as PyTorch runs) and post-processing, on the CPU. `vla/libero_eval.py --backend mlx` selects it.
  - Numerics follow lerobot's `native` mode on CPU/CUDA, including details that are easy to miss: RoPE wavelength 10 000 (lerobot's `apply_rope`, not the config's 100 000), the BF16-rounded image scale `sqrt(960)`, FP32-promoted layer-0 residual, the timestep rounded to FP32 before the FP64 sinusoid, and GELU/SiLU/LayerNorm evaluated in FP32 and rounded once to BF16, as PyTorch does. Without the last point MLX rounds after each primitive, and the vision MLP's error was 1.4x PyTorch's.
  - The last VLM layer's attention and MLP are skipped: only its K/V are ever read.
  - Step-invariant work is hoisted and the graph is compiled (added 2026-11-27): the cross-attention layers' K/V projections of the prefix run once per chunk instead of once per denoising step, and the vision tower, VLM prefix and expert step run under `mx.compile`. Both are bit-identical to eager execution (unit test and checkpoint check) and are the default; `load_mlx_policy(policy, compile=False)` gives the eager graph for debugging.
  - Correctness is checked by [`vla/mlx_parity.py`](../vla/mlx_parity.py) against a PyTorch FP32 reference, stage by stage: image features, prefix K/V on valid tokens, and the velocity at every denoising step with all backends evaluated at the same reference x_t (teacher forcing). MLX must stay within 1.5x of PyTorch-native's own error; on seeds 0, 3 and 5 it is within 1.3x and mostly at 1.0x.
- **Alternatives considered:**
  - Porting through mlx-vlm's SmolVLM. It covers the VLM but not the expert, the cross-attention to projected K/V, or lerobot's RoPE, so most of the model would still be custom.
  - Comparing closed-loop actions. On random (out-of-distribution) inputs, BF16 trajectories end ~10% apart for some seeds even between lerobot's own BF16 runs on MPS and on CPU (seed 3: CPU 10%, MPS 0.5%; MLX 10% on 3 of 8 seeds), while a 1e-3 noise perturbation moves FP32 output by under 0.1%. Closed-loop error therefore measures sensitivity to the BF16 rounding pattern, not implementation error; it is printed for information only. Task success over the LIBERO protocol is the end-to-end check.
  - Padding rows in prefix K/V comparisons. Their queries are fully masked: PyTorch softmaxes over `finfo.min` (uniform weights) and MLX's fused kernel does something else. They are masked as keys everywhere downstream, so they are excluded from the comparison.
- **Consequences:**
  - Real-time chunking, image special tokens and fixed prefix padding are not ported and raise errors.
  - MLX records report `mlx_peak_memory_mib`, a true peak for the network only. lerobot's CPU copy of the policy is not counted.
  - The PyTorch MPS reference computes the timestep embedding in FP32 (`get_safe_dtype`), unlike CPU/CUDA. The port follows CPU/CUDA; the difference is under 1.4e-4 and does not change parity.
  - **Measured 2026-11-30:** compiled MLX with 3 denoising steps and 10 actions scores 325/400 at 113.1 ms in-loop p50 and 1,433 MiB MLX peak. The matching RTX run scores 323/400; a paired test found no significant difference (p = 0.88), not proof of equivalence.
  - **Measured 2026-11-30:** with 3 steps and 25 actions, MLX scores 297/400 at 113.5 ms in-loop p50, against 307/400 for the matching eager RTX run (p = 0.22).

## D-031: `main` as the common branch, `rtx` and `mlx` as machine branches

- **Date:** 2026-11-30
- **Status:** Accepted. Supersedes D-027.
- **Context:**
  - D-027 kept RTX work on `rtx` until the Mac work was pushed. The Mac work is now on `origin/mlx`, and `mlx` (`1a9d8d6`) has merged all of `rtx` and `main`, so `main` could be fast-forwarded to it with no conflicts.
  - Both machines still run long benchmarks in parallel and edit the same documents in `docs/`.
  - Decision IDs collided twice while each branch numbered its own (D-025, then D-029; see D-027).
- **Decision:**
  - `main` is the common branch. It holds the combined state of both machines and is only advanced by fast-forward or by merge commits from a machine branch, never by rebase or force push.
  - `rtx` (RTX laptop) and `mlx` (Mac) stay as per-machine working branches. Before editing shared docs, a machine merges `origin/main` into its branch. When a result is committed, it merges its branch into `main` with a merge commit (or a fast-forward) and pushes `main` and its branch.
  - Before adding a decision, take the next free ID on `origin/main`, after fetching.
- **Alternatives considered:**
  - Work on `main` only. Simpler, but a run on one machine could be interrupted by pulling the other machine's doc edits, and records would mix the two lines' commits.
  - Keep `mlx` as the de facto integration branch. It worked, but the name suggests Mac-only work.
- **Consequences:**
  - Records keep pointing at valid commits, since branches are merged, not rebased (as in D-027).
  - Conflicts in `docs/progress.md` (Resume here, Status, Log) move to merges into `main`. Keep both sides' log entries, newest first.
  - On 2026-11-30, `main`, `rtx` and `mlx` were all brought to the same commit.

## D-032: W8A8 INT8 quantization as a measured point, not the working configuration

- **Date:** 2026-11-30
- **Status:** Accepted. Extends D-029.
- **Context:**
  - A stage profile of the compiled working configuration (D-029) found 38.3 ms of GPU kernel time per 39.1 ms chunk, mostly BF16 GEMMs and attention. Eager stage times: vision tower and connector 12.5 ms per image (two images), VLM prefix 9.8 ms, each denoising step 9.1 ms. Weight-only INT8 would save memory traffic, but the chunk is compute-bound, so only INT8 tensor-core math can help.
  - Compiled GEMM microbenchmarks at SmolVLA shapes, dynamic W8A8 against BF16: vision MLP (1,024 tokens) 1.77 to 1.84×, vision attention projections 1.48×, VLM prefix (177 tokens) 1.33 to 1.39×, action expert (50 tokens) 0.91×.
  - torchao was not installed; its torch 2.14 compatibility is unverified.
- **Decision:**
  - [`vla/quantize.py`](../vla/quantize.py) replaces every `nn.Linear` in the vision tower, connector and VLM text model (72 + 1 + 112) with `Int8Linear`: symmetric INT8 weights per output channel, INT8 activations per token at run time, INT32 accumulation through `torch._int_mm`, FP32 rescale and bias, output in the input dtype. The user chose this own module over torchao (no new dependency). The action expert and the FP32 projections stay as stored.
  - `--quantize w8a8` in [`vla/libero_eval.py`](../vla/libero_eval.py) applies it after the precision conversion and before `--compile`. CUDA only. Records store `params.quantize` and `metrics.quantize`, and names get `_w8a8`.
  - The full 400-episode run scored 74.0% at 30.7 ms in-loop p50 (1.40× compiled BF16), with no significant change in success (p = 0.31). The user kept compiled BF16 as the working configuration, because the 2-point drop is within what the paired test cannot detect (D-026) and W8A8 has about 6× BF16's action error. W8A8 stays on the Pareto chart.
- **Alternatives considered:**
  - torchao `Int8DynamicActivationInt8Weight`. Same scheme, adds a dependency.
  - Quantizing the expert too. Its GEMMs are slower in INT8 at 50 tokens.
  - Mixed precision keeping the most sensitive layers in BF16 (vision `fc2`, VLM `down_proj` and q/k/v; see Consequences). Not run.
  - Weight-only INT8. Does not cut compute.
- **Consequences:**
  - Against an FP32 reference on a real LIBERO observation, W8A8's relative error is 4.4 to 6.4× BF16-native's at every stage (image features 3.6%, prefix K/V 2.9 to 6.3%, actions 3.9%); the largest executed-action difference is 0.072 against 0.018 for BF16, with actions up to 2.55. Quantizing one group of linears at a time, vision `fc2` (3.6× native action error), VLM `down_proj` (3.5×) and VLM q/k/v (3.1×) contribute most; VLM `o_proj` (1.3×) and the connector (1.3×) least.
  - Weights drop from 508 MB to 254 MB for the replaced linears, and the microbenchmark peak from 922 to 672 MiB. The in-loop record's 990 MiB peak is the one-time conversion transient (measured at 989.6 MiB), because that record's peak counter is reset before the policy loads.
  - TensorRT and prefix caching build on compiled BF16. TensorRT's own INT8 or FP8 paths, if tried, should be compared with this point. **2026-11-30:** compared in D-035. TensorRT INT8 for the vision tower alone is faster than W8A8 (27.8 against 30.7 ms) and has lower action error (4.15% against 4.78%); FP8 was ruled out on accuracy.

## D-033: Conda numpy 2.2.6 with Accelerate BLAS in the Mac environment

- **Date:** 2026-11-30
- **Status:** Accepted. Extends D-010 and D-021.
- **Context:**
  - Installing `ros-jazzy-ros-base` from RoboStack (D-010) pulls in conda's numpy. Unpinned, the solver installs numpy 2.5.5 over lerobot's pip-installed 2.2.6 (D-021).
  - conda-forge's numpy 2.2.6 links OpenBLAS and `llvm-openmp`. torch's macOS wheel ships its own `libomp.dylib`, so importing torch next to it aborted with "OMP: Error #15" (two OpenMP runtimes in one process). The pip numpy wheel uses Accelerate and has no such conflict.
- **Decision:** [`env/osx-arm64.yml`](../env/osx-arm64.yml) pins `numpy=2.2.6` and selects Apple's Accelerate BLAS with `libblas=*=*accelerate`, next to `ros-jazzy-ros-base`.
- **Alternatives considered:** Not recorded on the Mac.
- **Consequences:**
  - After the change, `pip check` is clean, the harness tests and `vla.mlx_parity --seed 0` pass, and an MLX latency-only run matches the full run before the install (113.4 against 113.5 ms in-loop p50).
  - The RTX laptop has not installed RoboStack yet. A dry run there should check whether it also replaces pip numpy or adds a second OpenMP runtime.
  - First recorded as D-032 on the `mlx` branch; renumbered on merge because the RTX's W8A8 decision took D-032 first (D-031).

## D-034: NVIDIA driver 580 from Ubuntu's repository, with `nvidia-drm.modeset=0`

- **Date:** 2026-11-27 (recorded 2026-11-30)
- **Status:** Accepted. Supersedes the driver part of D-005, and D-015.
- **Context:**
  - Until 2026-11-17, Secure Boot rejected the DKMS-built NVIDIA module, so it never loaded at boot on this install. Enrolling the key (D-005) and then disabling Secure Boot (D-014), before any benchmark ran, let driver 570.124.04 load at boot for the first time. Severe boot freezes started then.
  - The journal (141 boots since April 2025) shows that on the failed boots `nv_drm_load` blocked forever on an internal NVIDIA lock (`rm_init_adapter` → `os_acquire_rwlock_write`) while holding the DRM lock. `i915` registration, `gpu-manager` and the login screen then waited behind it, and the screen never left the splash. The system was still running: those boots ended with a power-key shutdown.
  - About 26 of 32 boots with Secure Boot disabled hung, on both kernels 6.8.0-57 and 6.8.0-149. The D-015 parameters did not change this; the boots that worked with them were luck.
  - Build 570.124.04 came from the graphics-drivers PPA and is no longer offered; Ubuntu moved 570 users to 580.
- **Decision:** On 2026-11-27, at the user's request:
  - Replace 570.124.04 (PPA, built by DKMS, self-signed) with `nvidia-driver-580` 580.178.04 and `linux-modules-nvidia-580-generic-hwe-22.04` from Ubuntu's repository: prebuilt modules signed by Canonical, updated with each kernel. The PPA is disabled (commented out).
  - Set `GRUB_CMDLINE_LINUX_DEFAULT="quiet splash nvidia-drm.modeset=0"` and remove `i915.force_probe=46a3 modprobe.blacklist=xe`. With modesetting off, `nvidia-drm` skips the early-boot GPU initialisation that deadlocked; the GPU initialises on first use. The GRUB setting overrides the driver's `options nvidia_drm modeset=1` in `/etc/modprobe.d/`.
  - Backups are in `/root/nvidia-fix-backup-20261127-020206/`.
- **Alternatives considered:**
  - `prime-select intel`. Stable, as the machine ran before 2026-11-17, but no CUDA.
  - Blacklisting the NVIDIA modules on the kernel command line so `gpu-manager` loads them later. Worked on one boot; unproven.
  - `NVreg_DynamicPowerManagement=0x00` (GPU power saving off). Kept in reserve in case hangs return; it costs battery life.
- **Consequences:**
  - Both boots since the change were clean; the current one (from 2026-11-27 10:48) logs `Initialized nvidia-drm` and no "blocked for more than" messages. The old failure was random, so a few more reboots are needed before calling it fixed.
  - `i915` drives the iGPU (`card1`) and `nvidia` the RTX 4050 (`card2`). `xe` is loaded again but binds no device. Xorg holds about 4 MiB of VRAM, as before. Prime mode is still on-demand.
  - No Wayland session on NVIDIA (the desktop uses X11), and the one external output wired to the NVIDIA GPU (likely USB-C DisplayPort) may tear.
  - The driver supports CUDA 13.0. The project stack is unchanged and verified on 580 (2026-11-30): torch 2.14.1+cu126, the conda CUDA 12.6 toolkit and `tensorrt-cu12` 11.4. The harness tests and the quick smoke suite pass.
  - The CUDA 12.8 ceiling behind D-006 and D-009 is gone: torch 2.15 with CUDA 13, `tensorrt-cu13` and `torch-tensorrt` (whose 2.14.0 release pulls `tensorrt_cu13`) became possible. None is adopted yet.
  - **Records:** every RTX record up to 2026-11-19 ran on 570.124.04 with kernel 6.8.0-57; every one from 2026-11-27 02:22 on ran on 580.178.04 with kernel 6.8.0-149. Each record stores both in `environment`. Phase 1 comparisons that span the change: the step sweep and the 50-action point (D-025) on 570, and the action-count, `torch.compile` and W8A8 runs (D-028, D-029, D-032) on 580.
  - **No driver effect is visible beyond thermal spread.** Microbenchmark p50 with 3 steps (eager): 66.7 ms on 570 (2026-11-19, 75 °C mean), 70.1 ms on 580 with the same per-chunk work (2026-11-27, 76 °C) and 63.8 ms on 580 in a latency-only check (2026-11-30, 58 °C). The recorded runs measure the microbenchmark after 35 minutes of evaluation, so GPU temperature moves p50 by about 10% on one driver. Latency comparisons across the change hold within about 5%, and success comparisons are unaffected.

## D-035: TensorRT INT8 vision tower with SmoothQuant, as measured points, not the working configuration

- **Date:** 2026-11-30
- **Status:** Accepted. Extends D-009, D-017, D-029 and D-032.
- **Context:**
  - The compiled working configuration (D-029) spends about 31 ms of a 39.6 ms chunk (microbenchmark, synthetic inputs) on fixed work: the vision tower and connector about 24 ms (two images) and the VLM prefix about 7 ms. Each denoising step costs about 2.7 ms.
  - **BF16 TensorRT gains little.** For one image, a BF16 engine took 11.4 ms against 12.0 ms for compiled PyTorch. One image is about 212 GFLOP, so that is about 18.6 TFLOPS, at the BF16 tensor-core roofline of this 60 W GPU. TensorRT fuses the attention into one MHA kernel per layer, and the rest is BF16 GEMMs.
  - **`torch-tensorrt` is not an option** on the kept cu126 stack: its 2.14.0 release installs `tensorrt_cu13` 11.1. The user kept cu126 after the driver allowed CUDA 13 (D-034). The dynamo ONNX exporter needs `onnxscript`, which is not installed. The legacy exporter works, but not on BF16 SDPA.
  - **FP8 (E4M3) is accuracy-limited.** Image-feature error against FP32 stayed between 5.8% and 6.7% with per-tensor, per-token or smoothed scales (simulated on real LIBERO images). With 3 mantissa bits it lacks precision, not range. Speed was 7.1 ms per image.
  - **INT8 needs SmoothQuant.** TensorRT INT8 uses static per-tensor activation scales. Without smoothing they gave 14% image-feature error, against 4.0% for W8A8's dynamic per-token scales. With SmoothQuant α = 0.9 the error was 4.5%, and keeping the MLP `fc2` in BF16 brought it to 2.8%. Its sensitivity is spread over all 12 layers.
- **Decision:**
  - [`vla/trt_vision.py`](../vla/trt_vision.py) exports the vision tower and connector to ONNX with the legacy exporter and eager attention. With lerobot's all-ones patch mask, the position ids are `arange(1024)`, and the export wrapper's output is bit-identical to `embed_image`.
  - The ONNX graph surgery inserts, before every weight MatMul: a `Mul` by 1/s (SmoothQuant, s = amax_x^0.9 / amax_w^0.1 per input channel, which TensorRT fuses into the preceding LayerNorm or GELU); per-tensor INT8 Q/DQ on the activation; and INT8 weights per output channel, scaled by s. The engine is strongly typed (D-017), built with the `tensorrt-cu12` Python API (D-009), and cached under the gitignored `build/trt/`, keyed by the ONNX bytes, the TensorRT version and the GPU.
  - Calibration: per-input-channel activation maxima from an FP32 copy of the tower, on 638 images captured from LIBERO rollouts with seed 0 (1 episode per task, working configuration). The evaluation seeds are 1000 to 1009. The maxima are committed as [`results/phase1/calibration/smolvla_vision_act_amax_seed0.json`](../results/phase1/calibration/smolvla_vision_act_amax_seed0.json) and regenerate bit-identically.
  - At run time the engine is a torch custom op (`sixgig::trt_vision`) on torch's current stream. `torch.compile` keeps 0 graph breaks, and `reduce-overhead` captures the TensorRT launch in its CUDA graph. `--trt-vision {bf16,int8,int8-fc2-bf16}` in [`vla/libero_eval.py`](../vla/libero_eval.py) applies it after the precision conversion and before `--compile`, then moves the PyTorch tower to the CPU. It requires `--precision native` and excludes `--quantize`.
  - **The user kept compiled BF16 as the working configuration.** Both INT8 variants are Pareto points.
- **Alternatives considered:**
  - FP8 E4M3. About 6% image-feature error at best; see Context.
  - BF16 TensorRT for the vision tower and action head, as [plan.md](./plan.md) first listed. Measured for the tower at about 4% faster; estimated at 2 to 3.5 ms for both. The action head was not exported: it is about 8 ms of the chunk, and INT8 GEMMs at its 50 tokens are slower than BF16 (D-032).
  - `torch-tensorrt`, or NVIDIA ModelOpt for Q/DQ insertion. Each adds a dependency; `torch-tensorrt` would also bring the CUDA 13 TensorRT.
  - Calibrating on random inputs. Out of distribution; on noise images, unsmoothed INT8 had 22% error.
- **Consequences:**
  - Full 400-episode runs on top of 3 steps, 25 actions and `--compile reduce-overhead`, from commit `9cb7f47` with a clean tree:

    | Variant | Success | Paired vs compiled BF16 (lost / gained, p) | In-loop p50 / p99 | Microbenchmark p50 | Action error vs FP32 |
    |---------|---------|--------------------------------------------|-------------------|--------------------|----------------------|
    | Compiled BF16 (working configuration) | 76.0% (304) | — | 43.1 / 44.1 ms | 41.5 ms | 0.84% |
    | `--trt-vision int8` | 77.5% (310) | 17 / 23, p = 0.43 | 27.8 / 28.5 ms | 27.0 ms | 4.15% |
    | `--trt-vision int8-fc2-bf16` | 75.75% (303) | 25 / 24, p = 1.0 | 32.0 / 32.8 ms | 30.5 ms | 2.89% |
    | `--trt-vision bf16` (run 2026-12-01) | 74.75% (299) | 29 / 24, p = 0.58 | 39.6 / 40.7 ms | 38.4 ms | 0.68% (D-038) |
    | W8A8 (D-032) | 74.0% (296) | 28 / 20, p = 0.31 | 30.7 / 31.8 ms | 30.8 ms | 4.78% |

  - `int8` is the fastest measured point: 1.55× compiled BF16 and 5.1× the 10-step baseline. Against W8A8 it is faster, has lower action error, and scored 3.5 points higher (p = 0.059).
  - Action error is the mean relative error of the 50-action chunk against an FP32 policy with the same noise, over 48 preprocessed observations from held-out rollouts (seed 2000), measured with scratch scripts. D-038 repeats it reproducibly over 323 observations, adds TensorRT BF16 and converts it to commanded end-effector drift: 0.55% (compiled BF16), 0.68% (TensorRT BF16), 2.19% (`int8-fc2-bf16`), 3.38% (`int8`) and 4.35% (W8A8), in the same order as here.
  - **TensorRT BF16 end to end** (added 2026-12-01, from commit `254c773` with uncommitted docs edits in the tree, so the record is marked dirty; no code differed from the commit): 74.75% at 39.6 ms in-loop p50, 1.09× compiled BF16 and no significant change in success. Against `int8` it lost 24 and gained 35 episodes (p = 0.19). The per-chunk saving (3.5 ms in the loop, 3.1 ms in the microbenchmark) is larger than the per-image check suggests (12.0 against 12.1 ms, so about 0.2 ms for two images); mean SM clocks were the same in both microbenchmarks (2,183 and 2,182 MHz), so it is not a thermal effect. It was not profiled further. It is not a Pareto point, because `int8-fc2-bf16` is faster at higher success. Its engine is 193 MiB with 18 MiB of scratch, so its memory (718 + 211 MiB) matches compiled BF16 (922 MiB). Per image, on 64 held-out images, image-feature error against FP32 is 4.4% (`int8`), 3.0% (`int8-fc2-bf16`), 0.81% (TensorRT BF16) and 0.63% (PyTorch BF16), at 6.5, 8.2, 12.0 and 12.1 ms. Records: `results/phase1/smolvla_vision_trt_*.json`.
  - **Memory.** The `int8` engine is 106 MiB with 11 MiB of scratch (`int8-fc2-bf16`: 133 and 14 MiB), allocated by TensorRT outside PyTorch's counters. PyTorch's steady-state peak drops from 922 to 718 MiB, because the tower moves to the CPU. The in-loop records show 1,023 MiB, which is the one-time export transient, as with W8A8.
  - **Build cost.** The first run builds the engine in 16 to 22 s; later runs load it from `build/trt/`.
  - **Fragility.** The export depends on transformers' SigLIP internals and the legacy TorchScript exporter, which PyTorch has deprecated. A transformers or torch upgrade must re-check `vla.trt_vision check`.
  - The calibration covers the working configuration's image distribution. A different camera setup or task suite needs a new capture.

## D-036: Prefix caching is lerobot's in-chunk KV cache; nothing further is cached

- **Date:** 2026-11-30
- **Status:** Accepted. Closes the last mandatory Phase 1 step; extends D-029.
- **Context:**
  - lerobot's `sample_actions` already caches the prefix within a chunk (`use_cache=True` in the checkpoint): the two images, language and state go through the 16 VLM layers once, every layer's post-RoPE K/V is kept in a `DynamicCache`, and each denoising step attends to it. Every Phase 1 record since the baseline uses this path.
  - **Nothing can be cached across chunks.** Image and language tokens all have `att_mask` 0, so they attend to each other in both directions; every prefix K/V depends on the current images, which change every chunk. Only the state token is causal, and it comes last. The constant language embedding lookup is negligible.
  - **One in-chunk redundancy is left.** In the 8 cross-attention layers (odd indices; the even ones are self-attention), the action expert passes the cached prefix K/V through its own `k_proj`/`v_proj` at every denoising step, although they are the same for all steps of the chunk.
  - The prefix is 177 tokens: 2 × 64 image tokens, the language padded to 48 (`pad_language_to=max_length`) and 1 state token. LIBERO prompts are 5 to 22 tokens (libero_spatial task 0: 20), so 28 of the 177 are padding, masked out of attention.
- **Decision:**
  - [`vla/prefix_cache.py`](../vla/prefix_cache.py) measures three variants at the working configuration's 3 denoising steps, on real-shaped inputs (random pixels, the tokenized prompt of libero_spatial task 0, random state, fixed noise): `cache` (lerobot as is), `nocache` (the prefix recomputed with the suffix at every step, as in training) and `hoist` (the expert's cross-attention K/V projections computed once per chunk). Records `results/phase1/smolvla_prefix_cache_*.json`, from commit `7e6546a` with a clean tree, 200 iterations each:

    | Variant | Eager p50 | `reduce-overhead` p50 / p99 | Output vs `cache` |
    |---------|-----------|-----------------------------|-------------------|
    | `cache` (working configuration) | 62.3 ms | 40.0 / 40.7 ms | — |
    | `nocache` | 69.4 ms | 50.0 / 50.6 ms | 0.55% relative error (BF16 rounding; eager 0.69%) |
    | `hoist` | 62.0 ms | 39.7 / 40.4 ms | bit-identical |

  - **The user chose to record this as done with no inference change.** The working configuration stays compiled BF16 with lerobot's cache (D-029).
- **Alternatives considered:**
  - Adopting `hoist` as a flag. Bit-identical, so success could not change, but it saves only 0.35 ms (0.9%) compiled, consistently across repeats (0.28 to 0.35 ms in scratch runs).
  - A cross-chunk cache. Not possible without retraining with a causal image-then-language mask.
  - Padding the language to its own length instead of 48 tokens (`pad_language_to=longest`). Not prefix caching, and not measured; it would remove the 28 padding tokens from the prefix, equivalent up to rounding because padded tokens are masked and position ids skip them.
- **Consequences:**
  - The in-chunk cache is worth 10.0 ms per chunk compiled (1.25×) and 7.1 ms eager. Without it, each of the 2 steps after the first reruns the 177-token VLM prefix, about 5 ms compiled, so a denoising step would cost about 7.7 ms instead of about 2.7 ms (D-035).
  - All mandatory Phase 1 optimization steps are done ([plan.md](./plan.md)). The 40.0 ms here is a synthetic-input microbenchmark; the working configuration's recorded latency is 43.1 ms in-loop and 41.5 ms microbenchmark p50 (D-029, D-035).

## D-037: Submit Phase 1 as the complete capstone project

- **Date:** 2026-12-01
- **Status:** Accepted. Narrows D-002 for the capstone submission.
- **Context:**
  - The HPC capstone is evaluated on the depth of the analysis (a live presentation with viva on 6 December 2026, then a report, the code and the slides), not on the breadth of components. The guidelines ask for an objective, a baseline, hardware specifications, the approaches attempted, pre- and post-optimization performance, results and a conclusion.
  - Phase 1 covers every section on its own: a baseline in four precision modes, every mandatory optimization step with a full 400-episode run and a paired test, a second platform (MLX), and the records behind each number. `mppi/` and `system/` are still empty; Phase 2 alone (CUDA kernels, a CPU baseline and Nsight profiling) is several days of work.
- **Decision:** At the user's request, submit Phase 1 on both machines as the complete project. Phases 2 (CUDA MPPI) and 3 (dual-machine integration) and the P4 stretch goal are presented as future work. The deliverables are built from the committed records by scripts in [`report/`](../report/):
  - `build_figures.py`: every data chart, including the Phase 1 Pareto charts (success against latency and against memory, both machines);
  - `build_diagrams.py`: the explanatory diagrams;
  - `build_report.py`: the report as two self-contained HTML files, a technical edition and a newcomer edition with plain-language explanations, hover definitions and a glossary;
  - `build_slides.py`: the presentation deck, 12 main slides for the 7-minute talk with speaker notes, and backup slides for the viva.
- **Alternatives considered:**
  - Start Phase 2 before the presentation. It would leave a partial MPPI library and less time for the report and slides, which carry all the marks.
  - A report in Markdown or PDF only. The user asked for an HTML article in the style of Anthropic and OpenAI research posts, plus an explained edition for newcomers.
- **Consequences:**
  - [plan.md](./plan.md) keeps Phases 2 and 3 as the plan beyond the capstone; their order and scope are unchanged.
  - The report tools run outside the `sixgig` environment, from any Python with [`report/requirements.txt`](../report/requirements.txt), so the benchmark environment is not modified.
  - Two charts use numbers that are not in committed records: the `torch.compile` mode sweep (scratch runs, values from [progress.md](./progress.md)) and the stage breakdown (profiles in D-032 and D-035). Their captions say so.

## D-038: Action drift: open-loop motor-command error against FP32, in controller units

- **Date:** 2026-12-01
- **Status:** Accepted. Extends D-035; uses the D-012 harness.
- **Context:**
  - Task success over 400 episodes cannot resolve differences under about 6 points (D-026), so the cheaper-math variants (W8A8, TensorRT) all looked equal on success. D-035's action error (relative error of the normalized 50-action chunk, 48 observations) came from scratch scripts, was not in a record, did not cover TensorRT BF16, and had no physical unit.
  - Closed-loop trajectories do not isolate numerical error: two BF16 runs of the same policy can end about 10% apart on their own (vla/mlx_parity.py).
  - LIBERO drives the Panda arm with robosuite's `OSC_POSE` controller in delta mode at 20 Hz. Each action is clipped to [-1, 1] and scaled to at most 0.05 m and 0.5 rad per step (`robosuite/controllers/config/osc_pose.json`). The 7th channel opens or closes the gripper by sign.
- **Decision:**
  - [`vla/action_drift.py`](../vla/action_drift.py) measures drift open loop. `capture` records every preprocessed observation that reaches `_get_action_chunk` in the working configuration (eager), 1 episode per task at seed 2000, held out from calibration (seed 0) and evaluation (1000 to 1009): 323 observations, stored losslessly under the gitignored `build/drift/`. `measure` builds each variant as `vla.libero_eval` does, replays every observation with the same flow-matching noise, unnormalizes with lerobot's postprocessor and compares with FP32 eager.
  - Metrics, over the 25 executed actions of each chunk unless noted: `chunk_rel_error` (D-035's statistic, whole normalized chunk); `action_rel_error` (env units); **`chunk_pos_drift_mm`**, the norm of the summed clipped position differences × 50 mm, that is, how far the end-effector setpoint has been commanded away from FP32's by the time the chunk is re-planned; `chunk_rot_drift_deg`, the same for rotation; `step_pos_error_mm`; and gripper sign flips.
  - Uncompiled PyTorch BF16 (`native`, eager) is the floor: the error the checkpoint makes by itself.
- **Consequences:**
  - Record `results/phase1/smolvla_action_drift-20261201T222159.json` (323 observations; from commit `254c773` with uncommitted docs edits in the tree, so marked dirty; no code differed apart from the new, untracked tool):

    | Variant | Chunk error (D-035 statistic) | Position drift per chunk, mean / p95 / max | Rotation drift, mean / p95 | Per-step position error | Gripper flips (steps / chunks) |
    |---------|-------------------------------|--------------------------------------------|----------------------------|-------------------------|--------------------------------|
    | PyTorch BF16, eager (floor) | 0.86% | 2.4 / 4.8 / 8.0 mm | 0.25 / 0.49° | 0.17 mm | 0.06% / 1.5% |
    | Compiled BF16 (working configuration) | 0.55% | 1.7 / 3.2 / 6.5 mm | 0.17 / 0.37° | 0.11 mm | 0.02% / 0.6% |
    | TensorRT BF16 vision | 0.68% | 2.0 / 4.0 / 6.6 mm | 0.23 / 0.46° | 0.14 mm | 0.05% / 1.2% |
    | TensorRT INT8 vision, fc2 in BF16 | 2.19% | 5.5 / 10.9 / 21.8 mm | 0.63 / 1.24° | 0.37 mm | 0.10% / 2.5% |
    | TensorRT INT8 vision | 3.38% | 8.0 / 16.9 / 37.0 mm | 0.92 / 1.71° | 0.55 mm | 0.28% / 6.8% |
    | W8A8 (D-032) | 4.35% | 14.0 / 29.0 / 79.8 mm | 1.56 / 3.12° | 0.84 mm | 0.24% / 5.6% |

  - Both BF16 variants stay at or below the checkpoint's own floor. The TensorRT INT8 variants drift 2.3× (`int8-fc2-bf16`) and 3.4× (`int8`) as far as the floor, and W8A8, which also quantizes the VLM, 5.9×. None of this showed up in task success: re-planning every 25 actions (1.25 s) corrects the offset, and LIBERO's tolerances absorb a few millimetres. On a real arm, or with longer open-loop horizons, the INT8 points carry this cost.
  - The ranking matches D-035's 48-observation numbers; the values are 9 to 35% lower on the larger set.
  - Drift is the commanded setpoint offset, not the achieved motion. The OSC controller tracks the setpoint with a lag, and contacts change the result. Gripper flips are counted per step, so a flip near a grasp can matter more than its share suggests.
  - `measure` takes about 3.5 minutes for all variants; FP32 is rebuilt each time. Adding a variant means adding it to `VARIANTS`.

