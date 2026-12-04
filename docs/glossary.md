# Glossary

Terms for everything this project implements or depends on. Each entry says what it is and where it appears in the project. Phases refer to [plan.md](./plan.md).

## Architecture

- **SixGig:** the project name. It refers to building real-time robot intelligence inside the RTX 4050's 6 GB of VRAM.
- **System 1 / System 2:** a split between a fast, reactive controller (System 1: the VLA and MPPI on the RTX laptop) and a slow, deliberative planner (System 2: the VLM on the Mac). Used in Phase 3.
- **Dual-machine stack:** the Mac and RTX laptop working as one robot brain over wired LAN. See D-011 in [decisions.md](./decisions.md).
- **Latency budget:** a per-stage breakdown of end-to-end delay: render, transport, perception, VLA, MPPI, actuation. Produced in Phase 3.

## Models and learning

- **VLA (vision-language-action model):** a model that maps camera images and a language instruction to robot actions. Optimized in Phase 1.
- **SmolVLA:** a small open VLA of about 0.5B parameters, supported by lerobot. This project uses the LIBERO fine-tune `lerobot/smolvla_libero` (D-021). It is built on SmolVLM2-500M, truncated to 16 layers, plus a smaller "action expert" transformer that generates actions.
- **Action expert:** the part of SmolVLA that turns the backbone's features into an action chunk by flow matching. It attends to the backbone's cached keys and values.
- **Mixed-precision checkpoint:** a model whose stored weights use more than one dtype. SmolVLA stores 446.8M parameters in BF16 and 3.3M in FP32. See D-022.
- **Precision modes `native` / `fp32` / `tf32` / `fp16`:** how a VLA's weights are converted before inference, defined in [`vla/precision.py`](../vla/precision.py). See D-022.
- **In-loop latency vs microbenchmark latency:** in-loop latency is each action-chunk inference timed during real LIBERO episodes. The microbenchmark replays one real observation many times in isolation. See D-023.
- **Wilson interval:** the 95% confidence interval lerobot reports for success rates. With few episodes it is wide: 2/2 successes gives 34% to 100%.
- **VLM (vision-language model):** a model that reasons over images and text. Used as the task planner on the Mac in Phase 3.
- **Action chunking:** predicting a short sequence of future actions in one inference instead of one action per step. SmolVLA predicts 50 actions; `n_action_steps` controls how many are executed before predicting again. See D-028.
- **Asynchronous action chunking:** computing the next chunk while the robot executes the current one, which hides inference latency. Phase 1.
- **Flow matching / denoising steps:** the iterative refinement some VLA action heads use to produce actions. Fewer steps means lower latency but possibly lower accuracy. Phase 1.
- **Prefix caching (KV cache reuse):** reusing attention keys and values for the unchanged prompt and image tokens instead of recomputing them. In SmolVLA the prefix (images, language, state) is cached once per chunk and reused by every denoising step; it cannot be reused across chunks, because image and language tokens attend to each other. See D-036.
- **Constrained decoding:** forcing a language model's output to follow a grammar or schema, such as JSON subtasks, so the robot can parse it. Phase 3.
- **Imitation learning:** training a policy from demonstrations. The VLAs used here are pretrained this way.
- **Open-vocabulary detection:** detecting objects named in free text rather than from a fixed class list. Stretch goal P4.

## Inference optimization

- **Quantization:** storing weights or activations in fewer bits to save memory and time. This project uses INT8, and 4-bit as NF4 or AWQ. Phase 1.
- **Dynamic vs static activation scales:** dynamic quantization computes an activation's scale at run time, for example per token (W8A8, D-032). Static quantization fixes one scale per tensor ahead of time, from calibration. TensorRT INT8 uses static scales (D-035).
- **Action drift:** how far a variant's commanded end-effector setpoint moves from an FP32 reference's over the 25 executed actions of a chunk, on the same observation and noise. Actions are converted with LIBERO's `OSC_POSE` scaling (0.05 m and 0.5 rad per unit per step). Measured open loop by `vla/action_drift.py` (D-038).
- **Calibration:** running representative inputs through the model to record activation ranges for static quantization. Here: 638 images from LIBERO rollouts with seed 0, separate from the evaluation seeds (D-035).
- **SmoothQuant:** dividing each linear's input channels by s = amax_x^α / amax_w^(1−α), and multiplying the matching weight rows by s. The product is unchanged, but activation outlier channels shrink, so a per-tensor INT8 scale fits them. α = 0.9 for the vision tower (D-035).
- **Explicit quantization (Q/DQ):** marking where tensors are quantized with `QuantizeLinear` / `DequantizeLinear` pairs in the ONNX graph, with their scales. TensorRT then fuses each pair into the neighbouring layer and runs it on INT8 kernels. Used with strongly typed networks (D-017, D-035).
- **FP8 (E4M3):** an 8-bit float with 4 exponent and 3 mantissa bits, supported by Ada tensor cores. Wider range than INT8, but less precision; on the vision tower it stayed near 6% error whatever the scaling (D-035).
- **Custom op (`torch.library.custom_op`):** a function `torch.compile` treats as one opaque operator, with a "fake" version that only returns output shapes. The TensorRT vision engine runs as one, so the compiled graph has no break and its CUDA graph captures the TensorRT launch (D-035).
- **FP16 / BF16:** 16-bit floating-point formats, the usual baseline for GPU inference.
- **ONNX:** a portable model format, used as the export path into TensorRT.
- **TensorRT:** NVIDIA's inference compiler. It turns a model into an optimized engine with fused kernels and tuned precision. Phase 1 and P4. See D-009.
- **TensorRT engine:** the compiled, GPU-specific output of TensorRT. It is tied to the GPU model and TensorRT version.
- **Strongly typed network:** a TensorRT network whose layer precisions follow the declared tensor types instead of being chosen by the builder. Used for all engines; see D-017.
- **TensorRT network API:** building a TensorRT network layer by layer in code (matrix multiply, elementwise, activation) rather than importing ONNX. Used by the Phase 0 smoke test.
- **`torch.compile`:** PyTorch's just-in-time compiler. Dynamo traces Python into graphs and Inductor generates fused GPU kernels for them. Used on the whole SmolVLA inference path in Phase 1 (D-029), and the fallback when TensorRT export fails.
- **Graph break:** a point where dynamo cannot trace the code, for example an operation whose output shape depends on the data such as `nonzero`. The code around it runs eagerly in separate graphs, which costs speed and rules out one CUDA graph for the whole call.
- **Compile mode:** how `torch.compile` trades compile time for speed. `default` fuses kernels; `reduce-overhead` adds CUDA graphs; `max-autotune` also benchmarks kernel variants. Cold compiles take tens of seconds; Inductor caches them on disk.
- **MLX:** Apple's array framework for Apple-silicon unified memory. Used for the VLA port and the VLM planner on the Mac. The SmolVLA port is in [`vla/mlx_smolvla.py`](../vla/mlx_smolvla.py) (D-030).
- **Teacher forcing (parity check):** evaluating two implementations of one denoising step at the same input x_t, taken from a reference trajectory, instead of letting each follow its own trajectory. It isolates per-step implementation error from the flow's sensitivity to small differences. Used by `vla/mlx_parity.py`.
- **Pareto frontier:** the set of configurations where no other configuration is better on every axis at once. Here the axes are task success, latency and VRAM. It is the headline chart of Phase 1.

## Control and planning

- **MPPI (Model Predictive Path Integral control):** a sampling-based controller. Each step it simulates thousands of perturbed action sequences, weights them by cost, and averages them into the next command. Built in CUDA in Phase 2.
- **Rollout:** simulating one candidate action sequence forward through a dynamics model.
- **Batched rollouts:** running thousands of rollouts in parallel, one or more per GPU thread. This is the core of MPPI's GPU speedup.
- **Cost kernel:** the CUDA kernel that scores each rollout, for example by goal distance, collisions, joint limits and smoothness.
- **Sampling prior:** the distribution MPPI samples around. In Phase 3 it is centred on the VLA's action chunk, so the learned policy proposes and the optimizer refines.
- **Forward kinematics:** computing link poses from joint angles. It is needed inside the rollout kernel for a 7-DoF arm.
- **7-DoF arm:** a manipulator with seven joints, such as the Franka Panda used in LIBERO.

## GPU and HPC

- **CUDA kernel:** a function that runs in parallel across many GPU threads.
- **sm_89:** the compute capability of the Ada Lovelace generation, which includes the RTX 4050. All custom kernels target it.
- **Kernel fusion:** merging several kernels into one to avoid round trips through GPU memory.
- **Memory coalescing / SoA layout:** arranging data as a structure of arrays so neighbouring threads read neighbouring addresses.
- **CUDA graphs:** recording a fixed sequence of kernel launches once and replaying it, which removes per-launch CPU overhead. Used through `torch.compile`'s `reduce-overhead` mode in Phase 1 (D-029), and planned for MPPI in Phase 2.
- **CUDA streams:** independent queues of GPU work that can overlap, for example copying data during compute.
- **Pinned memory:** host memory locked in RAM, which allows fast, asynchronous transfers to the GPU.
- **Nsight Systems / Nsight Compute:** NVIDIA profilers for the whole timeline and for individual kernels.
- **Roofline analysis:** comparing a kernel's achieved throughput with the hardware's memory and compute limits to see which one bounds it.
- **VRAM budget:** an explicit allocation of the 6 GB across models, buffers and CUDA context. It is enforced by the P4 scheduler.

## Simulation and robotics middleware

- **MuJoCo:** the physics simulator used for all tasks. Version 3.8.1, pinned for LIBERO. See D-003 and D-019.
- **LIBERO:** a MuJoCo-based suite of language-conditioned manipulation tasks on a simulated Franka arm, used to measure task success. Its four standard suites, each with 10 tasks, are `libero_spatial`, `libero_object`, `libero_goal` and `libero_10` (long-horizon).
- **robosuite:** the robot-simulation framework that LIBERO builds on. Version 1.4.0.
- **hf-libero:** the Hugging Face packaging of LIBERO that lerobot installs. It downloads scene assets on first use. See D-024.
- **lerobot:** Hugging Face's robot-learning library. It provides SmolVLA, the LIBERO integration and `lerobot-eval`. Version 0.7.0, see D-021.
- **`lerobot-eval`:** lerobot's policy-evaluation command. SixGig wraps it rather than reimplementing it. See D-023.
- **Rename map:** a mapping from environment observation names to the names a policy was trained on, such as `observation.images.image` → `observation.images.camera1`.
- **`MUJOCO_GL=egl`:** tells MuJoCo to render offscreen on the GPU through EGL, with no window. Needed for headless evaluation.
- **Seed:** the number that fixes an episode's initial scene and noise. Episode *i* uses seed 1000 + *i*, so runs are comparable.
- **ROS 2:** robot middleware for nodes, topics and services. Version Jazzy, see D-010.
- **RoboStack:** conda-forge packages of ROS 2 that work on Linux and macOS.
- **Composable nodes / intra-process communication:** running several ROS 2 nodes in one process so messages pass by pointer instead of being copied. Used for zero-copy in P4.
- **Zero-copy:** passing data between stages without copying it, ideally keeping it on the GPU throughout.
- **DDS / Zenoh / rmw_zenoh:** ROS 2 transport layers. Zenoh suits links between machines.
- **RMW (ROS middleware) implementation:** the plug-in that carries ROS 2 messages. RoboStack's default is `rmw_fastrtps_cpp` (Fast DDS). It is chosen with `RMW_IMPLEMENTATION`, for example `rmw_zenoh_cpp`.

## Measurement

- **Benchmark harness:** the shared tool in [`bench/`](../bench/) that runs workloads and records the metrics required by D-012. Built in Phase 0. See D-016.
- **Benchmark record:** one JSON file per run in `results/<suite>/`, holding latency statistics and raw samples, GPU telemetry, environment, metrics and task success.
- **Suite:** a named group of records, such as `phase0`. Suites under `tmp/` are scratch runs and are not committed.
- **Warm-up iterations:** calls run before timing starts so caches, clocks and lazy initialization settle. They are never recorded.
- **Host clock vs CUDA events:** two ways to time GPU work. The host clock times one call plus a device synchronize, so it includes launch overhead. CUDA events time on the GPU itself and measure only kernel execution.
- **NVML (NVIDIA Management Library):** the driver API the harness polls for power, temperature, clocks and memory. `nvidia-smi` is built on it.
- **Clock-limit reasons:** NVML flags saying why the GPU is not at full clock. `sw_power_cap` means power-limited, and `sw_thermal` or `hw_thermal` mean temperature-limited.
- **Power cap:** the enforced board power limit, 60 W on this RTX 4050. Heavy GEMMs reach it, so their throughput is limited by power, not by compute units.
- **Power glitch rejection:** dropping NVML power readings above 1.5 times the cap, such as the 590 W readings this laptop sometimes reports.
- **Dirty flag:** whether the git tree had uncommitted source changes when a record was made. Changes under `results/` are ignored.
- **SAXPY:** `y = a·x + y` over a large array. It is memory-bound, so it measures achieved memory bandwidth. Used as the Phase 0 custom-kernel smoke test.
- **Effective bandwidth:** bytes moved by a kernel divided by its time. Compared with the RTX 4050's theoretical 192 GB/s (96-bit bus at 16 Gbps).
- **GEMM / TFLOPS:** general matrix multiply, and trillions of floating-point operations per second (2n³ per n×n GEMM).
- **TF32:** an NVIDIA tensor-core format with FP32 range and reduced mantissa. It roughly doubles FP32 GEMM throughput.
- **Real-time factor:** simulated time divided by wall-clock time. Above 1 means faster than real time.
- **p50 / p95 / p99:** latency percentiles. p99 shows the worst-case behaviour that matters for control.
- **Thermal throttling:** a laptop GPU lowering its clocks when hot, which distorts benchmarks unless recorded.
- **Task success rate:** the fraction of seeded episodes in which the robot completes the task.
- **Paired comparison / McNemar test:** two variants evaluated on the same tasks and seeds are compared episode by episode. Only discordant episodes (solved by one variant and not the other) carry information, and the exact McNemar test asks whether they split evenly. It is more sensitive than comparing two independent 95% intervals. See D-026 and [`scripts/compare_paired.py`](../scripts/compare_paired.py).
- **Fixed cost vs per-step cost:** a linear fit of chunk latency against denoising steps. The fixed part (image encoding and the VLM prefix, once per chunk) does not shrink with fewer steps; the per-step part is the action expert.

## Environment

- **Secure Boot / MOK (Machine Owner Key):** UEFI module signing. With Secure Boot on, the NVIDIA module loads only if its signing key is enrolled. The key is enrolled, but Secure Boot is currently off. Since D-034 the NVIDIA modules are signed by Canonical, so they no longer need the local key. See D-005, D-014 and D-034.
- **DKMS:** rebuilds the NVIDIA kernel module, and re-signs it, when the kernel updates. Used for driver 570; driver 580 uses Ubuntu's prebuilt `linux-modules-nvidia-580` packages instead (D-034).
- **`nvidia-drm.modeset`:** whether the NVIDIA DRM driver does kernel modesetting at boot. Set to 0 on this laptop, because the modesetting start-up of driver 570 deadlocked during boot; the GPU then initialises on first use. See D-034.
- **conda environment `sixgig`:** the isolated Python 3.12 environment for the project, defined in [`env/linux-64.yml`](../env/linux-64.yml). See D-007.
- **conda-forge compilers:** GCC 13 installed inside the environment. Activation points nvcc at it through `NVCC_PREPEND_FLAGS=-ccbin=...`, so the system GCC 11 is not used. See D-008.
- **`conda run -n sixgig`:** runs a command inside the environment without activating a shell. Used by scripts and automation.
- **BLAS / Accelerate / OpenBLAS:** BLAS is the standard linear-algebra library interface that numpy calls. Accelerate is Apple's implementation and OpenBLAS is an open-source one. The Mac environment selects Accelerate with `libblas=*=*accelerate`. See D-033.
- **OpenMP runtime (`libomp`):** the thread-pool library behind OpenMP-parallel code. Loading two copies in one process (torch's and conda's) aborts with "OMP: Error #15". See D-033.
- **`i915` / `xe`:** the two Intel graphics kernel drivers. `i915` is the mature one and drives the laptop's Alder Lake iGPU (PCI ID 46a3). `xe` is the newer one; it loads but binds no device. It was blacklisted from 2026-11-18 to 27 on a wrong diagnosis of the boot freezes (D-015, superseded by D-034).
- **Kernel command-line parameters:** boot options set in `GRUB_CMDLINE_LINUX_DEFAULT`, here `quiet splash nvidia-drm.modeset=0`. See D-034.
- **PRIME on-demand:** the hybrid-graphics mode in which the Intel iGPU drives the display and the NVIDIA GPU runs only the work sent to it, such as CUDA.
