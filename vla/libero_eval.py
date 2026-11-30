"""Evaluate a LeRobot VLA on LIBERO and record task success plus inference latency (D-012).

Runs lerobot's own `lerobot-eval` pipeline unchanged (same envs, seeds and processors),
with two hooks on the policy it builds:

* the policy is cast to the requested precision (vla/precision.py);
* with `--quantize w8a8`, the vision tower and VLM linears run in INT8 (vla/quantize.py);
* with `--trt-vision`, the vision tower and connector run as a TensorRT engine (vla/trt_vision.py);
* with `--compile`, the inference path is compiled after those conversions (vla/compile.py);
* with `--backend mlx`, the network runs in MLX on weights converted from that policy
  (vla/mlx_backend.py), while lerobot keeps pre/post-processing on the CPU;
* every action-chunk inference (`_get_action_chunk`) is timed with device syncs on both sides.

After the evaluation, a controlled microbenchmark replays the first real LIBERO
observation through `predict_action_chunk` to get clean latency statistics.

Each run writes two harness records:

    results/<suite>/smolvla_libero_eval_<precision>[_<tag>]-<ts>.json     success + in-loop latency
    results/<suite>/smolvla_chunk_latency_<precision>[_<tag>]-<ts>.json   controlled latency

Policy config fields can be overridden with --policy-override (repeatable). The tag
defaults to the overrides, e.g. `num_steps5`, so each variant gets its own record name.

Examples:

    python -m vla.libero_eval --precision fp32 --episodes 10
    python -m vla.libero_eval --precision native --suites libero_spatial --task-ids 0 --episodes 2 --results-suite tmp/dev
    python -m vla.libero_eval --precision fp16 --latency-only
    python -m vla.libero_eval --precision native --policy-override num_steps=5 --latency-only --results-suite tmp/dev
    python -m vla.libero_eval --backend mlx --precision native --latency-only --results-suite tmp/dev
    python -m vla.libero_eval --precision native --compile reduce-overhead --latency-only --results-suite tmp/dev
    python -m vla.libero_eval --precision native --quantize w8a8 --compile reduce-overhead --latency-only --results-suite tmp/dev
    python -m vla.libero_eval --precision native --trt-vision int8 --compile reduce-overhead --latency-only --results-suite tmp/dev
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Headless rendering and quiet progress bars must be configured before mujoco/tqdm are imported.
os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
os.environ.setdefault("TQDM_DISABLE", "1")

from bench import Benchmark  # noqa: E402
from bench.envinfo import REPO_ROOT  # noqa: E402

from .compile import COMPILE_MODES, apply_compile, compile_stats  # noqa: E402
from .precision import PRECISIONS, apply_precision, describe_model  # noqa: E402
from .quantize import QUANTIZE_SCHEMES, apply_quantize  # noqa: E402
from .trt_vision import TRT_VISION_MODES  # noqa: E402

POLICY_ID = "lerobot/smolvla_libero"
# Pinned for reproducibility (D-021): the Hub commit evaluated in Phase 1.
POLICY_REVISION = "a24f1f3804"
LIBERO_SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
# The first chunk calls include backend warm-up and lazy initialization.
IN_LOOP_WARMUP_CALLS = 3
LATENCY_ONLY_EPISODES = 3


def _clone_batch(batch: dict) -> dict:
    import torch

    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _check_libero_config() -> None:
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    if not (config_dir / "config.yaml").exists():
        raise SystemExit(f"{config_dir / 'config.yaml'} is missing; run: python scripts/setup_libero.py")


def build_argv(args, output_dir: Path) -> list[str]:
    precision = PRECISIONS[args.precision]
    argv = [
        "lerobot-eval",
        f"--policy.path={args.policy}",
        f"--policy.device={args.device}",
        "--policy.use_amp=false",
        "--env.type=libero",
        f"--env.task={args.suites}",
        f"--eval.n_episodes={args.episodes}",
        "--eval.batch_size=1",
        f"--seed={args.seed}",
        f"--tf32={str(precision.tf32).lower()}",
        f"--rename_map={json.dumps(RENAME_MAP)}",
        f"--output_dir={output_dir}",
    ]
    if args.revision:
        argv.insert(2, f"--policy.pretrained_revision={args.revision}")
    # lerobot applies --policy.<field> flags on top of the config loaded from --policy.path.
    argv += [f"--policy.{k}={v}" for k, v in args.policy_overrides.items()]
    if args.task_ids:
        argv.append(f"--env.task_ids=[{args.task_ids}]")
    if args.max_episode_steps:
        argv.append(f"--eval.max_episode_steps={args.max_episode_steps}")
    return argv


def _device_synchronize(torch, accel: str):
    if accel == "mlx":
        import mlx.core as mx

        return mx.synchronize
    return torch.cuda.synchronize if accel == "cuda" else torch.mps.synchronize


def _reset_peak_memory_stats(torch, accel: str) -> None:
    if accel == "cuda":
        torch.cuda.reset_peak_memory_stats()
    elif accel == "mlx":
        import mlx.core as mx

        mx.reset_peak_memory()


def _device_memory_metrics(torch, accel: str) -> dict:
    if accel == "cuda":
        return {
            "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "torch_max_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
    if accel == "mlx":
        import mlx.core as mx

        return {
            "mlx_peak_memory_mib": mx.get_peak_memory() / 2**20,
            "mlx_active_memory_mib": mx.get_active_memory() / 2**20,
        }
    return {
        "torch_mps_current_memory_allocated_mib": torch.mps.current_allocated_memory() / 2**20,
        "torch_mps_driver_memory_allocated_mib": torch.mps.driver_allocated_memory() / 2**20,
    }


MEMORY_MEASUREMENT = {
    "cuda": "CUDA peak allocated/reserved",
    "mps": "MPS current and driver-allocated memory at record time (no peak counter)",
    "mlx": "MLX peak (reset after weight conversion) and active memory; MLX network only, lerobot's CPU-side copy of the policy is not counted",
}


def run(args) -> list[Path]:
    import torch
    import lerobot.scripts.lerobot_eval as le

    if args.accel == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.accel == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")

    synchronize = _device_synchronize(torch, args.accel)
    precision = PRECISIONS[args.precision]
    state: dict = {"record": True, "samples_ms": [], "captured": None, "policy": None}

    original_make_policy = le.make_policy
    original_eval_all = le.eval_policy_all

    def make_policy(*a, **k):
        policy = original_make_policy(*a, **k)
        state["loaded_model"] = describe_model(policy)
        apply_precision(policy, precision)
        if args.quantize:
            state["quantize"] = apply_quantize(policy, args.quantize)
        if args.trt_vision:
            from .trt_vision import apply_trt_vision

            state["trt_vision"] = apply_trt_vision(policy, args.trt_vision)
        if args.compile:
            apply_compile(policy, args.compile)
        state["model"] = describe_model(policy)
        state["policy"] = policy
        if args.backend == "mlx":
            import mlx.core as mx

            from . import mlx_backend

            mlx_model = mlx_backend.load_mlx_policy(policy)
            mlx_backend.install(policy, mlx_model)
            state["mlx_compiled"] = mlx_model.compiled
            # Count resident weights plus inference, not the transient of converting the weights.
            mx.reset_peak_memory()
        inner = policy._get_action_chunk

        def timed_chunk(batch, **kw):
            if state["captured"] is None:
                state["captured"] = _clone_batch(batch)
            if not state["record"]:
                return inner(batch, **kw)
            synchronize()
            t0 = time.perf_counter_ns()
            out = inner(batch, **kw)
            synchronize()
            state["samples_ms"].append((time.perf_counter_ns() - t0) / 1e6)
            return out

        policy._get_action_chunk = timed_chunk
        return policy

    def eval_policy_all(*a, **k):
        k["max_episodes_rendered"] = args.videos
        if args.videos == 0:
            k["videos_dir"] = None
        return original_eval_all(*a, **k)

    le.make_policy = make_policy
    le.eval_policy_all = eval_policy_all

    stamp = time.strftime("%Y%m%dT%H%M%S")
    lerobot_dir = REPO_ROOT / "results" / "tmp" / "lerobot-eval" / f"{args.variant}-{stamp}"
    # lerobot only creates output_dir as a side effect of writing videos.
    lerobot_dir.mkdir(parents=True, exist_ok=True)
    argv = build_argv(args, lerobot_dir)
    params = {
        "policy": args.policy,
        "backend": args.backend,
        "device": args.device,
        "revision": args.revision,
        "precision": precision.name,
        "precision_description": precision.description,
        "suites": args.suites.split(","),
        "task_ids": args.task_ids,
        "episodes_per_task": args.episodes,
        "start_seed": args.seed,
        "batch_size": 1,
        "max_episode_steps": args.max_episode_steps,
        "policy_overrides": args.policy_overrides,
        "quantize": args.quantize,
        "trt_vision": args.trt_vision,
        "compile_mode": args.compile,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "memory_measurement": MEMORY_MEASUREMENT[args.accel],
        "lerobot_argv": argv[1:],
    }
    paths = []

    _reset_peak_memory_stats(torch, args.accel)
    name = f"smolvla_libero_eval_{args.variant}"
    with Benchmark(name, suite=args.results_suite, params=params) as b:
        sys.argv = argv
        le.eval_main()
        info = json.loads((lerobot_dir / "eval_info.json").read_text())
        overall = info["overall"]
        samples = state["samples_ms"]
        if len(samples) <= IN_LOOP_WARMUP_CALLS:
            raise RuntimeError(f"only {len(samples)} chunk inferences ran; increase episodes or steps")
        b.add_samples(samples[IN_LOOP_WARMUP_CALLS:], warmup=IN_LOOP_WARMUP_CALLS, source="host_clock_synced_in_loop")
        cfg = state["policy"].config
        b.metrics.update(
            {
                "success_rate": overall["pc_success"] / 100.0,
                "success_ci95_pct": overall.get("pc_success_ci95"),
                "success_rate_by_suite": {
                    g: v["pc_success"] / 100.0 for g, v in info.get("per_group", {}).items()
                },
                "eval_wall_s": overall.get("eval_s"),
                "eval_s_per_episode": overall.get("eval_ep_s"),
                "chunk_inferences": len(samples),
                "first_chunk_ms": samples[0],
                "chunk_size": cfg.chunk_size,
                "n_action_steps": cfg.n_action_steps,
                "denoise_steps": cfg.num_steps,
                "model_as_loaded": state["loaded_model"],
                "model": state["model"],
                **({"mlx_compiled": state["mlx_compiled"]} if "mlx_compiled" in state else {}),
            }
        )
        synchronize()
        b.metrics.update(_device_memory_metrics(torch, args.accel))
        if args.quantize:
            b.metrics["quantize"] = state["quantize"]
        if args.trt_vision:
            b.metrics["trt_vision"] = state["trt_vision"]
        if args.compile:
            b.metrics["compile"] = compile_stats()
        b.metrics["per_task"] = [
            {
                "suite": t["task_group"],
                "task_id": t["task_id"],
                "successes": sum(map(bool, t["metrics"]["successes"])),
                "episodes": len(t["metrics"]["successes"]),
                # Per-episode outcomes, in seed order, for paired comparisons between variants.
                "episode_successes": [bool(s) for s in t["metrics"]["successes"]],
            }
            for t in info.get("per_task", [])
        ]
        b.set_task_result(overall["n_success"], overall["n_episodes"], seeds=range(args.seed, args.seed + args.episodes))
        b.notes.append(f"lerobot output: {lerobot_dir.relative_to(REPO_ROOT)}")
        if args.latency_only:
            b.notes.append("latency-only run: episodes truncated, success rate is not meaningful")
    paths.append(b.output_path)

    paths.append(microbenchmark(args, state, precision))
    return paths


def microbenchmark(args, state: dict, precision) -> Path:
    import torch

    policy, batch = state["policy"], state["captured"]
    if batch is None:
        raise RuntimeError("no observation was captured during evaluation")
    state["record"] = False
    cfg = policy.config
    params = {
        "policy": args.policy,
        "backend": args.backend,
        "device": args.device,
        "revision": args.revision,
        "precision": precision.name,
        "precision_description": precision.description,
        "batch_size": 1,
        "input": "first LIBERO observation of the evaluation, after lerobot preprocessing",
        "chunk_size": cfg.chunk_size,
        "n_action_steps": cfg.n_action_steps,
        "denoise_steps": cfg.num_steps,
        "policy_overrides": args.policy_overrides,
        "memory_measurement": MEMORY_MEASUREMENT[args.accel],
        "quantize": args.quantize,
        "trt_vision": args.trt_vision,
        "compile_mode": args.compile,
    }
    synchronize = _device_synchronize(torch, args.accel)
    synchronize()
    _reset_peak_memory_stats(torch, args.accel)
    with Benchmark(f"smolvla_chunk_latency_{args.variant}", suite=args.results_suite, params=params) as b:
        def infer():
            # Same grad mode as lerobot's rollout loop.
            with torch.inference_mode():
                return policy.predict_action_chunk(dict(batch))

        samples = b.measure(
            infer,
            warmup=args.latency_warmup,
            iters=args.latency_iters,
            sync=synchronize,
        )
        p50_s = sorted(samples)[len(samples) // 2] / 1e3
        synchronize()
        b.metrics.update(
            {
                "chunks_per_s_p50": 1.0 / p50_s,
                "actions_per_s_p50": cfg.chunk_size / p50_s,
                "model": state["model"],
                **({"mlx_compiled": state["mlx_compiled"]} if "mlx_compiled" in state else {}),
            }
        )
        b.metrics.update(_device_memory_metrics(torch, args.accel))
        if args.quantize:
            b.metrics["quantize"] = state["quantize"]
        if args.trt_vision:
            b.metrics["trt_vision"] = state["trt_vision"]
        if args.compile:
            b.metrics["compile"] = compile_stats()
    return b.output_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--precision", choices=list(PRECISIONS), required=True)
    parser.add_argument("--device", choices=("cuda", "mps"), default="cuda", help="PyTorch backend device")
    parser.add_argument(
        "--backend",
        choices=("torch", "mlx"),
        default="torch",
        help="mlx: run the network in MLX on Apple silicon; lerobot's processing stays on the CPU",
    )
    parser.add_argument("--policy", default=POLICY_ID)
    parser.add_argument("--revision", default=POLICY_REVISION, help="Hub revision; empty string for latest")
    parser.add_argument("--suites", default=LIBERO_SUITES, help="comma-separated LIBERO suites")
    parser.add_argument("--task-ids", default="", help="comma-separated task ids within each suite (default: all)")
    parser.add_argument("--episodes", type=int, default=10, help="episodes per task")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--max-episode-steps", type=int, default=0)
    parser.add_argument("--videos", type=int, default=0, help="number of episodes to save as video")
    parser.add_argument("--latency-only", action="store_true", help="a few short episodes, then the microbenchmark")
    parser.add_argument("--latency-warmup", type=int, default=10)
    parser.add_argument("--latency-iters", type=int, default=100)
    parser.add_argument("--results-suite", default="phase1")
    parser.add_argument(
        "--policy-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a policy config field, e.g. num_steps=5 or n_action_steps=10 (repeatable)",
    )
    parser.add_argument(
        "--compile",
        choices=COMPILE_MODES,
        default=None,
        help="torch.compile the policy's inference path with this mode, after the precision conversion (D-029)",
    )
    parser.add_argument(
        "--quantize",
        choices=QUANTIZE_SCHEMES,
        default=None,
        help="w8a8: INT8 weights and activations for the vision tower and VLM linears, after the precision conversion and before --compile (D-032)",
    )
    parser.add_argument(
        "--trt-vision",
        choices=TRT_VISION_MODES,
        default=None,
        help="run the vision tower and connector as a TensorRT engine: bf16, int8 (SmoothQuant, static scales) or int8-fc2-bf16, before --compile (D-035)",
    )
    parser.add_argument("--tag", default=None, help="record-name suffix (default: built from the overrides, --quantize, --trt-vision and --compile)")
    args = parser.parse_args(argv)
    if args.backend == "mlx":
        args.device, args.accel = "cpu", "mlx"
    else:
        args.accel = args.device
    if args.accel != "cuda" and args.precision == "tf32":
        parser.error("tf32 precision is only available on CUDA")

    args.policy_overrides = {}
    for item in args.policy_override:
        key, sep, value = item.partition("=")
        if not sep or not key:
            parser.error(f"--policy-override expects KEY=VALUE, got {item!r}")
        args.policy_overrides[key.removeprefix("policy.")] = value
    if args.compile and args.accel == "mlx":
        parser.error("--compile applies to the PyTorch backend; the MLX backend compiles its own graph (D-030)")
    if args.quantize and args.accel != "cuda":
        parser.error("--quantize w8a8 uses CUDA INT8 GEMMs (torch._int_mm); it is only available with --device cuda")
    if args.trt_vision and (args.accel != "cuda" or args.precision != "native" or args.quantize):
        parser.error("--trt-vision needs --device cuda and --precision native, without --quantize; the engine replaces the vision tower")
    if args.tag is not None:
        tag = args.tag
    else:
        parts = [f"{k}{v}" for k, v in args.policy_overrides.items()]
        if args.quantize:
            parts.append(args.quantize)
        if args.trt_vision:
            parts.append("trt_vision_" + args.trt_vision.replace("-", "_"))
        if args.compile:
            parts.append("compile_" + args.compile.replace("-", "_"))
        tag = "_".join(parts)
    variant = f"{args.precision}_{tag}" if tag else args.precision
    args.variant = variant if args.accel == "cuda" else f"{args.accel}_{variant}"

    if args.latency_only:
        # A successful episode can end after 2 chunks, so run enough episodes to exceed the in-loop warm-up.
        args.suites, args.task_ids, args.episodes = "libero_spatial", "0", LATENCY_ONLY_EPISODES
        args.max_episode_steps = args.max_episode_steps or 4 * 50
    _check_libero_config()
    for path in run(args):
        rec = json.loads(path.read_text())
        lat = rec["latency_ms"]
        task = rec.get("task") or {}
        extra = f" success={task['success_rate']:.3f} ({task['successes']}/{task['episodes']})" if task else ""
        print(f"{rec['name']}: {rec['status']} p50={lat['p50']:.2f} ms p99={lat['p99']:.2f} ms{extra} -> {path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
