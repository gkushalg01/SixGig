"""Action drift: how far each deployed variant's motor commands move from an FP32 reference (D-038).

Task success over 400 episodes cannot resolve differences of a few points, and closed-loop
trajectories of two BF16 runs diverge on their own (see vla/mlx_parity.py), so drift is
measured open loop, on identical inputs:

* `capture` runs the working configuration (eager) on 1 LIBERO episode per task at seed 2000,
  held out from the INT8 calibration (seed 0) and the evaluation (1000 to 1009), and saves
  every preprocessed observation that reaches `_get_action_chunk`;
* `measure` builds each variant the way `vla.libero_eval` does (precision, W8A8 or TensorRT
  vision, then torch.compile), replays every observation with the same flow-matching noise,
  unnormalizes with lerobot's postprocessor and compares the executed actions (the first
  `n_action_steps` of each chunk) with FP32 eager.

LIBERO drives the arm with robosuite's OSC_POSE controller in delta mode: each action is
clipped to [-1, 1] and scaled to at most 0.05 m and 0.5 rad per step at 20 Hz. The drift of a
chunk is the norm of the summed per-step differences over the executed actions, converted
with that scale: the end-effector setpoint offset the variant has commanded by the time the
chunk is re-planned. The gripper channel is open/close by sign, so flips are counted instead.

PyTorch's own BF16 checkpoint (`native`, eager) is the floor every variant is judged against.
`chunk_rel_error` is D-035's action error: the relative error of the whole 50-action chunk in
the policy's normalized output space.

    python -m vla.action_drift capture --seed 2000 --out build/drift/obs_seed2000.pt
    python -m vla.action_drift measure --obs build/drift/obs_seed2000.pt
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from bench.envinfo import REPO_ROOT

# robosuite controllers/config/osc_pose.json, used by LIBERO's env wrapper (controller="OSC_POSE").
OSC_POS_M_PER_UNIT = 0.05
OSC_ROT_RAD_PER_UNIT = 0.5
WORKING_OVERRIDES = {"num_steps": 3, "n_action_steps": 25}
NOISE_SEED = 0


@dataclass(frozen=True)
class Variant:
    name: str
    precision: str = "native"
    quantize: Optional[str] = None
    trt_vision: Optional[str] = None
    compile: Optional[str] = None


REFERENCE = Variant("fp32", precision="fp32")
VARIANTS = (
    Variant("native"),
    Variant("native_compile", compile="reduce-overhead"),
    Variant("w8a8_compile", quantize="w8a8", compile="reduce-overhead"),
    Variant("trt_vision_bf16_compile", trt_vision="bf16", compile="reduce-overhead"),
    Variant("trt_vision_int8_compile", trt_vision="int8", compile="reduce-overhead"),
    Variant("trt_vision_int8_fc2_bf16_compile", trt_vision="int8-fc2-bf16", compile="reduce-overhead"),
)


def drift_metrics(actions: np.ndarray, ref: np.ndarray, n_exec: int) -> dict:
    """Compare executed actions [n_obs, chunk, 7] in env units against the reference."""
    a, r = actions[:, :n_exec].astype(np.float64), ref[:, :n_exec].astype(np.float64)
    rel = np.linalg.norm((a - r).reshape(len(a), -1), axis=1) / np.maximum(np.linalg.norm(r.reshape(len(r), -1), axis=1), 1e-12)
    d = np.clip(a, -1, 1) - np.clip(r, -1, 1)
    pos_mm = np.linalg.norm(d[:, :, :3].sum(1), axis=1) * OSC_POS_M_PER_UNIT * 1e3
    rot_deg = np.degrees(np.linalg.norm(d[:, :, 3:6].sum(1), axis=1) * OSC_ROT_RAD_PER_UNIT)
    step_pos_mm = np.linalg.norm(d[:, :, :3], axis=2) * OSC_POS_M_PER_UNIT * 1e3
    flips = np.sign(a[:, :, 6]) != np.sign(r[:, :, 6])

    def stats(x: np.ndarray) -> dict:
        return {"mean": float(x.mean()), "p50": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(x.max())}

    return {
        "action_rel_error": stats(rel),
        "chunk_pos_drift_mm": stats(pos_mm),
        "chunk_rot_drift_deg": stats(rot_deg),
        "step_pos_error_mm": stats(step_pos_mm.reshape(-1)),
        "gripper_flip_pct": float(flips.mean() * 100),
        "chunks_with_gripper_flip_pct": float(flips.any(1).mean() * 100),
    }


# ---------------------------------------------------------------- capture


def _to_storable(v):
    import torch

    if not isinstance(v, torch.Tensor):
        return v
    v = v.detach().cpu()
    if v.is_floating_point() and v.numel() > 10_000:
        # Camera frames arrive as uint8 / 255; store them losslessly as uint8.
        q = torch.round(v.float() * 255)
        if torch.equal(q / 255, v.float()):
            return {"uint8_over_255": q.to(torch.uint8), "dtype": str(v.dtype)}
    return v.clone()


def _from_storable(v, device):
    import torch

    if isinstance(v, dict) and "uint8_over_255" in v:
        return (v["uint8_over_255"].float() / 255).to(device, getattr(torch, v["dtype"].removeprefix("torch.")))
    return v.to(device) if isinstance(v, torch.Tensor) else v


def capture(seed: int, out: Path) -> None:
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from . import libero_eval

    obs, state = [], {"on": True}
    original = SmolVLAPolicy._get_action_chunk
    original_micro = libero_eval.microbenchmark

    def get_action_chunk(self, batch, **kw):
        if state["on"]:
            obs.append({k: _to_storable(v) for k, v in batch.items()})
        return original(self, batch, **kw)

    def microbenchmark(*a, **k):
        state["on"] = False
        return original_micro(*a, **k)

    SmolVLAPolicy._get_action_chunk = get_action_chunk
    libero_eval.microbenchmark = microbenchmark
    try:
        libero_eval.main([
            "--precision", "native",
            *[x for k, v in WORKING_OVERRIDES.items() for x in ("--policy-override", f"{k}={v}")],
            "--episodes", "1", "--seed", str(seed), "--results-suite", f"tmp/drift-capture-seed{seed}",
            "--latency-warmup", "1", "--latency-iters", "5",
        ])
    finally:
        SmolVLAPolicy._get_action_chunk = original
        libero_eval.microbenchmark = original_micro
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"seed": seed, "observations": obs}, out)
    print(f"captured {len(obs)} observations -> {out}")


# ---------------------------------------------------------------- measure


def _build(variant: Variant):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from .compile import apply_compile
    from .libero_eval import POLICY_ID, POLICY_REVISION
    from .precision import PRECISIONS, apply_precision
    from .quantize import apply_quantize

    policy = SmolVLAPolicy.from_pretrained(POLICY_ID, revision=POLICY_REVISION).to("cuda").eval()
    for k, v in WORKING_OVERRIDES.items():
        setattr(policy.config, k, v)
    precision = PRECISIONS[variant.precision]
    torch.backends.cuda.matmul.allow_tf32 = precision.tf32
    torch.backends.cudnn.allow_tf32 = precision.tf32
    apply_precision(policy, precision)
    info = {}
    if variant.quantize:
        info["quantize"] = apply_quantize(policy, variant.quantize)
    if variant.trt_vision:
        from .trt_vision import apply_trt_vision

        info["trt_vision"] = apply_trt_vision(policy, variant.trt_vision)
    if variant.compile:
        apply_compile(policy, variant.compile)
    policy.reset()
    return policy, info


def _replay(variant: Variant, observations: list, noises: list, postprocess) -> tuple[np.ndarray, np.ndarray, dict]:
    import torch

    policy, info = _build(variant)
    raw, out = [], []
    with torch.inference_mode():
        for batch, noise in zip(observations, noises):
            batch = {k: _from_storable(v, "cuda") for k, v in batch.items()}
            # reduce-overhead replays a CUDA graph whose output buffer the next call overwrites.
            chunk = policy.predict_action_chunk(batch, noise=noise.cuda()).clone()[0].float()
            raw.append(chunk.cpu().numpy())
            out.append(postprocess(chunk).float().cpu().numpy())
    del policy
    gc.collect()
    torch._dynamo.reset()
    torch.cuda.empty_cache()
    return np.stack(raw), np.stack(out), info


def chunk_rel_error(raw: np.ndarray, raw_ref: np.ndarray) -> float:
    d = np.linalg.norm((raw - raw_ref).reshape(len(raw), -1), axis=1)
    return float((d / np.maximum(np.linalg.norm(raw_ref.reshape(len(raw), -1), axis=1), 1e-12)).mean())


def measure(obs_path: Path, suite: str, limit: int) -> Path:
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    from bench import Benchmark

    from .libero_eval import POLICY_ID, POLICY_REVISION
    from .trt_vision import _ENGINES

    data = torch.load(obs_path, weights_only=False)
    observations = data["observations"][:limit] if limit else data["observations"]
    cfg = SmolVLAConfig.from_pretrained(POLICY_ID, revision=POLICY_REVISION)
    gen = torch.Generator().manual_seed(NOISE_SEED)
    noises = [torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=gen) for _ in observations]
    _, post = make_pre_post_processors(cfg, pretrained_path=POLICY_ID, pretrained_revision=POLICY_REVISION)

    params = {
        "policy": POLICY_ID,
        "revision": POLICY_REVISION,
        "observations": obs_path.name,
        "capture_seed": data["seed"],
        "n_observations": len(observations),
        "policy_overrides": WORKING_OVERRIDES,
        "n_executed_actions": WORKING_OVERRIDES["n_action_steps"],
        "noise_seed": NOISE_SEED,
        "reference": REFERENCE.__dict__,
        "osc_pose_scale": {"pos_m_per_unit": OSC_POS_M_PER_UNIT, "rot_rad_per_unit": OSC_ROT_RAD_PER_UNIT},
    }
    n_exec = WORKING_OVERRIDES["n_action_steps"]
    with Benchmark("smolvla_action_drift", suite=suite, params=params, monitor_gpu=False) as b:
        raw_ref, ref, _ = _replay(REFERENCE, observations, noises, post)
        b.metrics["reference_action_abs_mean"] = float(np.abs(ref[:, :n_exec]).mean())
        b.metrics["variants"] = {}
        for v in VARIANTS:
            raw, actions, info = _replay(v, observations, noises, post)
            _ENGINES.clear()
            m = drift_metrics(actions, ref, n_exec)
            m["chunk_rel_error"] = chunk_rel_error(raw, raw_ref)
            m["config"] = v.__dict__
            if "trt_vision" in info:
                m["trt_engine"] = info["trt_vision"]["engine"]
            b.metrics["variants"][v.name] = m
            print(f"{v.name:34s} chunk {m['chunk_rel_error']:.4f}  exec {m['action_rel_error']['mean']:.4f}  pos drift mean {m['chunk_pos_drift_mm']['mean']:.2f} mm"
                  f" p95 {m['chunk_pos_drift_mm']['p95']:.2f} mm  rot {m['chunk_rot_drift_deg']['mean']:.2f} deg"
                  f"  gripper flips {m['gripper_flip_pct']:.2f}%", flush=True)
    print(f"-> {b.output_path.relative_to(REPO_ROOT)}")
    return b.output_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture", help="record preprocessed LIBERO observations (1 episode per task)")
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("measure", help="replay the observations through every variant and compare with FP32")
    p.add_argument("--obs", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="use only the first N observations (0: all)")
    p.add_argument("--results-suite", default="phase1")
    args = parser.parse_args(argv)
    if args.cmd == "capture":
        capture(args.seed, args.out)
    else:
        print(json.dumps({"variants": [v.name for v in VARIANTS], "reference": REFERENCE.name}))
        measure(args.obs, args.results_suite, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
