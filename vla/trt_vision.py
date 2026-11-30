"""TensorRT engine for the SmolVLA vision tower and connector, in BF16 or INT8 (D-035).

The vision tower runs two 1,024-patch images per chunk and is the largest stage of the
compiled chunk. In BF16 it already runs at about the tensor-core roofline, so TensorRT
only helps through INT8 tensor cores:

* the tower is exported to ONNX (legacy TorchScript exporter, eager attention) and every
  linear's MatMul gets explicit Q/DQ nodes: INT8 weights per output channel, and INT8
  activations per tensor with static scales from calibration on LIBERO images;
* SmoothQuant moves activation outliers into the weights: each linear's input is divided
  per channel by s = amax_x^alpha / amax_w^(1 - alpha) and its weight rows multiplied by s.
  The division is an explicit Mul that TensorRT fuses into the preceding LayerNorm or GELU;
* the network is strongly typed (D-017); TensorRT picks INT8 kernels from the Q/DQ pairs.

At run time the engine is a torch custom op, so `torch.compile` (D-029) keeps one graph
and captures the TensorRT launch in its CUDA graph.

    python -m vla.trt_vision capture --seed 0 --out build/trt/images_seed0.pt
    python -m vla.trt_vision calibrate --images build/trt/images_seed0.pt
    python -m vla.trt_vision check --mode int8 --images build/trt/images_seed2000.pt
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import torch
from torch import nn

from bench.envinfo import REPO_ROOT

TRT_VISION_MODES = ("bf16", "int8", "int8-fc2-bf16")
# Linears kept in BF16 per mode, matched as substrings of the module name.
_KEEP_BF16 = {"bf16": None, "int8": (), "int8-fc2-bf16": ("mlp.fc2",)}
SMOOTH_ALPHA = 0.9
CALIBRATION_PATH = REPO_ROOT / "results" / "phase1" / "calibration" / "smolvla_vision_act_amax_seed0.json"
ENGINE_DIR = REPO_ROOT / "build" / "trt"
QMAX = 127.0


class VisionExport(nn.Module):
    """SmolVLA's `embed_image` for a 512x512 image with lerobot's all-ones patch mask.

    With that mask, transformers' bucketized position ids are arange(num_patches), which
    the legacy ONNX exporter can trace. The output is bit-identical to `embed_image`.
    """

    def __init__(self, vlm):
        super().__init__()
        self.vm, self.conn = vlm.vision_model, vlm.connector
        n = self.vm.embeddings.num_patches
        self.register_buffer("pos", torch.arange(n, device=self.vm.embeddings.position_embedding.weight.device)[None], persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        e = self.vm.embeddings
        h = e.patch_embedding(pixel_values).flatten(2).transpose(1, 2) + e.position_embedding(self.pos)
        h = self.vm.encoder(inputs_embeds=h, attention_mask=None).last_hidden_state
        return self.conn(self.vm.post_layernorm(h))


def set_attention(vision_model, impl: str) -> str:
    """Switch the SigLIP attention implementation; the legacy exporter cannot export BF16 SDPA."""
    previous = vision_model.config._attn_implementation
    vision_model.config._attn_implementation = impl
    for layer in vision_model.encoder.layers:
        layer.self_attn.config._attn_implementation = impl
    return previous


def export_onnx(vlm, example: torch.Tensor) -> bytes:
    previous = set_attention(vlm.vision_model, "eager")
    try:
        buf = io.BytesIO()
        with torch.no_grad():
            torch.onnx.export(
                VisionExport(vlm).eval(), (example,), buf, input_names=["pixel_values"],
                output_names=["image_features"], opset_version=18, dynamo=False,
            )
        return buf.getvalue()
    finally:
        set_attention(vlm.vision_model, previous)


# ---------------------------------------------------------------- calibration and Q/DQ


def collect_amax(vlm, images: torch.Tensor, batch: int = 8) -> dict[str, torch.Tensor]:
    """Per-input-channel |x| maxima at every linear of an FP32 copy of the tower."""
    model = VisionExport(copy.deepcopy(vlm).float()).eval()
    set_attention(model.vm, "eager")
    amax: dict[str, torch.Tensor] = {}

    def hook(name):
        def fn(mod, inp, out):
            a = inp[0].detach().float().reshape(-1, mod.in_features).abs().amax(0)
            amax[name] = a if name not in amax else torch.maximum(amax[name], a)
        return fn

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            mod.register_forward_hook(hook(name))
    device = next(model.parameters()).device
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            model(images[i:i + batch].to(device, torch.float32))
    return {k: v.cpu() for k, v in amax.items()}


def _onnx_module_name(node_name: str, keys) -> str:
    # "/encoder/layers.0/mlp/fc1/MatMul" -> "vm.encoder.layers.0.mlp.fc1"; top-level scopes may lose their prefix.
    path = node_name.strip("/").rsplit("/", 1)[0].replace("/", ".")
    for key in (path, "vm." + path, "conn." + path):
        if key in keys:
            return key
    raise KeyError(f"no calibration entry for ONNX node {node_name!r}")


def _tensor_to_torch(init) -> torch.Tensor:
    from onnx import TensorProto, numpy_helper

    if init.data_type == TensorProto.BFLOAT16:
        return torch.frombuffer(bytearray(init.raw_data), dtype=torch.bfloat16).view(*init.dims).float()
    return torch.from_numpy(numpy_helper.to_array(init).copy()).float()


def _torch_to_tensor(name: str, t: torch.Tensor, onnx_dtype):
    from onnx import helper

    t = t.contiguous().cpu()
    data = t.view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes()
    return helper.make_tensor(name, onnx_dtype, list(t.shape), data, raw=True)


def smoothing_scales(act_amax: torch.Tensor, weight_t: torch.Tensor, alpha: float) -> torch.Tensor:
    """SmoothQuant per-input-channel scales; weight_t is the ONNX MatMul weight [in, out]."""
    w_amax = weight_t.abs().amax(1)
    return (act_amax.clamp(min=1e-5) ** alpha / w_amax.clamp(min=1e-5) ** (1 - alpha)).clamp(min=1e-5)


def quantize_onnx(model, amax: dict[str, torch.Tensor], alpha: float, keep: tuple[str, ...]) -> dict:
    """Insert SmoothQuant + INT8 Q/DQ before every weight MatMul not matched by `keep`, in place."""
    from onnx import TensorProto, helper

    g = model.graph
    inits = {i.name: i for i in g.initializer}
    nodes, stats = [], {"int8_linears": 0, "bf16_linears": 0}
    for node in g.node:
        if node.op_type != "MatMul" or node.input[1] not in inits:
            nodes.append(node)
            continue
        key = _onnx_module_name(node.name, amax)
        if any(k in key for k in keep):
            stats["bf16_linears"] += 1
            nodes.append(node)
            continue
        w_init = inits[node.input[1]]
        float_type = w_init.data_type
        float_dtype = torch.bfloat16 if float_type == TensorProto.BFLOAT16 else torch.float32
        w = _tensor_to_torch(w_init)  # [in, out]
        s = smoothing_scales(amax[key], w, alpha)
        ws = w * s[:, None]
        w_scale = ws.abs().amax(0).clamp(min=1e-8) / QMAX
        wq = torch.round(ws / w_scale).clamp(-QMAX, QMAX).to(torch.int8)
        a_scale = (amax[key] / s).max().clamp(min=1e-8) / QMAX
        base = node.name.strip("/").replace("/", "_")
        g.initializer.extend([
            _torch_to_tensor(base + "_inv_smooth", (1.0 / s).to(float_dtype), float_type),
            _torch_to_tensor(base + "_wq", wq, TensorProto.INT8),
            _torch_to_tensor(base + "_w_scale", w_scale.to(float_dtype), float_type),
            _torch_to_tensor(base + "_a_scale", a_scale.to(float_dtype), float_type),
            _torch_to_tensor(base + "_zero", torch.zeros((), dtype=torch.int8), TensorProto.INT8),
        ])
        nodes += [
            helper.make_node("DequantizeLinear", [base + "_wq", base + "_w_scale"], [base + "_w"], name=base + "_wDQ", axis=1),
            helper.make_node("Mul", [node.input[0], base + "_inv_smooth"], [base + "_xs"], name=base + "_smooth"),
            helper.make_node("QuantizeLinear", [base + "_xs", base + "_a_scale", base + "_zero"], [base + "_xq"], name=base + "_aQ"),
            helper.make_node("DequantizeLinear", [base + "_xq", base + "_a_scale"], [base + "_x"], name=base + "_aDQ"),
        ]
        node.input[0], node.input[1] = base + "_x", base + "_w"
        nodes.append(node)
        stats["int8_linears"] += 1
    del g.node[:]
    g.node.extend(nodes)
    used = {i for n in g.node for i in n.input}
    kept = [i for i in g.initializer if i.name in used]
    del g.initializer[:]
    g.initializer.extend(kept)
    # INT8 Q/DQ on BF16 tensors needs opset 19; the exported ops have the same semantics there.
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            opset.version = max(opset.version, 19)
    return stats


def load_calibration(path: Path = CALIBRATION_PATH) -> tuple[dict[str, torch.Tensor], dict]:
    data = json.loads(path.read_text())
    return {k: torch.tensor(v) for k, v in data["act_amax"].items()}, data["meta"]


# ---------------------------------------------------------------- engine


def build_engine(onnx_bytes: bytes) -> bytes:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_bytes):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    return bytes(plan)


class TrtVision:
    """Runs the engine on torch's current stream, one image at a time (static batch 1)."""

    def __init__(self, plan: bytes):
        import tensorrt as trt

        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        self.context = self.engine.create_execution_context()
        self.out_shape = tuple(self.engine.get_tensor_shape("image_features"))[1:]
        self.engine_bytes = len(plan)
        self.activation_bytes = self.engine.device_memory_size_v2

    def __call__(self, pixel_values: torch.Tensor) -> torch.Tensor:
        x = pixel_values.to(torch.bfloat16).contiguous()
        out = torch.empty((x.shape[0], *self.out_shape), device=x.device, dtype=torch.bfloat16)
        stream = torch.cuda.current_stream().cuda_stream
        for i in range(x.shape[0]):
            self.context.set_tensor_address("pixel_values", x[i].data_ptr())
            self.context.set_tensor_address("image_features", out[i].data_ptr())
            if not self.context.execute_async_v3(stream):
                raise RuntimeError("TensorRT enqueue failed")
        return out


_ENGINES: list[TrtVision] = []


@torch.library.custom_op("sixgig::trt_vision", mutates_args=())
def trt_vision_op(pixel_values: torch.Tensor, handle: int) -> torch.Tensor:
    return _ENGINES[handle](pixel_values)


@trt_vision_op.register_fake
def _(pixel_values: torch.Tensor, handle: int) -> torch.Tensor:
    return pixel_values.new_empty((pixel_values.shape[0], *_ENGINES[handle].out_shape), dtype=torch.bfloat16)


def engine_for(vlm, mode: str, calibration: Path = CALIBRATION_PATH) -> tuple[TrtVision, dict]:
    """Export, quantize and build (or load the cached engine for) the vision tower + connector."""
    import onnx
    import tensorrt as trt

    if mode not in TRT_VISION_MODES:
        raise ValueError(f"unknown TensorRT vision mode {mode!r}; choose from {TRT_VISION_MODES}")
    device = vlm.vision_model.embeddings.patch_embedding.weight.device
    size = vlm.vision_model.config.image_size
    example = torch.zeros(1, 3, size, size, device=device, dtype=torch.bfloat16)
    model = onnx.load_from_string(export_onnx(vlm, example))
    info = {"mode": mode, "smooth_alpha": None, "calibration": None}
    if _KEEP_BF16[mode] is not None:
        amax, meta = load_calibration(calibration)
        info.update(smooth_alpha=SMOOTH_ALPHA, calibration=str(calibration.relative_to(REPO_ROOT)), calibration_meta=meta)
        info.update(quantize_onnx(model, amax, SMOOTH_ALPHA, _KEEP_BF16[mode]))
    onnx_bytes = model.SerializeToString()
    key = hashlib.sha256(onnx_bytes + trt.__version__.encode() + torch.cuda.get_device_name(device).encode()).hexdigest()[:16]
    path = ENGINE_DIR / f"smolvla_vision_{mode}_{key}.engine"
    if path.exists():
        plan, info["build_s"] = path.read_bytes(), None
    else:
        t0 = time.perf_counter()
        plan = build_engine(onnx_bytes)
        info["build_s"] = time.perf_counter() - t0
        ENGINE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(plan)
    engine = TrtVision(plan)
    info.update(engine=str(path.relative_to(REPO_ROOT)), engine_mib=engine.engine_bytes / 2**20,
                activation_mib=engine.activation_bytes / 2**20, tensorrt=trt.__version__)
    return engine, info


def apply_trt_vision(policy, mode: str) -> dict:
    """Replace `embed_image` with the TensorRT engine and move the PyTorch tower off the GPU."""
    wm = policy.model.vlm_with_expert
    vlm = wm.get_vlm_model()
    engine, info = engine_for(vlm, mode)
    _ENGINES.append(engine)
    handle = len(_ENGINES) - 1

    def embed_image(image: torch.Tensor) -> torch.Tensor:
        return torch.ops.sixgig.trt_vision(image, handle)

    wm.embed_image = embed_image
    vlm.vision_model.to("cpu")
    vlm.connector.to("cpu")
    torch.cuda.empty_cache()
    return info


# ---------------------------------------------------------------- CLI


def _load_policy():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from .libero_eval import POLICY_ID, POLICY_REVISION

    return SmolVLAPolicy.from_pretrained(POLICY_ID, revision=POLICY_REVISION).to("cuda").eval()


def capture(seed: int, out: Path) -> None:
    """Record every image that reaches the vision tower during LIBERO rollouts (1 episode per task)."""
    from lerobot.policies.smolvla import smolvlm_with_expert as swe

    from . import libero_eval

    images, state = [], {"on": True}
    original = swe.SmolVLMWithExpertModel.embed_image

    def embed_image(self, image):
        if state["on"]:
            images.append(image.detach().to("cpu", torch.bfloat16).clone())
        return original(self, image)

    original_micro = libero_eval.microbenchmark

    def microbenchmark(*a, **k):
        state["on"] = False
        return original_micro(*a, **k)

    swe.SmolVLMWithExpertModel.embed_image = embed_image
    libero_eval.microbenchmark = microbenchmark
    try:
        libero_eval.main([
            "--precision", "native", "--policy-override", "num_steps=3", "--policy-override", "n_action_steps=25",
            "--episodes", "1", "--seed", str(seed), "--results-suite", f"tmp/trt-capture-seed{seed}",
            "--latency-warmup", "1", "--latency-iters", "5",
        ])
    finally:
        swe.SmolVLMWithExpertModel.embed_image = original
        libero_eval.microbenchmark = original_micro
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.cat(images), out)
    print(f"captured {len(images)} images -> {out}")


def calibrate(images_path: Path, out: Path) -> None:
    from bench.envinfo import git_info

    images = torch.load(images_path)
    policy = _load_policy()
    amax = collect_amax(policy.model.vlm_with_expert.get_vlm_model(), images)
    meta = {
        "images": len(images),
        "source": f"{images_path.name}: `python -m vla.trt_vision capture`, 1 episode per task over the 4 LIBERO suites, working configuration (num_steps=3, n_action_steps=25, eager)",
        "statistic": "per-input-channel max |x| at every nn.Linear of an FP32 copy of the vision tower and connector",
        "git": git_info(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "act_amax": {k: [float(f"{x:.6g}") for x in v.tolist()] for k, v in amax.items()}}))
    print(f"calibrated {len(amax)} linears on {len(images)} images -> {out.relative_to(REPO_ROOT)}")


def check(mode: str, images_path: Path, suite: str, n_images: int) -> Path:
    """Error against an FP32 reference and per-image latency, against compiled PyTorch BF16; one harness record."""
    from bench import Benchmark

    from .compile import remove_graph_breaks

    images = torch.load(images_path)
    images = images[torch.randperm(len(images), generator=torch.Generator().manual_seed(0))[:n_images]]
    policy = _load_policy()
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    ref_model = VisionExport(copy.deepcopy(vlm).float()).eval()
    set_attention(ref_model.vm, "eager")
    remove_graph_breaks()
    torch_model = VisionExport(vlm).eval()
    compiled = torch.compile(torch_model, mode="reduce-overhead")
    engine, info = engine_for(vlm, mode)

    def rel_errors(fn):
        errs = []
        with torch.inference_mode():
            for i in range(len(images)):
                x = images[i:i + 1].cuda()
                ref = ref_model(x.float()).float()
                out = fn(x).float()
                errs.append(((out - ref).norm() / ref.norm()).item())
        return sum(errs) / len(errs)

    def cuda_event_ms(fn, x, warmup=20, iters=200):
        with torch.inference_mode():
            for _ in range(warmup):
                fn(x)
            torch.cuda.synchronize()
            out = []
            for _ in range(iters):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                fn(x)
                e.record()
                e.synchronize()
                out.append(s.elapsed_time(e))
        return out

    params = {"mode": mode, "images": str(images_path.name), "n_images": len(images), "batch_size": 1}
    with Benchmark(f"smolvla_vision_trt_{mode.replace('-', '_')}", suite=suite, params=params) as b:
        torch_ms = sorted(cuda_event_ms(compiled, images[:1].cuda()))
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            samples = cuda_event_ms(engine, images[:1].cuda())
        b.add_samples(samples, warmup=20, source="cuda_events")
        b.metrics.update({
            "trt_vision": info,
            "rel_error_vs_fp32": {"tensorrt": rel_errors(engine), "torch_bf16": rel_errors(torch_model)},
            "torch_compiled_reduce_overhead_p50_ms": torch_ms[len(torch_ms) // 2],
        })
    p50 = sorted(samples)[len(samples) // 2]
    print(json.dumps({k: b.metrics[k] for k in ("rel_error_vs_fp32", "torch_compiled_reduce_overhead_p50_ms")}, indent=1),
          f"\ntensorrt p50 {p50:.2f} ms -> {b.output_path.relative_to(REPO_ROOT)}")
    return b.output_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture", help="record vision-tower inputs from LIBERO rollouts")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("calibrate", help="write per-channel activation maxima for the INT8 engine")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, default=CALIBRATION_PATH)
    p = sub.add_parser("check", help="error vs FP32 and latency vs compiled PyTorch, as a harness record")
    p.add_argument("--mode", choices=TRT_VISION_MODES, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--n-images", type=int, default=64)
    p.add_argument("--results-suite", default="phase1")
    args = parser.parse_args(argv)
    if args.cmd == "capture":
        capture(args.seed, args.out)
    elif args.cmd == "calibrate":
        calibrate(args.images, args.out)
    else:
        check(args.mode, args.images, args.results_suite, args.n_images)
    return 0


if __name__ == "__main__":
    sys.exit(main())
