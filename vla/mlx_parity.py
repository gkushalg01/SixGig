"""Check the MLX SmolVLA port against lerobot's PyTorch implementation on identical inputs.

Both backends get the same images, language tokens, state and flow-matching noise, and are
compared with a PyTorch FP32 reference. The MLX error is judged against the error PyTorch
itself makes in the checkpoint's `native` (BF16) mode, stage by stage:

* image_features: vision tower + connector output;
* prefix_k/v<i>: per-layer post-RoPE prefix K/V on valid tokens. Padding rows are excluded:
  their queries are fully masked, implementations fill them differently, and they are masked
  as keys everywhere downstream;
* velocity_s<i>: the expert's velocity at denoising step i, all backends evaluated at the
  same FP32-reference x_t (teacher forcing).

A stage passes if MLX's error is at most `--tolerance` times PyTorch-native's (plus a small
floor). Closed-loop actions are printed for information only: on these random,
out-of-distribution inputs, BF16 trajectories can end up ~10% apart for some seeds even
between lerobot's own BF16 runs on MPS and on CPU, so they do not isolate implementation
error. Task success over the LIBERO protocol is the end-to-end check.

    python -m vla.mlx_parity               # PyTorch on MPS
    python -m vla.mlx_parity --seed 3 --device cpu
"""

from __future__ import annotations

import argparse
import copy
import sys

import numpy as np

from .libero_eval import POLICY_ID, POLICY_REVISION

INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"
PREFIX_LAYERS = (0, 7, 15)


def rel_err(a: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-12))


def _inputs(policy, batch):
    images, img_masks = policy.prepare_images(dict(batch))
    state = policy.prepare_state(batch)
    return images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"], state


def torch_stages(policy, batch, noise, trajectory=None) -> tuple[dict[str, np.ndarray], list]:
    """Stage outputs of a PyTorch policy. Without `trajectory`, follow and return its own."""
    import torch
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    model = policy.model
    vlm = model.vlm_with_expert
    num_steps = policy.config.num_steps
    out = {}
    with torch.inference_mode():
        images, img_masks, lang_tokens, lang_masks, state = _inputs(policy, batch)
        out["image_features"] = torch.cat([vlm.embed_image(img) for img in images], dim=0)
        embs, pad, att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        _, cache = vlm.forward(
            attention_mask=make_att_2d_masks(pad, att),
            position_ids=torch.cumsum(pad, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embs, None],
            use_cache=True,
        )
        valid = pad[0]
        for i in PREFIX_LAYERS:
            out[f"prefix_k{i}"] = cache.layers[i].keys.transpose(1, 2)[:, valid]
            out[f"prefix_v{i}"] = cache.layers[i].values.transpose(1, 2)[:, valid]
        own = trajectory is None
        trajectory = [noise] if own else trajectory
        for step in range(num_steps):
            t = torch.full((noise.shape[0],), 1.0 - step / num_steps, dtype=torch.float32, device=noise.device)
            v = model.denoise_step(pad, cache, trajectory[step], t)
            out[f"velocity_s{step}"] = v
            if own:
                trajectory.append(trajectory[step] - v / num_steps)
        out["actions"] = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise.clone())
    return {k: v.float().cpu().numpy() for k, v in out.items()}, trajectory


def mlx_stages(mlx_model, policy, batch, noise, trajectory) -> dict[str, np.ndarray]:
    import mlx.core as mx
    import torch

    from .mlx_backend import to_mlx_inputs, torch_to_mlx
    from .mlx_smolvla import sinusoidal_time_embedding

    with torch.inference_mode():
        images, img_masks, lang_tokens, lang_masks, state = _inputs(policy, batch)
    inputs = to_mlx_inputs(images, img_masks, lang_tokens, lang_masks, state)
    m, cfg = mlx_model, mlx_model.cfg
    pixels = mx.concatenate(inputs["images"], axis=0).astype(mx.bfloat16)
    out = {"image_features": m.connector(m.vision_model(pixels))}
    ps = m.prefix(**inputs)
    valid = mx.array(_valid_prefix(inputs, ps))
    for i in PREFIX_LAYERS:
        out[f"prefix_k{i}"] = ps.keys[i][:, valid]
        out[f"prefix_v{i}"] = ps.values[i][:, valid]
    num_steps = policy.config.num_steps
    for step in range(num_steps):
        time_emb = sinusoidal_time_embedding(1.0 - step / num_steps, cfg.expert_width, cfg.min_period, cfg.max_period)
        out[f"velocity_s{step}"] = m.velocity(ps, torch_to_mlx(trajectory[step]), mx.array(time_emb))
    out["actions"] = m.sample_actions(**inputs, noise=torch_to_mlx(noise), num_steps=num_steps)
    mx.eval(out)
    return {k: np.array(v.astype(mx.float32)) for k, v in out.items()}


def _valid_prefix(inputs: dict, ps) -> np.ndarray:
    """Indices of non-padding prefix tokens for batch element 0: [images..., language, state]."""
    n_cams = len(inputs["images"])
    lang = inputs["lang_masks"][0]
    tokens_per_img = (ps.keys[0].shape[1] - lang.shape[0] - 1) // n_cams
    pad = np.concatenate([np.repeat(inputs["img_masks"][0], tokens_per_img), lang, [True]])
    return np.flatnonzero(pad)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1.5, help="allowed ratio of MLX to PyTorch-native error")
    args = parser.parse_args(argv)

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from .mlx_backend import load_mlx_policy
    from .precision import PRECISIONS, apply_precision

    config = PreTrainedConfig.from_pretrained(POLICY_ID, revision=POLICY_REVISION)
    config.device = args.device
    native = SmolVLAPolicy.from_pretrained(POLICY_ID, config=config, revision=POLICY_REVISION).to(args.device).eval()
    fp32 = apply_precision(copy.deepcopy(native), PRECISIONS["fp32"])
    mlx_model = load_mlx_policy(native)

    g = torch.Generator().manual_seed(args.seed)
    tok = native.model.vlm_with_expert.processor.tokenizer(
        INSTRUCTION, padding="max_length", max_length=native.config.tokenizer_max_length, truncation=True, return_tensors="pt"
    )
    batch = {
        "observation.images.camera1": torch.rand(1, 3, 256, 256, generator=g),
        "observation.images.camera2": torch.rand(1, 3, 256, 256, generator=g),
        "observation.state": torch.randn(1, 8, generator=g),
        "observation.language.tokens": tok["input_ids"],
        "observation.language.attention_mask": tok["attention_mask"].bool(),
    }
    batch = {k: v.to(args.device) for k, v in batch.items()}
    noise = torch.randn(1, native.config.chunk_size, native.config.max_action_dim, generator=g).to(args.device)

    ref, trajectory = torch_stages(fp32, batch, noise)
    nat, _ = torch_stages(native, batch, noise, trajectory)
    mlx = mlx_stages(mlx_model, native, batch, noise, trajectory)

    print(f"{'stage':<16} {'torch native vs fp32':>21} {'mlx vs fp32':>12} {'mlx vs torch':>13}  (relative L2 error)")
    ok = True
    for name in ref:
        e_nat, e_mlx, e_cross = rel_err(nat[name], ref[name]), rel_err(mlx[name], ref[name]), rel_err(mlx[name], nat[name])
        if name == "actions":
            verdict = "info only (closed loop)"
        else:
            passed = e_mlx <= args.tolerance * e_nat + 1e-4
            ok &= passed
            verdict = "ok" if passed else "FAIL"
        print(f"{name:<16} {e_nat:>21.2e} {e_mlx:>12.2e} {e_cross:>13.2e}  {verdict}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
