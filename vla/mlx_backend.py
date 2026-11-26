"""Run a lerobot SmolVLA policy's network in MLX (`vla/libero_eval.py --backend mlx`).

lerobot keeps everything around the network: observation processors, image resizing and
padding (`prepare_images`), tokenization, the flow-matching noise (same torch RNG stream as
a PyTorch run) and action post-processing. Only `VLAFlowMatching.sample_actions` is
replaced, by `SmolVLAMLX.sample_actions` on weights converted from the loaded policy, so
any `--precision` mode applied to the policy carries over to MLX.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import torch

from .mlx_smolvla import SmolVLAMLX, SmolVLAMLXConfig

_TORCH_TO_MLX = {torch.float32: mx.float32, torch.float16: mx.float16, torch.bfloat16: mx.bfloat16}


def torch_to_mlx(t: torch.Tensor) -> mx.array:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        # NumPy has no bfloat16: move the raw bits and reinterpret them.
        return mx.array(t.view(torch.uint16).numpy()).view(mx.bfloat16)
    if t.dtype in _TORCH_TO_MLX:
        return mx.array(t.numpy()).astype(_TORCH_TO_MLX[t.dtype])
    return mx.array(t.numpy())


def load_mlx_policy(policy, compile: bool = True) -> SmolVLAMLX:
    """Build the MLX network from a lerobot SmolVLAPolicy's current parameters.

    `compile` fuses kernels with mx.compile; outputs are bit-identical either way.
    """
    model = SmolVLAMLX(SmolVLAMLXConfig.from_policy_config(policy.config))
    weights = [
        (key, torch_to_mlx(value))
        for name, value in policy.state_dict().items()
        if (key := SmolVLAMLX.checkpoint_key(name)) is not None
    ]
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    return model.compile() if compile else model


def to_mlx_inputs(images, img_masks, lang_tokens, lang_masks, state) -> dict:
    """Convert the arguments of VLAFlowMatching.sample_actions to SmolVLAMLX.prefix's."""
    return {
        "images": [torch_to_mlx(img.float()) for img in images],
        "img_masks": np.stack([m.detach().cpu().numpy().astype(bool) for m in img_masks], axis=1),
        "lang_tokens": torch_to_mlx(lang_tokens),
        "lang_masks": lang_masks.detach().cpu().numpy().astype(bool),
        "state": torch_to_mlx(state.float()),
    }


def install(policy, mlx_model: SmolVLAMLX) -> None:
    """Route the policy's action sampling through MLX."""
    flow = policy.model

    def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kwargs):
        if kwargs.get("inference_delay") is not None or kwargs.get("prev_chunk_left_over") is not None:
            raise NotImplementedError("real-time chunking is not ported to MLX")
        if noise is None:
            shape = (state.shape[0], flow.config.chunk_size, flow.config.max_action_dim)
            noise = flow.sample_noise(shape, state.device)
        actions = mlx_model.sample_actions(
            **to_mlx_inputs(images, img_masks, lang_tokens, lang_masks, state),
            noise=torch_to_mlx(noise.float()),
            num_steps=flow.config.num_steps,
        )
        return torch.from_numpy(np.array(actions)).to(state.device)

    flow.sample_actions = sample_actions
