"""torch.compile for SmolVLA inference (D-029).

lerobot's own `compile_model` option compiles inside the model constructor, before the
wrapper converts precision (and, later, quantizes). This module compiles the policy's
`sample_actions` after those hooks instead, and removes the one graph break in the
SmolVLM vision embeddings.
"""

from __future__ import annotations

from collections import Counter

import torch

COMPILE_MODES = ("default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")


def _vision_embeddings_forward(self, pixel_values: torch.FloatTensor, patch_attention_mask: torch.BoolTensor) -> torch.Tensor:
    # Same as transformers' SmolVLMVisionEmbeddings.forward, except for the last position_ids
    # assignment: boolean-mask indexing calls nonzero, whose data-dependent output shape makes
    # dynamo fall back to eager for the whole function. torch.where gives the same result.
    batch_size, _, max_im_h, max_im_w = pixel_values.shape

    patch_embeds = self.patch_embedding(pixel_values)
    embeddings = patch_embeds.flatten(2).transpose(1, 2)

    boundaries = torch.arange(
        1 / self.num_patches_per_side, 1.0, 1 / self.num_patches_per_side, device=pixel_values.device
    )

    nb_patches_h = patch_attention_mask[:, :, 0].sum(dim=1)
    nb_patches_w = patch_attention_mask[:, 0, :].sum(dim=1)
    step_h = 1.0 / nb_patches_h
    step_w = 1.0 / nb_patches_w

    h_indices = torch.arange(patch_attention_mask.size(1), device=pixel_values.device, dtype=torch.float32)
    w_indices = torch.arange(patch_attention_mask.size(2), device=pixel_values.device, dtype=torch.float32)
    fractional_coords_h = torch.clamp(h_indices[None, :] * step_h[:, None], max=(1.0 - 1e-6))
    fractional_coords_w = torch.clamp(w_indices[None, :] * step_w[:, None], max=(1.0 - 1e-6))
    bucket_coords_h = torch.bucketize(fractional_coords_h, boundaries, right=True)
    bucket_coords_w = torch.bucketize(fractional_coords_w, boundaries, right=True)

    pos_ids = bucket_coords_h[:, :, None] * self.num_patches_per_side + bucket_coords_w[:, None, :]
    pos_ids = pos_ids.reshape(batch_size, -1)
    position_ids = torch.where(patch_attention_mask.view(batch_size, -1), pos_ids, 0)

    return embeddings + self.position_embedding(position_ids)


def remove_graph_breaks() -> None:
    from transformers.models.smolvlm import modeling_smolvlm

    modeling_smolvlm.SmolVLMVisionEmbeddings.forward = _vision_embeddings_forward


def apply_compile(policy, mode: str) -> None:
    """Compile the policy's inference path (prefix, KV cache and denoising loop) in place."""
    if mode not in COMPILE_MODES:
        raise ValueError(f"unknown compile mode {mode!r}; choose from {COMPILE_MODES}")
    if getattr(policy.config, "compile_model", False):
        raise ValueError("the policy is already compiled by lerobot (compile_model=true); use one or the other")
    remove_graph_breaks()
    torch._dynamo.utils.counters.clear()
    policy.model.sample_actions = torch.compile(policy.model.sample_actions, mode=mode)


def compile_stats() -> dict:
    """Dynamo counters since apply_compile: graph breaks by reason and number of compiled graphs."""
    counters = torch._dynamo.utils.counters
    breaks = Counter({reason.splitlines()[0][:200]: n for reason, n in counters["graph_break"].items()})
    return {
        "graph_breaks": sum(breaks.values()),
        "graph_break_reasons": dict(breaks.most_common(10)),
        "unique_graphs": counters["stats"]["unique_graphs"],
        "frames_compiled": counters["frames"]["ok"],
    }
