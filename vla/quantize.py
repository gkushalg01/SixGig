"""INT8 weight-and-activation (W8A8) quantization for SmolVLA inference (D-032).

The compiled chunk is compute-bound, mostly in the vision tower (2 images x 1024 patches)
and the VLM prefix. Weight-only INT8 would only save memory traffic, so the linears there
run on INT8 tensor cores instead: weights are quantized once per output channel,
activations per token at run time, both symmetric, with INT32 accumulation through
`torch._int_mm`. Under `torch.compile`, inductor fuses the activation quantization and
the rescaling into the neighbouring kernels.

The action expert runs on 50 tokens, where INT8 GEMMs are no faster than BF16, so it
stays as stored, together with the FP32 state, action and time projections.
"""

from __future__ import annotations

import torch
from torch import nn

QUANTIZE_SCHEMES = ("w8a8",)
# cuBLASLt INT8 GEMMs need more than 16 rows.
_INT_MM_MIN_ROWS = 17


def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT8 per row: returns int8 values and float32 scales of shape [rows, 1]."""
    x = x.float()
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
    return torch.round(x / scale).clamp(-127, 127).to(torch.int8), scale


class Int8Linear(nn.Module):
    """nn.Linear replacement: INT8 weights per output channel, INT8 activations per token."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        qweight, scale = _quantize_rows(linear.weight.detach())
        self.register_buffer("qweight", qweight)
        self.register_buffer("weight_scale", scale.view(-1))
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().clone())
        # lerobot casts hidden states to `q_proj.weight.dtype`, so keep reporting the original dtype.
        self.register_buffer("_dtype_ref", torch.empty(0, dtype=linear.weight.dtype, device=linear.weight.device), persistent=False)

    @property
    def weight(self) -> torch.Tensor:
        return self._dtype_ref

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rows = x.reshape(-1, self.in_features)
        xq, x_scale = _quantize_rows(rows)
        if rows.shape[0] >= _INT_MM_MIN_ROWS:
            acc = torch._int_mm(xq, self.qweight.t()).float()
        else:
            acc = xq.float() @ self.qweight.t().float()
        y = acc * x_scale * self.weight_scale
        if self.bias is not None:
            y = y + self.bias.float()
        return y.to(x.dtype).view(*x.shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, w8a8"


def _quantize_scope(policy) -> dict[str, nn.Module]:
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    return {"vision_model": vlm.vision_model, "connector": vlm.connector, "text_model": vlm.text_model}


def apply_quantize(policy, scheme: str) -> dict:
    """Replace the vision tower, connector and VLM text linears with Int8Linear, in place."""
    if scheme not in QUANTIZE_SCHEMES:
        raise ValueError(f"unknown quantization scheme {scheme!r}; choose from {QUANTIZE_SCHEMES}")
    stats = {"scheme": scheme, "linears_by_scope": {}, "int8_weight_bytes": 0, "replaced_weight_bytes": 0}
    for scope, root in _quantize_scope(policy).items():
        targets = [(name, m) for name, m in root.named_modules() if isinstance(m, nn.Linear)]
        for name, linear in targets:
            parent_name, _, child = name.rpartition(".")
            parent = root.get_submodule(parent_name) if parent_name else root
            stats["replaced_weight_bytes"] += linear.weight.numel() * linear.weight.element_size()
            q = Int8Linear(linear)
            stats["int8_weight_bytes"] += q.qweight.numel()
            setattr(parent, child, q)
        stats["linears_by_scope"][scope] = len(targets)
    return stats
