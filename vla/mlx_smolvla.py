"""SmolVLA inference in MLX for Apple silicon (Phase 1 step 3).

A port of lerobot 0.7.0's SmolVLA inference path (`VLAFlowMatching.sample_actions` and
`SmolVLMWithExpertModel`) that loads the same `model.safetensors` checkpoint. Only the
network runs in MLX; lerobot keeps doing observation pre- and post-processing, image
resizing, tokenization and noise sampling, so the MLX and PyTorch backends see identical
inputs (see `vla/libero_eval.py --backend mlx`).

Numerics follow the checkpoint's `native` mode (D-022): BF16 transformer weights and
activations, FP32 state/action/time projections, softmax in FP32, and RoPE computed in
FP32 exactly as lerobot's `apply_rope` (wavelength 10 000, half-split rotation).

Structure (all from the checkpoint and lerobot's SmolVLA config):

* vision: SigLIP-style 12-layer ViT, 512x512 input, 16x16 patches -> 1024 tokens;
  connector pixel-shuffles 4x4 -> 64 tokens of 12288 and projects to 960.
* prefix: [64 tokens per camera, 48 language tokens, 1 state token] through the first 16
  layers of SmolLM2 (960 wide, 15 query / 5 KV heads of 64). Only the per-layer post-RoPE
  K/V are kept.
* expert: 16 layers, 720 wide. Even layers self-attend over [prefix K/V; own K/V] (causal
  among action tokens); odd layers cross-attend to the prefix K/V passed through the
  expert's own 320->320 K/V projections.
* flow matching: Euler from t=1 (noise) to t=0 with dt = -1/num_steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROPE_WAVELENGTH = 10_000.0


@dataclass(frozen=True)
class SmolVLAMLXConfig:
    vision_width: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    vision_mlp: int = 3072
    image_size: int = 512
    patch_size: int = 16
    scale_factor: int = 4
    text_width: int = 960
    text_layers: int = 16
    text_mlp: int = 2560
    num_heads: int = 15
    num_kv_heads: int = 5
    head_dim: int = 64
    expert_width: int = 720
    expert_mlp: int = 2048
    self_attn_every_n_layers: int = 2
    vocab_size: int = 49280
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 50
    num_steps: int = 10
    min_period: float = 4e-3
    max_period: float = 4.0
    rms_eps: float = 1e-5
    ln_eps: float = 1e-6

    @property
    def kv_width(self) -> int:
        return self.num_kv_heads * self.head_dim

    @classmethod
    def from_policy_config(cls, cfg) -> "SmolVLAMLXConfig":
        """Take the fields that vary between SmolVLA checkpoints from a lerobot SmolVLAConfig."""
        if cfg.attention_mode != "cross_attn" or cfg.num_expert_layers not in (0, -1, cfg.num_vlm_layers):
            raise NotImplementedError("only cross_attn with one expert layer per VLM layer is ported")
        if cfg.add_image_special_tokens or cfg.prefix_length > 0:
            raise NotImplementedError("image special tokens and fixed prefix padding are not ported")
        return cls(
            text_layers=cfg.num_vlm_layers,
            self_attn_every_n_layers=cfg.self_attn_every_n_layers,
            max_state_dim=cfg.max_state_dim,
            max_action_dim=cfg.max_action_dim,
            chunk_size=cfg.chunk_size,
            num_steps=cfg.num_steps,
            min_period=cfg.min_period,
            max_period=cfg.max_period,
        )


# ----------------------------------------------------------------------------- helpers


def rope_tables(positions: np.ndarray, head_dim: int) -> tuple[mx.array, mx.array]:
    """cos/sin tables [B, L, 1, D/2] in FP32, matching lerobot's `apply_rope`."""
    d_half = head_dim // 2
    freq_exponents = (2.0 / head_dim) * np.arange(d_half, dtype=np.float32)
    timescale = (ROPE_WAVELENGTH ** freq_exponents).astype(np.float32)
    radians = positions[..., None].astype(np.float32) / timescale[None, None, :]
    radians = radians[..., None, :]
    return mx.array(np.cos(radians)), mx.array(np.sin(radians))


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x [B, L, H, D]; rotate the two halves in FP32 and cast back to x's dtype."""
    dtype = x.dtype
    x = x.astype(mx.float32)
    d_half = x.shape[-1] // 2
    x1, x2 = x[..., :d_half], x[..., d_half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1).astype(dtype)


def make_att_2d_masks(pad_masks: np.ndarray, att_masks: np.ndarray) -> np.ndarray:
    """big_vision prefix-LM masks, same as lerobot's `make_att_2d_masks` (bool [B, L, L])."""
    cumsum = np.cumsum(att_masks, axis=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


def sinusoidal_time_embedding(time: float, dim: int, min_period: float, max_period: float) -> np.ndarray:
    """lerobot's `create_sinusoidal_pos_embedding` for one scalar time on CPU/CUDA.

    lerobot passes the time as an FP32 tensor and computes the rest in FP64, so round the
    time to FP32 first (this shifts the fastest frequency's phase by up to ~2e-5 rad).
    """
    fraction = np.linspace(0.0, 1.0, dim // 2, dtype=np.float64)
    period = min_period * (max_period / min_period) ** fraction
    sin_input = np.float64(np.float32(time)) * (1.0 / period * 2 * math.pi)
    return np.concatenate([np.sin(sin_input), np.cos(sin_input)]).astype(np.float32)


# PyTorch evaluates elementwise ops on BF16 tensors in FP32 and rounds once; MLX would round
# after each primitive of a composite op such as x * sigmoid(x). Match PyTorch.
def gelu_tanh(x: mx.array) -> mx.array:
    return nn.gelu_approx(x.astype(mx.float32)).astype(x.dtype)


def silu(x: mx.array) -> mx.array:
    return nn.silu(x.astype(mx.float32)).astype(x.dtype)


class LayerNorm(nn.LayerNorm):
    def __call__(self, x: mx.array) -> mx.array:
        return super().__call__(x.astype(mx.float32)).astype(x.dtype)


def attention(q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None) -> mx.array:
    """q [B, Lq, H, D], k/v [B, Lk, KV, D], bool mask [B, Lq, Lk] -> [B, Lq, H*D]."""
    b, lq, h, d = q.shape
    out = mx.fast.scaled_dot_product_attention(
        q.transpose(0, 2, 1, 3),
        k.transpose(0, 2, 1, 3),
        v.transpose(0, 2, 1, 3),
        scale=d**-0.5,
        mask=None if mask is None else mask[:, None],
    )
    return out.transpose(0, 2, 1, 3).reshape(b, lq, h * d)


# ----------------------------------------------------------------------------- vision


class PatchEmbedding(nn.Module):
    """16x16/stride-16 conv as patchify + matmul; weight keeps PyTorch's [O, C, kh, kw] layout."""

    def __init__(self, channels: int, width: int, patch: int):
        super().__init__()
        self.patch = patch
        self.weight = mx.zeros((width, channels, patch, patch))
        self.bias = mx.zeros((width,))

    def __call__(self, pixels: mx.array) -> mx.array:
        b, c, h, w = pixels.shape
        p = self.patch
        patches = pixels.reshape(b, c, h // p, p, w // p, p).transpose(0, 2, 4, 1, 3, 5)
        patches = patches.reshape(b, (h // p) * (w // p), c * p * p)
        return patches @ self.weight.reshape(self.weight.shape[0], -1).T + self.bias


class VisionEmbeddings(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.patch_embedding = PatchEmbedding(3, cfg.vision_width, cfg.patch_size)
        self.position_embedding = nn.Embedding((cfg.image_size // cfg.patch_size) ** 2, cfg.vision_width)

    def __call__(self, pixels: mx.array) -> mx.array:
        # Full-resolution square input: SmolVLM's bucketed position ids reduce to arange.
        return self.patch_embedding(pixels) + self.position_embedding.weight


class VisionAttention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, _ = x.shape
        shape = (b, n, self.heads, -1)
        out = attention(self.q_proj(x).reshape(shape), self.k_proj(x).reshape(shape), self.v_proj(x).reshape(shape), None)
        return self.out_proj(out)


class VisionMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(gelu_tanh(self.fc1(x)))


class VisionLayer(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.layer_norm1 = LayerNorm(cfg.vision_width, eps=cfg.ln_eps)
        self.self_attn = VisionAttention(cfg.vision_width, cfg.vision_heads)
        self.layer_norm2 = LayerNorm(cfg.vision_width, eps=cfg.ln_eps)
        self.mlp = VisionMLP(cfg.vision_width, cfg.vision_mlp)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class VisionEncoder(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.layers = [VisionLayer(cfg) for _ in range(cfg.vision_layers)]


class VisionModel(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.embeddings = VisionEmbeddings(cfg)
        self.encoder = VisionEncoder(cfg)
        self.post_layernorm = LayerNorm(cfg.vision_width, eps=cfg.ln_eps)

    def __call__(self, pixels: mx.array) -> mx.array:
        x = self.embeddings(pixels)
        for layer in self.encoder.layers:
            x = layer(x)
        return self.post_layernorm(x)


class ModalityProjection(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.proj = nn.Linear(cfg.vision_width * cfg.scale_factor**2, cfg.text_width, bias=False)


def pixel_shuffle(x: mx.array, s: int) -> mx.array:
    """transformers' SmolVLMConnector.pixel_shuffle, op for op: [B, N, D] -> [B, N/s^2, D*s^2]."""
    b, seq, dim = x.shape
    side = int(seq**0.5)
    x = x.reshape(b, side, side // s, dim * s).transpose(0, 2, 1, 3)
    x = x.reshape(b, side // s, side // s, dim * s * s).transpose(0, 2, 1, 3)
    return x.reshape(b, seq // (s * s), dim * s * s)


class Connector(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.scale_factor = cfg.scale_factor
        self.modality_projection = ModalityProjection(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        return self.modality_projection.proj(pixel_shuffle(x, self.scale_factor))


# ----------------------------------------------------------------------------- language model and expert


class DecoderAttention(nn.Module):
    def __init__(self, width: int, kv_in: int, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.q_proj = nn.Linear(width, cfg.num_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(kv_in, cfg.kv_width, bias=False)
        self.v_proj = nn.Linear(kv_in, cfg.kv_width, bias=False)
        self.o_proj = nn.Linear(cfg.num_heads * cfg.head_dim, width, bias=False)


class DecoderMLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(width, hidden, bias=False)
        self.up_proj = nn.Linear(width, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, width, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, width: int, hidden: int, kv_in: int, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(width, eps=cfg.rms_eps)
        self.self_attn = DecoderAttention(width, kv_in, cfg)
        self.post_attention_layernorm = nn.RMSNorm(width, eps=cfg.rms_eps)
        self.mlp = DecoderMLP(width, hidden)

    def finish(self, attn_out: mx.array, residual: mx.array, dtype) -> mx.array:
        # lerobot adds the (possibly FP32) residual in place into the BF16 o_proj output.
        x = (self.self_attn.o_proj(attn_out) + residual).astype(dtype)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextModel(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.text_width)
        self.layers = [DecoderLayer(cfg.text_width, cfg.text_mlp, cfg.text_width, cfg) for _ in range(cfg.text_layers)]


class Expert(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.layers = [
            DecoderLayer(
                cfg.expert_width,
                cfg.expert_mlp,
                cfg.expert_width if i % cfg.self_attn_every_n_layers == 0 else cfg.kv_width,
                cfg,
            )
            for i in range(cfg.text_layers)
        ]
        self.norm = nn.RMSNorm(cfg.expert_width, eps=cfg.rms_eps)


# ----------------------------------------------------------------------------- policy


@dataclass
class PrefixState:
    """Everything the denoising loop needs from one observation."""

    keys: list[mx.array]  # per VLM layer, post-RoPE [B, P, KV, D]
    values: list[mx.array]
    # Per expert layer: the prefix K/V as the expert consumes them. Self-attention layers use
    # the VLM's K/V as is; cross-attention layers see them through the expert's own K/V
    # projections, which do not depend on the denoising step and are applied once per chunk.
    expert_keys: list[mx.array]
    expert_values: list[mx.array]
    self_mask: mx.array  # [B, chunk, P + chunk]
    cross_mask: mx.array  # [B, chunk, P]
    self_rope: tuple[mx.array, mx.array]
    cross_rope: tuple[mx.array, mx.array]


class SmolVLAMLX(nn.Module):
    def __init__(self, cfg: SmolVLAMLXConfig):
        super().__init__()
        self.cfg = cfg
        self.vision_model = VisionModel(cfg)
        self.connector = Connector(cfg)
        self.text_model = TextModel(cfg)
        self.lm_expert = Expert(cfg)
        self.state_proj = nn.Linear(cfg.max_state_dim, cfg.text_width)
        self.action_in_proj = nn.Linear(cfg.max_action_dim, cfg.expert_width)
        self.action_out_proj = nn.Linear(cfg.expert_width, cfg.max_action_dim)
        self.action_time_mlp_in = nn.Linear(cfg.expert_width * 2, cfg.expert_width)
        self.action_time_mlp_out = nn.Linear(cfg.expert_width, cfg.expert_width)
        self.compiled = False
        self._embed_images, self._prefix_layers = self.embed_images, self.prefix_layers
        self._expert_kv, self._velocity = self.expert_kv, self.velocity_arrays

    def compile(self) -> "SmolVLAMLX":
        """Trace the device work with mx.compile, which fuses elementwise kernels.

        Outputs are bit-identical to eager execution. Shapes are fixed for a given camera count
        and language length, so each function is traced once, on the first chunk.
        """
        self._embed_images = mx.compile(self.embed_images)
        self._prefix_layers = mx.compile(self.prefix_layers)
        self._expert_kv = mx.compile(self.expert_kv)
        self._velocity = mx.compile(self.velocity_arrays)
        self.compiled = True
        return self

    # ---- loading

    @staticmethod
    def checkpoint_key(key: str) -> str | None:
        for src, dst in (
            ("model.vlm_with_expert.vlm.model.", ""),
            ("model.vlm_with_expert.lm_expert.", "lm_expert."),
            ("model.", ""),
        ):
            if key.startswith(src):
                key = dst + key[len(src):]
                break
        # The LM head and the VLM's final norm only touch prefix outputs, which action prediction never reads.
        return None if key in ("vlm_with_expert.vlm.lm_head.weight", "text_model.norm.weight") else key

    @classmethod
    def from_safetensors(cls, path: str | Path, cfg: SmolVLAMLXConfig) -> "SmolVLAMLX":
        model = cls(cfg)
        raw = mx.load(str(path))
        weights = [(k2, v) for k, v in raw.items() if (k2 := cls.checkpoint_key(k)) is not None]
        model.load_weights(weights, strict=True)
        mx.eval(model.parameters())
        return model

    # ---- device work (pure functions of arrays, so mx.compile can trace them)

    def embed_images(self, images: mx.array) -> mx.array:
        """images [N, 3, H, W] in [-1, 1] -> [N, 64, 960] scaled like lerobot's embed_prefix."""
        feats = self.connector(self.vision_model(images.astype(self.vision_model.post_layernorm.weight.dtype)))
        # lerobot multiplies by torch.tensor(sqrt(dim), dtype=bf16), i.e. a BF16-rounded constant.
        return feats * mx.array(feats.shape[-1] ** 0.5, dtype=feats.dtype)

    def prefix_layers(self, x: mx.array, mask: mx.array, cos: mx.array, sin: mx.array) -> tuple[list, list]:
        """The VLM layers over the prefix embeddings; returns per-layer post-RoPE K and V."""
        cfg = self.cfg
        dtype = self.text_model.layers[0].self_attn.q_proj.weight.dtype
        keys, values = [], []
        last = len(self.text_model.layers) - 1
        for i, layer in enumerate(self.text_model.layers):
            h = layer.input_layernorm(x).astype(dtype)
            shape = (*h.shape[:2], -1, cfg.head_dim)
            q = apply_rope(layer.self_attn.q_proj(h).reshape(shape), cos, sin)
            k = apply_rope(layer.self_attn.k_proj(h).reshape(shape), cos, sin)
            v = layer.self_attn.v_proj(h).reshape(shape)
            keys.append(k)
            values.append(v)
            if i == last:
                break  # the last layer's output is never read; only its K/V are
            x = layer.finish(attention(q, k, v, mask), x, dtype)
        return keys, values

    def expert_kv(self, keys: list, values: list) -> tuple[list, list]:
        """Prefix K/V as each expert layer consumes them (see PrefixState)."""
        cfg = self.cfg
        expert_keys, expert_values = [], []
        for i, layer in enumerate(self.lm_expert.layers):
            k, v = keys[i], values[i]
            if i % cfg.self_attn_every_n_layers != 0:
                b, p = k.shape[:2]
                k = layer.self_attn.k_proj(k.reshape(b, p, -1)).reshape(b, p, -1, cfg.head_dim)
                v = layer.self_attn.v_proj(v.reshape(b, p, -1)).reshape(b, p, -1, cfg.head_dim)
            expert_keys.append(k)
            expert_values.append(v)
        return expert_keys, expert_values

    def velocity_arrays(
        self, expert_keys, expert_values, self_mask, cross_mask, self_cos, self_sin, cross_cos, cross_sin, x_t, time_emb
    ) -> mx.array:
        """One denoising step: predicted velocity [B, chunk, max_action_dim] in FP32."""
        cfg = self.cfg
        action_emb = self.action_in_proj(x_t)
        time_emb = mx.broadcast_to(time_emb[None, None, :], action_emb.shape)
        x = self.action_time_mlp_out(nn.silu(self.action_time_mlp_in(mx.concatenate([action_emb, time_emb], axis=-1))))

        dtype = self.lm_expert.layers[0].self_attn.q_proj.weight.dtype
        for i, layer in enumerate(self.lm_expert.layers):
            h = layer.input_layernorm(x).astype(dtype)
            shape = (*h.shape[:2], -1, cfg.head_dim)
            q = layer.self_attn.q_proj(h).reshape(shape)
            k, v = expert_keys[i], expert_values[i]
            if i % cfg.self_attn_every_n_layers == 0:
                q = apply_rope(q, self_cos, self_sin)
                k = mx.concatenate([k, apply_rope(layer.self_attn.k_proj(h).reshape(shape), self_cos, self_sin)], axis=1)
                v = mx.concatenate([v, layer.self_attn.v_proj(h).reshape(shape)], axis=1)
                mask = self_mask
            else:
                q = apply_rope(q, cross_cos, cross_sin)
                mask = cross_mask
            x = layer.finish(attention(q, k, v, mask), x, dtype)

        out = self.lm_expert.norm(x).astype(mx.float32)
        return self.action_out_proj(out)

    # ---- host-side orchestration

    def prefix(
        self,
        images: list[mx.array],
        img_masks: np.ndarray,
        lang_tokens: mx.array,
        lang_masks: np.ndarray,
        state: mx.array,
    ) -> PrefixState:
        """Run the VLM over [images, language, state] and keep the per-layer K/V.

        img_masks [B, n_cams] and lang_masks [B, L] are host booleans; they shape the masks only.
        """
        cfg = self.cfg
        b = state.shape[0]
        n_cams = len(images)
        img_emb = self._embed_images(mx.concatenate(images, axis=0))  # [n_cams*B, T, W]
        tokens_per_img = img_emb.shape[1]
        img_emb = img_emb.reshape(n_cams, b, tokens_per_img, -1)

        lang_emb = self.text_model.embed_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        state_emb = self.state_proj(state)[:, None, :]
        # torch.cat promotes the BF16 image/language embeddings to FP32 alongside the FP32 state.
        x = mx.concatenate(
            [img_emb[i].astype(mx.float32) for i in range(n_cams)] + [lang_emb.astype(mx.float32), state_emb], axis=1
        )

        pad = np.concatenate(
            [np.repeat(img_masks[:, i : i + 1], tokens_per_img, axis=1) for i in range(n_cams)]
            + [lang_masks.astype(bool), np.ones((b, 1), dtype=bool)],
            axis=1,
        )
        att = np.zeros_like(pad, dtype=np.int32)
        att[:, -1] = 1  # image and language tokens do not attend to the state token
        positions = np.cumsum(pad, axis=1) - 1
        keys, values = self._prefix_layers(x, mx.array(make_att_2d_masks(pad, att)), *rope_tables(positions, cfg.head_dim))
        expert_keys, expert_values = self._expert_kv(keys, values)

        chunk = cfg.chunk_size
        prefix_len = pad.shape[1]
        prefix_pad_2d = np.broadcast_to(pad[:, None, :], (b, chunk, prefix_len))
        causal = np.broadcast_to(np.tril(np.ones((chunk, chunk), dtype=bool)), (b, chunk, chunk))
        offsets = pad.sum(axis=1, keepdims=True)
        return PrefixState(
            keys=keys,
            values=values,
            expert_keys=expert_keys,
            expert_values=expert_values,
            self_mask=mx.array(np.concatenate([prefix_pad_2d, causal], axis=2)),
            cross_mask=mx.array(np.ascontiguousarray(prefix_pad_2d)),
            self_rope=rope_tables(offsets + np.arange(chunk)[None, :], cfg.head_dim),
            cross_rope=rope_tables(np.broadcast_to(np.arange(chunk)[None, :], (b, chunk)), cfg.head_dim),
        )

    def velocity(self, ps: PrefixState, x_t: mx.array, time_emb: mx.array) -> mx.array:
        """One denoising step: predicted velocity [B, chunk, max_action_dim] in FP32."""
        return self._velocity(
            ps.expert_keys, ps.expert_values, ps.self_mask, ps.cross_mask, *ps.self_rope, *ps.cross_rope, x_t, time_emb
        )

    def sample_actions(
        self,
        images: list[mx.array],
        img_masks: np.ndarray,
        lang_tokens: mx.array,
        lang_masks: np.ndarray,
        state: mx.array,
        noise: mx.array,
        num_steps: int | None = None,
    ) -> mx.array:
        """Same contract as lerobot's VLAFlowMatching.sample_actions (no RTC)."""
        cfg = self.cfg
        num_steps = num_steps or cfg.num_steps
        ps = self.prefix(images, img_masks, lang_tokens, lang_masks, state)
        dt = -1.0 / num_steps
        x_t = noise.astype(mx.float32)
        for step in range(num_steps):
            t = 1.0 + step * dt
            time_emb = mx.array(sinusoidal_time_embedding(t, cfg.expert_width, cfg.min_period, cfg.max_period))
            x_t = x_t + dt * self.velocity(ps, x_t, time_emb)
        return x_t
