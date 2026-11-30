"""Prefix-caching ablation for SmolVLA's action chunk (Phase 1, D-036).

lerobot already caches the prefix within a chunk: `sample_actions` runs the images,
language and state through the VLM once, keeps every layer's K/V in a `DynamicCache`,
and each denoising step attends to it. This script measures what that cache is worth
and what is left to cache, one variant per process:

    cache    lerobot as is (the working configuration's path)
    nocache  the prefix is recomputed with the suffix at every denoising step, as in
             the training forward
    hoist    as `cache`, plus the action expert's cross-attention k_proj/v_proj of the
             cached prefix K/V computed once per chunk instead of once per step

Nothing can be cached across chunks: image and language tokens attend to each other in
both directions (all have att_mask 0), so every prefix K/V depends on the current images.

Inputs have the real shapes: two 512x512 images (random pixels), the prompt of
libero_spatial task 0 tokenized as lerobot's preprocessor does (padded to 48 tokens),
a random state and fixed noise. Each record stores the output's relative error
against `cache`, computed in the same process and compile mode.

    python -m vla.prefix_cache --variant cache --compile reduce-overhead
    python -m vla.prefix_cache --variant nocache --compile reduce-overhead --results-suite tmp/dev
"""

from __future__ import annotations

import argparse
import gc
import sys
import types

import torch

from bench import Benchmark
from bench.envinfo import REPO_ROOT

from .compile import COMPILE_MODES, remove_graph_breaks
from .libero_eval import POLICY_ID, POLICY_REVISION

VARIANTS = ("cache", "nocache", "hoist")
PROMPT_SOURCE = ("libero_spatial", 0)


def _hoisted_cross_attn_layer(self, model_layers, inputs_embeds, layer_idx, position_ids, attention_mask,
                              batch_size, head_dim, use_cache=True, past_key_values=None):
    """lerobot's forward_cross_attn_layer, with the expert's projections of the cached prefix K/V memoized on the cache."""
    cls = type(self)
    if not (use_cache and past_key_values is not None and inputs_embeds[0] is None):
        return cls.forward_cross_attn_layer(self, model_layers, inputs_embeds, layer_idx, position_ids,
                                            attention_mask, batch_size, head_dim, use_cache, past_key_values)
    from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope

    expert = model_layers[1][layer_idx]
    attn = expert.self_attn
    cached = past_key_values.layers[layer_idx]
    if not hasattr(cached, "expert_kv"):
        k = cached.keys.transpose(1, 2)
        v = cached.values.transpose(1, 2)
        k = k.to(attn.k_proj.weight.dtype).reshape(*k.shape[:2], -1)
        v = v.to(attn.v_proj.weight.dtype).reshape(*v.shape[:2], -1)
        cached.expert_kv = (
            attn.k_proj(k).view(*k.shape[:-1], -1, attn.head_dim),
            attn.v_proj(v).view(*v.shape[:-1], -1, attn.head_dim),
        )
    key_states, value_states = cached.expert_kv
    hidden = expert.input_layernorm(inputs_embeds[1]).to(attn.q_proj.weight.dtype)
    query = attn.q_proj(hidden).view(*hidden.shape[:-1], -1, attn.head_dim)
    positions = position_ids - torch.min(position_ids, dim=1, keepdim=True).values
    mask = attention_mask[:, -inputs_embeds[1].shape[1]:, : key_states.shape[1]:]
    out = self.get_attention_interface()(mask, batch_size, head_dim, apply_rope(query, positions), key_states, value_states)
    return [out], past_key_values


def _recompute_prefix_sample_actions(model):
    """sample_actions without the prefix cache: every step runs prefix and suffix together."""
    from lerobot.policies.smolvla.modeling_smolvla import euler_integrate, make_att_2d_masks

    cfg = model.config

    def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None):
        prefix_embs, prefix_pad, prefix_att = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)

        def step(x_t, t):
            suffix_embs, suffix_pad, suffix_att = model.embed_suffix(x_t, t)
            pad = torch.cat([prefix_pad, suffix_pad], dim=1)
            att = torch.cat([prefix_att, suffix_att], dim=1)
            (_, out), _ = model.vlm_with_expert.forward(
                attention_mask=make_att_2d_masks(pad, att),
                position_ids=torch.cumsum(pad, dim=1) - 1,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
            )
            return model.action_out_proj(out[:, -cfg.chunk_size:].to(torch.float32))

        return euler_integrate(step, noise, cfg.num_steps, rtc_processor=None, rtc_enabled=False)

    return sample_actions


def _inputs(cfg) -> tuple[dict, dict]:
    from libero.libero import benchmark
    from transformers import AutoTokenizer

    suite, task_id = PROMPT_SOURCE
    prompt = benchmark.get_benchmark_dict()[suite]().get_task(task_id).language
    tokens = AutoTokenizer.from_pretrained(cfg.vlm_model_name)(
        prompt + "\n",  # NewLineTaskProcessorStep
        padding=cfg.pad_language_to,
        padding_side="right",
        max_length=cfg.tokenizer_max_length,
        truncation=True,
        return_tensors="pt",
    )
    g = torch.Generator(device="cuda").manual_seed(0)
    h, w = cfg.resize_imgs_with_padding
    n_images = len(cfg.image_features)
    inputs = {
        "images": [torch.rand(1, 3, h, w, device="cuda", generator=g) * 2 - 1 for _ in range(n_images)],
        "img_masks": [torch.ones(1, dtype=torch.bool, device="cuda") for _ in range(n_images)],
        "lang_tokens": tokens["input_ids"].cuda(),
        "lang_masks": tokens["attention_mask"].bool().cuda(),
        "state": torch.randn(1, cfg.max_state_dim, device="cuda", generator=g),
        "noise": torch.randn(1, cfg.chunk_size, cfg.max_action_dim, device="cuda", generator=g),
    }
    info = {
        "prompt": f"{suite} task {task_id}: {prompt}",
        "lang_tokens": int(tokens["attention_mask"].sum()),
        "lang_tokens_padded": tokens["input_ids"].shape[1],
        "images": n_images,
        "image_hw": [h, w],
        "image_pixels": "uniform random in [-1, 1]",
    }
    return inputs, info


def run(args) -> None:
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(POLICY_ID, revision=POLICY_REVISION).to("cuda").eval()
    policy.config.num_steps = args.num_steps
    model, cfg = policy.model, policy.config
    inputs, info = _inputs(cfg)
    if args.compile:
        remove_graph_breaks()

    def build(variant):
        wm = model.vlm_with_expert
        if variant == "hoist":
            wm.forward_cross_attn_layer = types.MethodType(_hoisted_cross_attn_layer, wm)
        else:
            wm.__dict__.pop("forward_cross_attn_layer", None)
        fn = _recompute_prefix_sample_actions(model) if variant == "nocache" else model.sample_actions
        return torch.compile(fn, mode=args.compile) if args.compile else fn

    def call(fn):
        with torch.inference_mode():
            return fn(**inputs)

    reference = None
    if args.variant != "cache":
        fn = build("cache")
        for _ in range(3):
            reference = call(fn).float().clone()
        del fn
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    with torch.inference_mode():
        _, prefix_pad, _ = model.embed_prefix(inputs["images"], inputs["img_masks"], inputs["lang_tokens"],
                                              inputs["lang_masks"], state=inputs["state"])
    n_layers = model.vlm_with_expert.num_vlm_layers
    every = model.vlm_with_expert.self_attn_every_n_layers
    cross_layers = sum(1 for i in range(n_layers) if not (every > 0 and i % every == 0))
    params = {
        "policy": POLICY_ID,
        "revision": POLICY_REVISION,
        "precision": "native",
        "batch_size": 1,
        "variant": args.variant,
        "compile_mode": args.compile,
        "denoise_steps": args.num_steps,
        "chunk_size": cfg.chunk_size,
        "use_cache": cfg.use_cache,
        "pad_language_to": cfg.pad_language_to,
        "input": info,
    }
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tag = f"_compile_{args.compile.replace('-', '_')}" if args.compile else ""
    name = f"smolvla_prefix_cache_{args.variant}_num_steps{args.num_steps}{tag}"
    with Benchmark(name, suite=args.results_suite, params=params) as b:
        fn = build(args.variant)
        samples = b.measure(lambda: call(fn), warmup=args.warmup, iters=args.iters, sync=torch.cuda.synchronize)
        out = call(fn).float().clone()
        torch.cuda.synchronize()
        b.metrics.update({
            "prefix_tokens": int(prefix_pad.shape[1]),
            "prefix_tokens_attended": int(prefix_pad.sum()),
            "vlm_layers": n_layers,
            "cross_attention_layers": cross_layers,
            "torch_max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        })
        if reference is not None:
            b.metrics["rel_error_vs_cache"] = ((out - reference).norm() / reference.norm()).item()
            b.metrics["bit_identical_to_cache"] = torch.equal(out, reference)
    p50 = sorted(samples)[len(samples) // 2]
    extra = "" if reference is None else f" rel_err_vs_cache={b.metrics['rel_error_vs_cache']:.2e} bitwise={b.metrics['bit_identical_to_cache']}"
    print(f"{name}: {b.status} p50={p50:.2f} ms prefix={b.metrics['prefix_tokens']} tokens{extra} -> {b.output_path.relative_to(REPO_ROOT)}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--compile", choices=COMPILE_MODES, default=None, help="torch.compile mode (default: eager)")
    parser.add_argument("--num-steps", type=int, default=3, help="denoising steps (working configuration: 3, D-025)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--results-suite", default="phase1")
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        parser.error("needs CUDA")
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
