import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from vla import mlx_smolvla as ms  # noqa: E402


def test_rope_matches_lerobot_for_padded_positions():
    from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope

    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 7, 3, 64)).astype(np.float32)
    # Padding repeats positions, as cumsum(pad_mask) - 1 does in the prefix.
    positions = np.array([[0, 1, 2, 2, 2, 3, 4], [100, 101, 102, 103, 104, 105, 106]])
    expected = apply_rope(torch.from_numpy(x), torch.from_numpy(positions)).numpy()
    got = np.array(ms.apply_rope(mx.array(x), *ms.rope_tables(positions, 64)))
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_pixel_shuffle_matches_transformers():
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMConnector

    x = np.random.default_rng(1).normal(size=(2, 1024, 12)).astype(np.float32)
    expected = SmolVLMConnector.pixel_shuffle(None, torch.from_numpy(x), 4).numpy()
    np.testing.assert_array_equal(np.array(ms.pixel_shuffle(mx.array(x), 4)), expected)


def test_prefix_masks_match_lerobot():
    from lerobot.policies.common.vla_utils import make_att_2d_masks

    pad = np.array([[1, 1, 1, 0, 0, 1], [1, 0, 1, 1, 1, 1]], dtype=bool)
    att = np.array([[0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]], dtype=np.int32)
    expected = make_att_2d_masks(torch.from_numpy(pad), torch.from_numpy(att)).numpy()
    np.testing.assert_array_equal(ms.make_att_2d_masks(pad, att), expected)


def test_time_embedding_matches_lerobot_on_cpu():
    from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding

    for t in (1.0, 0.7, 0.1):
        expected = create_sinusoidal_pos_embedding(torch.tensor([t]), 720, 4e-3, 4.0, device=torch.device("cpu"))
        np.testing.assert_allclose(
            ms.sinusoidal_time_embedding(t, 720, 4e-3, 4.0), expected.float().numpy()[0], rtol=0, atol=1e-6
        )


def test_patch_embedding_matches_strided_conv():
    rng = np.random.default_rng(2)
    conv = torch.nn.Conv2d(3, 8, kernel_size=4, stride=4)
    pixels = rng.normal(size=(2, 3, 16, 16)).astype(np.float32)
    expected = conv(torch.from_numpy(pixels)).flatten(2).transpose(1, 2).detach().numpy()
    patch = ms.PatchEmbedding(3, 8, 4)
    patch.weight = mx.array(conv.weight.detach().numpy())
    patch.bias = mx.array(conv.bias.detach().numpy())
    np.testing.assert_allclose(np.array(patch(mx.array(pixels))), expected, rtol=1e-4, atol=1e-5)


def test_compiled_policy_is_bit_identical_to_eager():
    cfg = ms.SmolVLAMLXConfig(
        vision_width=32, vision_layers=2, vision_heads=2, vision_mlp=64, image_size=64, patch_size=16, scale_factor=2,
        text_width=48, text_layers=4, text_mlp=96, num_heads=3, num_kv_heads=1, head_dim=16,
        expert_width=36, expert_mlp=72, vocab_size=100, chunk_size=5, num_steps=3,
    )
    mx.random.seed(0)
    model = ms.SmolVLAMLX(cfg)
    model.set_dtype(mx.bfloat16)
    for proj in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in", "action_time_mlp_out"):
        getattr(model, proj).set_dtype(mx.float32)
    rng = np.random.default_rng(0)
    inputs = dict(
        images=[mx.array(rng.uniform(-1, 1, (1, 3, 64, 64)).astype(np.float32)) for _ in range(2)],
        img_masks=np.ones((1, 2), dtype=bool),
        lang_tokens=mx.array(rng.integers(0, 100, (1, 6))),
        lang_masks=np.array([[True, True, True, True, False, False]]),
        state=mx.array(rng.normal(size=(1, 32)).astype(np.float32)),
        noise=mx.array(rng.normal(size=(1, 5, 32)).astype(np.float32)),
    )
    eager = np.array(model.sample_actions(**inputs))
    compiled = np.array(model.compile().sample_actions(**inputs))
    assert np.isfinite(eager).all()
    np.testing.assert_array_equal(compiled, eager)
