import pytest
import torch

from vla.quantize import Int8Linear

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="torch._int_mm needs CUDA")


@cuda
@pytest.mark.parametrize("rows", [8, 177])  # below and above the cuBLASLt INT8 row minimum
def test_int8_linear_matches_bf16_linear(rows):
    torch.manual_seed(0)
    linear = torch.nn.Linear(960, 2560, bias=True).to("cuda", torch.bfloat16)
    x = torch.randn(1, rows, 960, device="cuda", dtype=torch.bfloat16)
    q = Int8Linear(linear)
    with torch.inference_mode():
        ref, out = linear(x).float(), q(x)
    assert out.shape == (1, rows, 2560) and out.dtype == torch.bfloat16
    assert ((out.float() - ref).norm() / ref.norm()).item() < 0.02


def test_int8_linear_reports_the_original_weight_dtype():
    # lerobot casts hidden states to q_proj.weight.dtype before calling the projection.
    q = Int8Linear(torch.nn.Linear(64, 32, bias=False).to(torch.bfloat16))
    assert q.weight.dtype == torch.bfloat16
    assert q.qweight.dtype == torch.int8 and q.qweight.shape == (32, 64)
