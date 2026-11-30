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


class _TwoLinears(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(16, 32)
        self.fc2 = torch.nn.Linear(32, 8)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def _smoothquant_int8_reference(linear, x, amax, alpha):
    # Independent fake-quant of what the Q/DQ graph should compute.
    w = linear.weight.detach()
    s = (amax.clamp(min=1e-5) ** alpha / w.abs().amax(0).clamp(min=1e-5) ** (1 - alpha)).clamp(min=1e-5)
    ws = w * s
    w_scale = ws.abs().amax(1, keepdim=True) / 127
    wq = torch.round(ws / w_scale).clamp(-127, 127) * w_scale
    xs = x / s
    a_scale = (amax / s).max() / 127
    xq = torch.round(xs / a_scale).clamp(-127, 127) * a_scale
    return xq @ wq.t() + linear.bias.detach()


@pytest.mark.parametrize("keep", [(), ("fc2",)])
def test_quantize_onnx_matches_smoothquant_int8_reference(keep):
    import io

    import numpy as np
    import onnx
    from onnx.reference import ReferenceEvaluator

    from vla.trt_vision import quantize_onnx

    torch.manual_seed(0)
    model = _TwoLinears().eval()
    x = torch.randn(1, 64, 16)
    x[..., 3] *= 20  # an outlier channel, which smoothing has to move into the weights
    h = torch.relu(model.fc1(x))
    amax = {"fc1": x.abs().reshape(-1, 16).amax(0), "fc2": h.detach().abs().reshape(-1, 32).amax(0)}
    buf = io.BytesIO()
    torch.onnx.export(model, (x,), buf, input_names=["x"], output_names=["y"], opset_version=18, dynamo=False)
    graph = onnx.load_from_string(buf.getvalue())

    stats = quantize_onnx(graph, amax, alpha=0.9, keep=keep)
    out = torch.from_numpy(ReferenceEvaluator(graph).run(None, {"x": x.numpy()})[0])

    with torch.no_grad():
        h_ref = torch.relu(_smoothquant_int8_reference(model.fc1, x, amax["fc1"], 0.9))
        ref = model.fc2(h_ref) if keep else _smoothquant_int8_reference(model.fc2, h_ref, amax["fc2"], 0.9)
    assert stats == {"int8_linears": 2 - len(keep), "bf16_linears": len(keep)}
    assert np.allclose(out.numpy(), ref.numpy(), atol=1e-4)
    float_out = model(x).detach()
    assert ((out - float_out).norm() / float_out.norm()).item() < 0.03
