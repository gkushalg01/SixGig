import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.summarize_results import row
from vla.libero_eval import build_argv


def _args(device: str):
    return SimpleNamespace(
        precision="native",
        device=device,
        policy="lerobot/smolvla_libero",
        revision="",
        suites="libero_spatial",
        episodes=3,
        seed=1000,
        policy_overrides={},
        task_ids="0",
        max_episode_steps=200,
    )


def test_build_argv_uses_requested_device():
    argv = build_argv(_args("mps"), Path("output"))
    assert "--policy.device=mps" in argv


def test_build_argv_keeps_cuda_as_the_default_device():
    argv = build_argv(_args("cuda"), Path("output"))
    assert "--policy.device=cuda" in argv


def test_summary_uses_current_mps_memory_when_no_cuda_peak(tmp_path):
    record = {
        "name": "mps_native",
        "status": "ok",
        "task": {},
        "latency_ms": {},
        "metrics": {"torch_mps_current_memory_allocated_mib": 512.0},
        "params": {},
        "environment": {},
    }
    record_path = tmp_path / "mps.json"
    record_path.write_text(json.dumps(record))

    assert row(record_path)[5] == "512"


def test_mps_sync_and_memory_api_when_available():
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("MPS is not available")

    from vla.libero_eval import _device_memory_metrics, _device_synchronize

    assert _device_synchronize(torch, "mps") is torch.mps.synchronize
    assert set(_device_memory_metrics(torch, "mps")) == {
        "torch_mps_current_memory_allocated_mib",
        "torch_mps_driver_memory_allocated_mib",
    }
