import numpy as np
import pytest

from vla.action_drift import drift_metrics


def _chunk(n_obs=2, chunk=50):
    a = np.zeros((n_obs, chunk, 7))
    a[:, :, 6] = -1.0  # gripper open
    a[:, :, 0] = 0.2
    return a


def test_constant_position_offset_integrates_over_executed_actions_only():
    ref = _chunk()
    a = ref.copy()
    a[:, :, 0] += 0.01  # 0.5 mm per step under OSC_POSE (0.05 m per unit)
    a[:, 25:, 0] += 0.5  # actions after re-planning are never executed
    m = drift_metrics(a, ref, n_exec=25)
    assert m["chunk_pos_drift_mm"]["mean"] == pytest.approx(25 * 0.5)
    assert m["step_pos_error_mm"]["max"] == pytest.approx(0.5)
    assert m["gripper_flip_pct"] == 0.0


def test_drift_uses_the_controller_clip_and_counts_gripper_flips():
    ref = _chunk(n_obs=1)
    ref[:, :, 1] = 1.0
    a = ref.copy()
    a[:, :, 1] = 3.0  # clipped to 1 by the controller: no commanded difference
    a[0, :5, 6] = 1.0  # closes 5 of 25 executed steps early
    m = drift_metrics(a, ref, n_exec=25)
    assert m["chunk_pos_drift_mm"]["max"] == 0.0
    assert m["gripper_flip_pct"] == pytest.approx(20.0)
    assert m["chunks_with_gripper_flip_pct"] == 100.0
    assert m["action_rel_error"]["mean"] > 0
