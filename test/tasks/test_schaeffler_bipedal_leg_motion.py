# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Offline replay mapping and native-rate tests; no simulator or learning backend."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_TASK = (
    Path(__file__).resolve().parents[2] / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg"
)
_SPEC = importlib.util.spec_from_file_location("schaeffler_motion_replay_test", _TASK / "motion.py")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_MANIFEST = _TASK / "data/schaeffler_bipedal_leg_run.json"
_OUTPUTS = [
    f"{side}_{joint}_revol_jnt"
    for side in ("right", "left")
    for joint in ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
]


@pytest.mark.parametrize("full_clip, start, end", ((False, 64, 155), (True, 0, 161)))
def test_replay_preserves_native_timing_mapping_and_link_origin_states(full_clip, start, end):
    motion = _MODULE.SchaefflerMotion(_MANIFEST, _OUTPUTS, full_clip=full_clip)
    with np.load(_MANIFEST.with_suffix(".npz"), allow_pickle=False) as source:
        order = [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
        np.testing.assert_array_equal(motion.joint_pos, source["joint_pos"][start:end][:, order])
        np.testing.assert_array_equal(motion.joint_vel, source["joint_vel"][start:end][:, order])
        expected_position = source["body_pos_w"][start:end, 0].copy()
        expected_position[:, 2] += 0.17
        np.testing.assert_array_equal(motion.root_state[:, :3], expected_position)
        quat = source["body_quat_w"][start:end, 0]
        np.testing.assert_array_equal(motion.root_state[:, 3:7], quat / np.linalg.norm(quat, axis=-1, keepdims=True))
        np.testing.assert_array_equal(motion.root_state[:, 7:10], source["body_lin_vel_w"][start:end, 0])
        np.testing.assert_array_equal(motion.root_state[:, 10:], source["body_ang_vel_w"][start:end, 0])
    assert motion.fps == 50.0 and motion.frame_dt == 0.02
    assert motion.num_frames == end - start
    assert motion.start_frame == start and motion.end_frame == end
    assert motion.root_height_offset == 0.17


@pytest.mark.parametrize("offset", (None, 0.0, -0.05, 0.2))
def test_ground_calibration_is_explicit_constant_and_preserves_velocities(tmp_path, offset):
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    clip = manifest["motions"][0]
    clip["file"] = str(_MANIFEST.with_suffix(".npz"))
    if offset is None:
        clip.pop("root_height_offset")
    else:
        clip["root_height_offset"] = offset
    path = tmp_path / "calibrated.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    motion = _MODULE.SchaefflerMotion(path, _OUTPUTS)
    with np.load(_MANIFEST.with_suffix(".npz")) as source:
        expected = source["body_pos_w"][64:155, 0].copy()
        expected[:, 2] += offset or 0.0
        np.testing.assert_array_equal(motion.root_state[:, :3], expected)
        np.testing.assert_array_equal(motion.root_state[:, 7:10], source["body_lin_vel_w"][64:155, 0])


@pytest.mark.parametrize("offset", (float("nan"), float("inf"), "0.17"))
def test_ground_calibration_rejects_invalid_offsets(tmp_path, offset):
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    manifest["motions"][0]["root_height_offset"] = offset
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="root_height_offset"):
        _MODULE.SchaefflerMotion(path, _OUTPUTS)


@pytest.mark.parametrize("index", (-1, 1))
def test_replay_rejects_missing_clip(index):
    with pytest.raises(ValueError, match="clip_index"):
        _MODULE.SchaefflerMotion(_MANIFEST, _OUTPUTS, clip_index=index)


@pytest.mark.parametrize("names", (_OUTPUTS + [_OUTPUTS[0]], _OUTPUTS + ["missing"]))
def test_replay_rejects_duplicate_or_missing_joints(names):
    with pytest.raises(ValueError, match="unique|missing"):
        _MODULE.SchaefflerMotion(_MANIFEST, names)


@pytest.mark.parametrize("bounds", ((-1, 155), (64, 162), (64, 65), (64, 64), (True, 155), (64.5, 155)))
def test_replay_validates_manifest_frame_windows(tmp_path, bounds):
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    manifest["motions"][0].update(file=str(_MANIFEST.with_suffix(".npz")), start_frame=bounds[0], end_frame=bounds[1])
    path = tmp_path / "invalid_window.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Frame window"):
        _MODULE.SchaefflerMotion(path, _OUTPUTS)
