# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Offline checks of the packaged Schaeffler motion: NumPy only, no simulator imports."""

import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np

_SOURCE = Path(__file__).resolve().parents[2]
_DATA = _SOURCE / "isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/data"
_SPEC = importlib.util.spec_from_file_location(
    "schaeffler_motion_loader_test", _SOURCE / "isaaclab_parallel_transmission/algorithms/rsl_rl/amp/motion_loader.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_OUTPUTS = [
    f"{side}_{joint}_revol_jnt"
    for side in ("right", "left")
    for joint in ("hip_roll", "hip_yaw", "hip_pitch", "knee_pitch", "ankle_pitch", "ankle_roll")
]


class TestSchaefflerAmpData(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((_DATA / "schaeffler_bipedal_leg_run.json").read_text(encoding="utf-8"))
        with np.load(_DATA / "schaeffler_bipedal_leg_run.npz", allow_pickle=False) as data:
            self.motion = {key: data[key] for key in data.files}
        self.loader = _MODULE.AmpMotionLoader(
            _DATA / "schaeffler_bipedal_leg_run.json",
            _OUTPUTS,
            frame_dt=0.01,
            history_length=10,
            key_body_names=["right_ankle_3_link", "left_ankle_3_link"],
        )

    def test_packaged_copy_and_explicit_column_order(self):
        self.assertEqual(
            hashlib.sha256((_DATA / "schaeffler_bipedal_leg_run.npz").read_bytes()).hexdigest(),
            "ec4eb84e3fa97af9908ef6f92bbd050acb3b2c406099b786df3b9708cec53d21",
        )
        self.assertEqual(
            self.manifest["motions"],
            [
                {
                    "file": "schaeffler_bipedal_leg_run.npz",
                    "start_frame": 64,
                    "end_frame": 155,
                    "root_height_offset": 0.17,
                }
            ],
        )
        self.assertEqual(self.manifest["root_body_index"], 0)
        self.assertEqual(self.manifest["key_body_indices"], {"right_ankle_3_link": 11, "left_ankle_3_link": 12})
        self.assertEqual(set(self.manifest["joint_names"]), set(_OUTPUTS))
        order = [self.manifest["joint_names"].index(name) for name in _OUTPUTS]
        self.assertEqual(order, [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11])

    def test_fifty_hz_motion_resampled_to_one_hundred_hz(self):
        self.assertEqual(self.loader.source_fps, [50.0])
        self.assertEqual(self.loader.clip_lengths, [181])
        self.assertEqual(self.loader.transitions.shape, (181, 390))
        self.assertTrue(np.isfinite(self.loader.transitions).all())
        frames = self.loader.transitions.reshape(181, 10, 39)
        source = self.motion["joint_pos"][64:155, [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]] * 9.0
        np.testing.assert_allclose(frames[::2, -1, :12], source, atol=1.0e-6)
        np.testing.assert_array_equal(frames[0], np.repeat(frames[0, :1], 10, axis=0))
        np.testing.assert_allclose(frames[1, -1, :12], (source[0] + source[1]) * 0.5, atol=1.0e-6)
        np.testing.assert_allclose(self.loader.source_frames[0], frames[::2, -1], atol=1e-6)
        source_velocity = self.motion["joint_vel"][64:155, [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]] * 0.05
        np.testing.assert_allclose(frames[::2, -1, 12:24], source_velocity, atol=1e-6)

    def test_root_velocity_is_link_origin_velocity(self):
        position = self.motion["body_pos_w"][:, 0].astype(np.float64)
        velocity = self.motion["body_lin_vel_w"][:, 0]
        derivative = np.gradient(position, 1.0 / 50.0, axis=0)
        np.testing.assert_allclose(derivative, velocity, atol=1.0e-5)

    def test_root_velocity_is_rotated_to_base_frame(self):
        quat = self.motion["body_quat_w"][:, 0].astype(np.float64)
        w, x, y, z = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).T
        rotation = np.stack(
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y),
            ),
            axis=-1,
        ).reshape(-1, 3, 3)
        local_velocity = np.einsum("nji,nj->ni", rotation, self.motion["body_lin_vel_w"][:, 0])
        frames = self.loader.transitions.reshape(181, 10, 39)[::2, -1]
        np.testing.assert_allclose(frames[:, 24:27], local_velocity[64:155] * 7.0, atol=2.0e-6)
        local_angular = np.einsum("nji,nj->ni", rotation, self.motion["body_ang_vel_w"][:, 0])
        np.testing.assert_allclose(frames[:, 27:30], local_angular[64:155], atol=2.0e-6)
        gravity = np.einsum("nji,j->ni", rotation, [0.0, 0.0, -1.0])
        np.testing.assert_allclose(frames[:, 30:33], gravity[64:155], atol=1e-6)
        relative_feet = self.motion["body_pos_w"][:, [11, 12]] - self.motion["body_pos_w"][:, :1]
        local_feet = np.einsum("nji,nkj->nki", rotation, relative_feet)
        np.testing.assert_allclose(frames[:, 33:], local_feet[64:155].reshape(91, 6), atol=1e-6)
        self.assertGreater(local_velocity[:, 0].mean(), 2.0)

    def test_running_window_matches_forward_speed_and_height_band(self):
        quat = self.motion["body_quat_w"][64:155, 0].astype(np.float64)
        w, x, y, z = (quat / np.linalg.norm(quat, axis=-1, keepdims=True)).T
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        velocity = self.motion["body_lin_vel_w"][64:155, 0]
        forward_speed = np.cos(yaw) * velocity[:, 0] + np.sin(yaw) * velocity[:, 1]
        self.assertTrue(((forward_speed >= 3.0) & (forward_speed <= 6.0)).all())
        height = self.motion["body_pos_w"][64:155, 0, 2]
        self.assertTrue(((height >= 0.9) & (height <= 1.1)).all())


if __name__ == "__main__":
    unittest.main()
