# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NumPy-only AMP data tests: no simulator, Torch, YAML or RSL-RL installation required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from isaaclab_parallel_transmission.algorithms.rsl_rl.amp.motion_loader import AmpMotionLoader


class TestAmpMotionLoader(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.metadata = {
            "joint_names": ["left", "right"],
            "root_body_index": 0,
            "joint_position_unit": "rad",
            "linear_velocity_unit": "m/s",
            "quaternion_order": "wxyz",
            "motions": ["clip.npz"],
        }
        self.data = {
            "fps": np.array([2]),
            "joint_pos": np.array([[0, 10], [1, 11], [2, 12]], dtype=np.float32),
            "joint_vel": np.tile([2, 4], (3, 1)),
            "body_quat_w": np.tile([1, 0, 0, 0], (3, 1, 1)),
            "body_lin_vel_w": np.tile([1, 2, 3], (3, 1, 1)),
            "body_ang_vel_w": np.tile([0.1, 0.2, 0.3], (3, 1, 1)),
        }

    def load(self, **kwargs):
        np.savez(self.root / "clip.npz", **self.data)
        manifest = self.root / "motion.json"
        manifest.write_text(json.dumps(self.metadata), encoding="utf-8")
        options = dict(joint_names=["right", "left"], frame_dt=0.25, history_length=3)
        options.update(kwargs)
        return AmpMotionLoader(manifest, **options)

    def test_order_scaling_and_interpolation(self):
        loader = self.load()
        self.assertEqual(loader.clip_lengths, [5])
        self.assertEqual(loader.source_fps, [2.0])
        self.assertEqual(loader.transitions.shape, (5, 39))
        self.assertEqual(loader.transitions.dtype, np.float32)
        frames = loader.transitions.reshape(5, 3, 13)
        expected = [90, 0, 0.2, 0.1, 7, 14, 21, 0.1, 0.2, 0.3, 0, 0, -1]
        np.testing.assert_allclose(frames[1, -1, :2], [94.5, 4.5])
        np.testing.assert_allclose(frames[0], np.tile(expected, (3, 1)))
        np.testing.assert_allclose(frames[2, :, 0], [90, 94.5, 99])
        self.assertEqual(loader.source_frames[0].shape, (3, 13))
        np.testing.assert_allclose(loader.source_frames[0][1], frames[2, -1])

    def test_real_50fps_to_100hz_time_base(self):
        self.data["fps"] = np.array([50])
        loader = self.load(frame_dt=0.01, joint_position_scale=1.0)
        np.testing.assert_allclose(loader.transitions[:, -13], [10, 10.5, 11, 11.5, 12])
        self.assertEqual(loader.clip_lengths, [5])

    def test_inverse_root_rotation_uses_wxyz(self):
        self.data["body_quat_w"] = np.tile([2**-0.5, 0, 0, 2**-0.5], (3, 1, 1))
        self.data["body_lin_vel_w"] = np.tile([1, 0, 0], (3, 1, 1))
        loader = self.load(base_linear_velocity_scale=1.0, base_angular_velocity_scale=2.0)
        frames = loader.transitions.reshape(5, 3, 13)[:, -1]
        np.testing.assert_allclose(frames[:, 4:7], np.tile([0, -1, 0], (5, 1)), atol=1.0e-6)
        np.testing.assert_allclose(frames[:, 7:10], np.tile([0.4, -0.2, 0.6], (5, 1)), atol=1.0e-6)

    def test_gravity_and_key_bodies_use_full_root_frame_and_explicit_order(self):
        # +90 degrees about X: world gravity maps to local -Y, not -Z.
        self.data["body_quat_w"] = np.tile([2**-0.5, 2**-0.5, 0, 0], (3, 3, 1))
        self.data["body_lin_vel_w"] = np.zeros((3, 3, 3))
        self.data["body_ang_vel_w"] = np.zeros((3, 3, 3))
        self.data["body_pos_w"] = np.tile([[10, 20, 30], [11, 20, 30], [10, 20, 29]], (3, 1, 1))
        self.metadata["key_body_indices"] = {"left_foot": 1, "right_foot": 2}
        loader = self.load(key_body_names=["right_foot", "left_foot"])
        frames = loader.transitions.reshape(5, 3, 19)[:, -1]
        np.testing.assert_allclose(frames[:, 10:13], np.tile([0, -1, 0], (5, 1)), atol=1e-6)
        np.testing.assert_allclose(frames[:, 13:], np.tile([0, -1, 0, 1, 0, 0], (5, 1)), atol=1e-6)
        self.data["body_pos_w"] += [30, 40, 50]
        np.testing.assert_allclose(
            self.load(key_body_names=["right_foot", "left_foot"]).transitions, loader.transitions, atol=1e-6
        )

    def test_key_body_mapping_and_arrays_are_validated(self):
        for mapping in ({}, {"foot": -1}, {"foot": True}, {"foot": 1.5}, {"foot": 8}):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                self.metadata["key_body_indices"] = mapping
                self.data["body_pos_w"] = np.zeros((3, 1, 3))
                self.load(key_body_names=["foot"])
        self.metadata["key_body_indices"] = {"foot": 0}
        for positions in (np.zeros((2, 1, 3)), np.full((3, 1, 3), np.nan)):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                self.data["body_pos_w"] = positions
                self.load(key_body_names=["foot"])

    def test_quaternion_scale_and_sign_do_not_change_features(self):
        baseline = self.load().transitions
        self.data["body_quat_w"] = self.data["body_quat_w"] * -2
        np.testing.assert_allclose(self.load().transitions, baseline)

    def test_histories_do_not_cross_clips(self):
        second = {**self.data, "joint_pos": self.data["joint_pos"] + 100, "fps": np.array([4])}
        np.savez(self.root / "second.npz", **second)
        self.metadata["motions"].append("second.npz")
        loader = self.load()
        self.assertEqual(loader.clip_lengths, [5, 3])
        first_second_clip = loader.transitions[5].reshape(3, 13)
        np.testing.assert_allclose(first_second_clip[:, :2], np.tile([990, 900], (3, 1)))
        np.testing.assert_allclose(loader.transitions[-1, -13:-11], [1008, 918])

    def test_frame_window_is_cropped_before_resampling_and_history_padding(self):
        self.metadata["motions"] = [{"file": "clip.npz", "start_frame": 1, "end_frame": 3}]
        self.data["body_quat_w"] = np.array([[[1, 0, 0, 0]], [[2**-0.5, 0, 0, 2**-0.5]], [[1, 0, 0, 0]]])
        self.data["body_lin_vel_w"] = np.array([[[1, 2, 3]], [[2, 4, 6]], [[3, 6, 9]]])
        loader = self.load()
        self.assertEqual(loader.clip_lengths, [3])
        self.assertEqual(loader.source_fps, [2.0])
        frames = loader.transitions.reshape(3, 3, 13)[:, :, [0, 1, 4, 5, 6]]
        first = np.array([99, 9, 28, -14, 42])
        last = np.array([108, 18, 21, 42, 63])
        np.testing.assert_allclose(frames[0], np.tile(first, (3, 1)), atol=1.0e-6)
        np.testing.assert_allclose(frames[1, -1], (first + last) * 0.5, atol=1.0e-6)
        np.testing.assert_allclose(frames[-1, -1], last, atol=1.0e-6)

    def test_frame_window_defaults_and_exclusive_end(self):
        baseline = self.load().transitions
        self.metadata["motions"] = [{"file": "clip.npz"}]
        np.testing.assert_array_equal(self.load().transitions, baseline)
        self.metadata["motions"] = [{"file": "clip.npz", "end_frame": 2}]
        np.testing.assert_array_equal(self.load().transitions, baseline[:3])
        self.metadata["motions"] = [{"file": "clip.npz", "start_frame": 1}]
        loader = self.load()
        self.assertEqual(loader.clip_lengths, [3])
        np.testing.assert_array_equal(loader.transitions[:, -13:], baseline[2:, -13:])

    def test_invalid_frame_windows_are_rejected(self):
        for start, end in ((-1, 3), (0, 4), (1, 1), (2, 1), (1, 2), (0.5, 3), (0, 2.5), (True, 3), (0, None)):
            with self.subTest(start=start, end=end):
                self.metadata["motions"] = [{"file": "clip.npz", "start_frame": start, "end_frame": end}]
                with self.assertRaisesRegex(ValueError, "frame window"):
                    self.load()

    def test_single_frame_history(self):
        loader = self.load(history_length=1)
        self.assertEqual(loader.transitions.shape, (5, 13))

    def test_nonintegral_sample_interval_does_not_extend_clip(self):
        loader = self.load(frame_dt=0.3, joint_position_scale=1.0)
        self.assertEqual(loader.clip_lengths, [4])
        np.testing.assert_allclose(loader.transitions[-1, -13:-11], [11.8, 1.8])

    def test_manifest_resolves_clips_relative_to_itself(self):
        self.assertNotEqual(self.root, Path.cwd())
        self.assertEqual(self.load().transitions.shape, (5, 39))

    def test_required_names_are_checked(self):
        with self.assertRaisesRegex(ValueError, "missing required joints"):
            self.load(joint_names=["unknown"])

    def test_duplicate_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.load(joint_names=["right", "right"])
        self.metadata["joint_names"] = ["left", "left"]
        with self.assertRaisesRegex(ValueError, "unique"):
            self.load()

    def test_units_are_explicit(self):
        for field, invalid in (
            ("joint_position_unit", "degree"),
            ("linear_velocity_unit", "cm/s"),
            ("quaternion_order", "xyzw"),
        ):
            with self.subTest(field=field):
                original = self.metadata[field]
                self.metadata[field] = invalid
                with self.assertRaisesRegex(ValueError, "radians, m/s and WXYZ"):
                    self.load()
                self.metadata[field] = original

    def test_empty_motion_list_is_rejected(self):
        self.metadata["motions"] = []
        with self.assertRaisesRegex(ValueError, "at least one clip"):
            self.load()

    def test_invalid_sampling_parameters(self):
        for options in (
            {"frame_dt": 0},
            {"frame_dt": float("nan")},
            {"history_length": 0},
            {"history_length": 1.5},
            {"joint_position_scale": float("inf")},
            {"joint_velocity_scale": 0.0},
            {"base_linear_velocity_scale": -1},
            {"base_angular_velocity_scale": float("nan")},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load(**options)

    def test_invalid_motion_arrays(self):
        for field, invalid in (
            ("fps", np.array([0])),
            ("fps", np.array([float("nan")])),
            ("fps", np.array([50, 100])),
            ("joint_pos", np.zeros((3, 3))),
            ("joint_pos", np.zeros((1, 2))),
            ("joint_pos", np.full((3, 2), float("nan"))),
            ("joint_vel", np.zeros((3, 3))),
            ("joint_vel", np.full((3, 2), float("inf"))),
            ("body_quat_w", np.zeros((3, 1, 4))),
            ("body_lin_vel_w", np.zeros((2, 1, 3))),
            ("body_ang_vel_w", np.zeros((2, 1, 3))),
            ("body_ang_vel_w", np.full((3, 1, 3), float("nan"))),
        ):
            with self.subTest(field=field, shape=invalid.shape):
                original = self.data[field]
                self.data[field] = invalid
                with self.assertRaises(ValueError):
                    self.load()
                self.data[field] = original


if __name__ == "__main__":
    unittest.main()
