# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2025-2026, Shenzhen Zhongqing Robot Technology Co., Ltd. (EngineAI).
# Adapted from engineai_amp. See LICENSE.engineai.

"""Load named, time-aligned AMP features without importing Torch or Isaac Sim."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np


class AmpMotionLoader:
    """Build expert histories from NPZ clips described by a JSON manifest.

    The manifest supplies ``joint_names``, ``root_body_index``, the units
    ``joint_position_unit=rad`` and ``linear_velocity_unit=m/s``,
    ``quaternion_order=wxyz``, and a nonempty ``motions`` list. Entries are file
    names or objects with ``file`` and optional zero-based ``start_frame`` and
    exclusive ``end_frame`` bounds. Omitted bounds select the full source clip.
    Each NPZ supplies ``fps``, joint positions/velocities (rad, rad/s), body
    quaternions and linear/angular velocities (m/s, rad/s). Key-body positions
    require ``body_pos_w`` and an explicit ``key_body_indices`` manifest map.
    No implicit left/right permutation or sign correction is performed.

    Features are linearly resampled at ``frame_dt``. Joint angles are bounded
    revolute coordinates, not wrapped headings. At each clip's beginning,
    histories repeat that clip's first frame, matching environment reset
    padding. They never cross clip boundaries or wrap a nonperiodic motion.
    """

    def __init__(
        self,
        motion_file: str | Path,
        joint_names: Sequence[str],
        frame_dt: float,
        history_length: int = 10,
        joint_position_scale: float = 9.0,
        base_linear_velocity_scale: float = 7.0,
        joint_velocity_scale: float = 0.05,
        base_angular_velocity_scale: float = 1.0,
        key_body_names: Sequence[str] = (),
    ):
        if not math.isfinite(frame_dt) or frame_dt <= 0:
            raise ValueError("frame_dt must be finite and positive.")
        if not isinstance(history_length, int) or history_length < 1:
            raise ValueError("history_length must be a positive integer.")
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("joint_names must be nonempty and unique.")
        if not all(
            math.isfinite(scale) and scale > 0
            for scale in (
                joint_position_scale,
                joint_velocity_scale,
                base_linear_velocity_scale,
                base_angular_velocity_scale,
            )
        ):
            raise ValueError("AMP feature scales must be finite and positive.")
        if len(set(key_body_names)) != len(key_body_names):
            raise ValueError("AMP key_body_names must be unique.")

        manifest_path = Path(motion_file).expanduser().resolve()
        with manifest_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if (
            manifest["joint_position_unit"] != "rad"
            or manifest["linear_velocity_unit"] != "m/s"
            or manifest["quaternion_order"] != "wxyz"
        ):
            raise ValueError("AMP motions require radians, m/s and WXYZ quaternions.")
        source_names = manifest["joint_names"]
        if len(set(source_names)) != len(source_names):
            raise ValueError("Motion joint names must be unique.")
        missing = set(joint_names).difference(source_names)
        if missing:
            raise ValueError(f"Motion is missing required joints: {sorted(missing)}")
        order = [source_names.index(name) for name in joint_names]
        root_body = manifest["root_body_index"]
        if not isinstance(root_body, int) or root_body < 0:
            raise ValueError("root_body_index must be a nonnegative integer.")
        if not manifest["motions"]:
            raise ValueError("The motion manifest must contain at least one clip.")
        body_map = manifest.get("key_body_indices", {})
        if any(name not in body_map for name in key_body_names):
            raise ValueError("Motion manifest is missing required key_body_indices.")
        body_indices = [body_map[name] for name in key_body_names]
        if any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in body_indices):
            raise ValueError("key_body_indices must be nonnegative integers.")

        self.frame_dt = frame_dt
        self.frame_dim = 2 * len(joint_names) + 9 + 3 * len(key_body_names)
        self.history_length = history_length
        self.clip_lengths: list[int] = []
        self.source_fps: list[float] = []
        self.source_frames: list[np.ndarray] = []
        """Native-rate frames for continuous-time expert sampling without crossing clip boundaries."""
        histories = []
        for motion in manifest["motions"]:
            clip = {"file": motion} if isinstance(motion, str) else motion
            path = manifest_path.parent / clip["file"]
            with np.load(path, allow_pickle=False) as data:
                fps_data = np.asarray(data["fps"]).reshape(-1)
                if fps_data.size != 1 or not np.isfinite(fps_data[0]) or fps_data[0] <= 0:
                    raise ValueError(f"{path}: fps must be a single positive finite value.")
                fps = float(fps_data[0])
                positions = np.asarray(data["joint_pos"], dtype=np.float64)
                joint_velocities = np.asarray(data["joint_vel"], dtype=np.float64)
                quaternions = np.asarray(data["body_quat_w"], dtype=np.float64)
                velocities = np.asarray(data["body_lin_vel_w"], dtype=np.float64)
                angular_velocities = np.asarray(data["body_ang_vel_w"], dtype=np.float64)
                body_positions = np.asarray(data["body_pos_w"], dtype=np.float64) if body_indices else None

            if positions.ndim != 2 or positions.shape[1] != len(source_names) or positions.shape[0] < 2:
                raise ValueError(f"{path}: joint_pos must contain at least two frames and all named joint columns.")
            frame_count = positions.shape[0]
            if (
                quaternions.ndim != 3
                or quaternions.shape[0] != frame_count
                or quaternions.shape[2] != 4
                or root_body >= quaternions.shape[1]
                or velocities.shape != (*quaternions.shape[:2], 3)
                or angular_velocities.shape != velocities.shape
                or joint_velocities.shape != positions.shape
            ):
                raise ValueError(f"{path}: body quaternion/velocity shapes do not match the motion frames.")
            if body_indices and (max(body_indices) >= quaternions.shape[1] or body_positions.shape != velocities.shape):
                raise ValueError(f"{path}: key-body positions/indices do not match the motion bodies.")
            root_quat = quaternions[:, root_body]
            root_vel = velocities[:, root_body]
            if not all(
                np.isfinite(array).all()
                for array in (positions, joint_velocities, root_quat, root_vel, angular_velocities[:, root_body])
            ) or (body_indices and not np.isfinite(body_positions[:, [root_body, *body_indices]]).all()):
                raise ValueError(f"{path}: motion features contain nonfinite values.")
            norm = np.linalg.norm(root_quat, axis=-1, keepdims=True)
            if np.any(norm < 1.0e-8):
                raise ValueError(f"{path}: root quaternions must have nonzero norm.")
            root_quat = root_quat / norm

            def to_root_frame(vectors):
                vector = -root_quat[:, 1:]
                cross = 2.0 * np.cross(vector, vectors)
                return vectors + root_quat[:, :1] * cross + np.cross(vector, cross)

            features = [
                positions[:, order] * joint_position_scale,
                joint_velocities[:, order] * joint_velocity_scale,
                to_root_frame(root_vel) * base_linear_velocity_scale,
                to_root_frame(angular_velocities[:, root_body]) * base_angular_velocity_scale,
                to_root_frame(np.broadcast_to([0.0, 0.0, -1.0], root_vel.shape)),
            ]
            features.extend(
                to_root_frame(body_positions[:, index] - body_positions[:, root_body]) for index in body_indices
            )
            features = np.concatenate(features, axis=-1)
            start_frame = clip.get("start_frame", 0)
            end_frame = clip.get("end_frame", frame_count)
            if (
                not all(isinstance(index, int) and not isinstance(index, bool) for index in (start_frame, end_frame))
                or not 0 <= start_frame < end_frame <= frame_count
                or end_frame - start_frame < 2
            ):
                raise ValueError(
                    f"{path}: frame window must select at least two in-bounds frames using integer bounds."
                )
            # Crop before interpolation and history padding, preserving the source frame rate.
            features = features[start_frame:end_frame]
            self.source_frames.append(features.astype(np.float32))
            frame_count = len(features)
            duration = (frame_count - 1) / fps
            times = np.arange(math.floor(duration / frame_dt + 1.0e-8) + 1) * frame_dt
            source_times = np.arange(frame_count) / fps
            frames = np.column_stack(
                [np.interp(times, source_times, features[:, column]) for column in range(self.frame_dim)]
            ).astype(np.float32)
            indices = np.maximum(np.arange(len(frames))[:, None] + np.arange(1 - history_length, 1)[None, :], 0)
            histories.append(frames[indices].reshape(len(frames), -1))
            self.clip_lengths.append(len(frames))
            self.source_fps.append(fps)

        self.transitions = np.concatenate(histories, axis=0)
        """Float32 bank of flattened oldest-to-newest histories, one per resampled frame."""
