# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Named, native-rate NPZ states for Schaeffler motion replay and reference resets (NumPy only)."""

import json
from pathlib import Path

import numpy as np


class SchaefflerMotion:
    """Load one clip using the same explicit joint order and frame window as AMP.

    Root states contain link-origin pose and velocity, with WXYZ quaternions.
    Replay must use ``write_root_link_state_to_sim``, not the mixed link-pose/COM-
    velocity API. A clip may declare a constant ``root_height_offset`` in metres
    to align its recorded ground with the asset's collision soles. Joint angles,
    orientations, velocities and timestamps are never retargeted.
    """

    def __init__(self, manifest_file, joint_names, clip_index: int = 0, full_clip: bool = False):
        manifest_file = Path(manifest_file).expanduser().resolve()
        with manifest_file.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        if (
            manifest["joint_position_unit"] != "rad"
            or manifest["linear_velocity_unit"] != "m/s"
            or manifest["quaternion_order"] != "wxyz"
        ):
            raise ValueError("Replay requires radians, m/s, and WXYZ quaternions.")
        source_names = manifest["joint_names"]
        if len(set(source_names)) != len(source_names) or len(set(joint_names)) != len(joint_names):
            raise ValueError("Motion and output joint names must be unique.")
        missing = set(joint_names).difference(source_names)
        if missing:
            raise ValueError(f"Motion is missing output joints: {sorted(missing)}")
        order = [source_names.index(name) for name in joint_names]
        if not 0 <= clip_index < len(manifest["motions"]):
            raise ValueError("clip_index is outside the motion manifest.")
        entry = manifest["motions"][clip_index]
        clip = {"file": entry} if isinstance(entry, str) else entry
        self.root_height_offset = clip.get("root_height_offset", 0.0)
        if not isinstance(self.root_height_offset, (int, float)) or not np.isfinite(self.root_height_offset):
            raise ValueError("root_height_offset must be a finite distance in metres.")
        self.path = manifest_file.parent / clip["file"]
        root = manifest["root_body_index"]
        if not isinstance(root, int) or isinstance(root, bool) or root < 0:
            raise ValueError("root_body_index must be a nonnegative integer.")
        with np.load(self.path, allow_pickle=False) as data:
            fps = np.asarray(data["fps"]).reshape(-1)
            if fps.size != 1 or not np.isfinite(fps[0]) or fps[0] <= 0:
                raise ValueError("Motion fps must be one positive finite value.")
            self.fps = float(fps[0])
            positions = np.asarray(data["joint_pos"], dtype=np.float32)
            velocities = np.asarray(data["joint_vel"], dtype=np.float32)
            if positions.ndim != 2 or positions.shape[1] != len(source_names) or len(positions) < 2:
                raise ValueError("joint_pos must have at least two frames and all named columns.")
            if velocities.shape != positions.shape:
                raise ValueError("joint_vel must match joint_pos.")
            root_arrays = []
            body_count = None
            for name, width in (
                ("body_pos_w", 3),
                ("body_quat_w", 4),
                ("body_lin_vel_w", 3),
                ("body_ang_vel_w", 3),
            ):
                array = np.asarray(data[name], dtype=np.float32)
                if (
                    array.ndim != 3
                    or array.shape[0] != len(positions)
                    or array.shape[2] != width
                    or root >= array.shape[1]
                    or (body_count is not None and body_count != array.shape[1])
                ):
                    raise ValueError(f"{name} does not match motion frames/root body.")
                body_count = array.shape[1]
                root_arrays.append(array[:, root])
        if not all(np.isfinite(array).all() for array in (positions, velocities, *root_arrays)):
            raise ValueError("Replay states contain nonfinite values.")
        norms = np.linalg.norm(root_arrays[1], axis=-1, keepdims=True)
        if np.any(norms < 1.0e-8):
            raise ValueError("Root quaternions must have nonzero norm.")
        root_arrays[1] = root_arrays[1] / norms
        self.start_frame = 0 if full_clip else clip.get("start_frame", 0)
        self.end_frame = len(positions) if full_clip else clip.get("end_frame", len(positions))
        if (
            not all(
                isinstance(index, int) and not isinstance(index, bool) for index in (self.start_frame, self.end_frame)
            )
            or not 0 <= self.start_frame < self.end_frame <= len(positions)
            or self.end_frame - self.start_frame < 2
        ):
            raise ValueError("Frame window must select at least two in-bounds frames using integer bounds.")
        window = slice(self.start_frame, self.end_frame)
        self.joint_names = list(joint_names)
        self.joint_pos = positions[window][:, order].copy()
        self.joint_vel = velocities[window][:, order].copy()
        self.root_state = np.concatenate(root_arrays, axis=-1)[window].copy()
        self.root_state[:, 2] += self.root_height_offset
        self.frame_dt = 1.0 / self.fps
        self.num_frames = len(self.joint_pos)
