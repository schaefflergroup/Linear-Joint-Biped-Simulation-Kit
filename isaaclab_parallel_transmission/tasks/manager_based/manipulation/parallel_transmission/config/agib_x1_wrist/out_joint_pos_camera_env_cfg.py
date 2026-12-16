# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Output-joint position Agib X1 wrist config with RGB recording cameras."""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import torch
from torchvision.utils import save_image

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import Camera, CameraCfg, RayCasterCamera, TiledCamera
from isaaclab.utils import configclass
from isaaclab.utils.assets import NVIDIA_NUCLEUS_DIR

from . import out_joint_pos_env_cfg

WRIST_CAMERA_HEIGHT = 480
WRIST_CAMERA_WIDTH = 320
WRIST_CAMERA_UPDATE_PERIOD = 0.1
WRIST_CAMERA_SAVE_EVERY_N_STEPS = 1
WRIST_CAMERA_SAVE_ENV_IDS = (0,)

WRIST_CAMERA_TARGET = (0.0, 0.2, -0.05)
WRIST_FRONT_CAMERA_POS = (0.12, 0.2, -0.05)
WRIST_LEFT_CAMERA_POS = (0.0, 0.32, -0.05)
WRIST_CORNER_CAMERA_POS = (0.09, 0.28, -0.05)

WRIST_CAMERA_SPAWN_CFG = sim_utils.PinholeCameraCfg(
    focal_length=18.0,
    focus_distance=400.0,
    horizontal_aperture=20.955,
    clipping_range=(0.02, 3.0),
)


def _normalize3(vector: tuple[float, float, float]) -> tuple[float, float, float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 1.0e-12:
        raise ValueError(f"Cannot normalize near-zero vector: {vector}")
    return tuple(value / norm for value in vector)


def _cross3(
    lhs: tuple[float, float, float],
    rhs: tuple[float, float, float],
) -> tuple[float, float, float]:
    return (
        lhs[1] * rhs[2] - lhs[2] * rhs[1],
        lhs[2] * rhs[0] - lhs[0] * rhs[2],
        lhs[0] * rhs[1] - lhs[1] * rhs[0],
    )


def _quat_from_matrix(matrix: tuple[tuple[float, float, float], ...]) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a quaternion in wxyz order."""

    m00, m01, m02 = matrix[0]
    m10, m11, m12 = matrix[1]
    m20, m21, m22 = matrix[2]

    trace = m00 + m11 + m22
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        return (
            0.25 * scale,
            (m21 - m12) / scale,
            (m02 - m20) / scale,
            (m10 - m01) / scale,
        )

    if m00 > m11 and m00 > m22:
        scale = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        return (
            (m21 - m12) / scale,
            0.25 * scale,
            (m01 + m10) / scale,
            (m02 + m20) / scale,
        )

    if m11 > m22:
        scale = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        return (
            (m02 - m20) / scale,
            (m01 + m10) / scale,
            0.25 * scale,
            (m12 + m21) / scale,
        )

    scale = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
    return (
        (m10 - m01) / scale,
        (m02 + m20) / scale,
        (m12 + m21) / scale,
        0.25 * scale,
    )


def _look_at_quat_world(
    camera_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[float, float, float, float]:
    """Return a world-convention camera quaternion looking from camera_pos to target_pos."""

    x_axis = _normalize3(tuple(target_pos[index] - camera_pos[index] for index in range(3)))
    y_axis = _cross3(up, x_axis)
    if sum(value * value for value in y_axis) <= 1.0e-12:
        y_axis = _cross3((0.0, 1.0, 0.0), x_axis)
    y_axis = _normalize3(y_axis)
    z_axis = _normalize3(_cross3(x_axis, y_axis))

    rotation = (
        (x_axis[0], y_axis[0], z_axis[0]),
        (x_axis[1], y_axis[1], z_axis[1]),
        (x_axis[2], y_axis[2], z_axis[2]),
    )
    return _quat_from_matrix(rotation)


def _save_camera_batch_as_png(
    images: torch.Tensor,
    data_type: str,
    image_path: str,
    env: ManagerBasedEnv,
    env_ids: Sequence[int] | None = WRIST_CAMERA_SAVE_ENV_IDS,
) -> None:
    """Save a batch of camera tensors using the filename pattern expected by images_to_mp4.py."""

    if images is None or not isinstance(images, torch.Tensor):
        return
    if images.numel() == 0 or any(dim == 0 for dim in images.shape):
        return

    batch_size = images.shape[0]
    if env_ids is None:
        selected_env_ids = list(range(batch_size))
    else:
        selected_env_ids = [int(env_id) for env_id in env_ids if 0 <= int(env_id) < batch_size]
    if len(selected_env_ids) == 0:
        return

    image_dir = os.path.dirname(image_path)
    if image_dir:
        os.makedirs(image_dir, exist_ok=True)

    images_to_save = images.detach()[selected_env_ids].clone()

    if images_to_save.ndim == 4:
        if data_type == "rgb" and images_to_save.shape[-1] == 4:
            images_to_save = images_to_save[..., :3]
        images_to_save = images_to_save.permute(0, 3, 1, 2)
    elif images_to_save.ndim == 3:
        images_to_save = images_to_save.unsqueeze(1)

    if images_to_save.dtype == torch.uint8:
        images_to_save = images_to_save.float() / 255.0
    else:
        images_to_save = images_to_save.float()

    total_successes = 0
    if hasattr(env, "recorder_manager") and env.recorder_manager is not None:
        total_successes = env.recorder_manager.exported_successful_episode_count

    for image_index, env_id in enumerate(selected_env_ids):
        filename = (
            f"{image_path}_{data_type}_env_{env_id}_trial_{total_successes}_step_{env.common_step_counter:06d}.png"
        )
        save_image(images_to_save[image_index], filename)


def _make_dummy_camera_output(
    env: ManagerBasedEnv,
    data_type: str,
    height: int,
    width: int,
    normalize: bool,
) -> torch.Tensor:
    if data_type == "rgb":
        dtype = torch.float32 if normalize else torch.uint8
        return torch.zeros((env.num_envs, height, width, 3), device=env.device, dtype=dtype)

    return torch.zeros((env.num_envs, height, width, 1), device=env.device, dtype=torch.float32)


def wrist_camera_image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    data_type: str = "rgb",
    normalize: bool = True,
    save_image_to_file: bool = True,
    image_path: str = "camera_outputs/wrist_camera",
    save_every_n_steps: int = WRIST_CAMERA_SAVE_EVERY_N_STEPS,
    save_env_ids: Sequence[int] | None = WRIST_CAMERA_SAVE_ENV_IDS,
    height: int = WRIST_CAMERA_HEIGHT,
    width: int = WRIST_CAMERA_WIDTH,
) -> torch.Tensor:
    """Read one wrist camera stream and optionally save PNG frames."""

    step = int(getattr(env, "common_step_counter", 0))
    if step <= 0:
        return _make_dummy_camera_output(
            env=env,
            data_type=data_type,
            height=height,
            width=width,
            normalize=normalize,
        )

    sensor: Camera | TiledCamera | RayCasterCamera = env.scene.sensors[sensor_cfg.name]

    try:
        output = sensor.data.output
        if data_type not in output:
            print(f"[WRIST CAMERA WARN] data_type '{data_type}' not found for sensor '{sensor_cfg.name}'.")
            return _make_dummy_camera_output(
                env=env,
                data_type=data_type,
                height=height,
                width=width,
                normalize=normalize,
            )

        images = output[data_type]
        if images is None or images.numel() == 0 or any(dim == 0 for dim in images.shape):
            print(f"[WRIST CAMERA WARN] Empty output for sensor '{sensor_cfg.name}', data_type '{data_type}'.")
            return _make_dummy_camera_output(
                env=env,
                data_type=data_type,
                height=height,
                width=width,
                normalize=normalize,
            )

    except Exception as exc:
        print(
            f"[WRIST CAMERA WARN] Failed to read camera '{sensor_cfg.name}' "
            f"data_type '{data_type}' at step={step}: {repr(exc)}."
        )
        return _make_dummy_camera_output(
            env=env,
            data_type=data_type,
            height=height,
            width=width,
            normalize=normalize,
        )

    if normalize and data_type == "rgb":
        images = images.float() / 255.0

    if save_image_to_file and (save_every_n_steps <= 1 or step % save_every_n_steps == 0):
        _save_camera_batch_as_png(
            images=images,
            data_type=data_type,
            image_path=image_path,
            env=env,
            env_ids=save_env_ids,
        )

    return images


@configclass
class AgibX1WristCameraObsCfg(ObsGroup):
    """Three RGB wrist camera streams saved as PNG files."""

    front_rgb = ObsTerm(
        func=wrist_camera_image,
        params={
            "sensor_cfg": SceneEntityCfg("front_wrist_cam"),
            "data_type": "rgb",
            "normalize": True,
            "save_image_to_file": True,
            "image_path": "camera_outputs/wrist_front",
            "save_every_n_steps": WRIST_CAMERA_SAVE_EVERY_N_STEPS,
            "save_env_ids": WRIST_CAMERA_SAVE_ENV_IDS,
        },
    )

    left_rgb = ObsTerm(
        func=wrist_camera_image,
        params={
            "sensor_cfg": SceneEntityCfg("left_wrist_cam"),
            "data_type": "rgb",
            "normalize": True,
            "save_image_to_file": True,
            "image_path": "camera_outputs/wrist_left",
            "save_every_n_steps": WRIST_CAMERA_SAVE_EVERY_N_STEPS,
            "save_env_ids": WRIST_CAMERA_SAVE_ENV_IDS,
        },
    )

    corner_rgb = ObsTerm(
        func=wrist_camera_image,
        params={
            "sensor_cfg": SceneEntityCfg("corner_wrist_cam"),
            "data_type": "rgb",
            "normalize": True,
            "save_image_to_file": True,
            "image_path": "camera_outputs/wrist_corner",
            "save_every_n_steps": WRIST_CAMERA_SAVE_EVERY_N_STEPS,
            "save_env_ids": WRIST_CAMERA_SAVE_ENV_IDS,
        },
    )

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = False


@configclass
class ParallelTransmissionAgibX1WristOutJointPosCameraEnvCfg(
    out_joint_pos_env_cfg.ParallelTransmissionAgibX1WristOutJointPosEnvCfg
):
    """Agib X1 wrist output-joint position showcase with three RGB recording cameras."""

    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.num_envs = 1

        self.scene.environment_light = AssetBaseCfg(
            prim_path="/World/EnvironmentLight",
            spawn=sim_utils.DomeLightCfg(
                intensity=2500.0,
                color=(1.0, 1.0, 1.0),
                texture_file=f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/Studio/studio_4spotlights.exr",
            ),
        )

        self.observations.wrist_cameras = AgibX1WristCameraObsCfg()

        self.scene.front_wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/WristFrontCamera",
            update_period=WRIST_CAMERA_UPDATE_PERIOD,
            height=WRIST_CAMERA_HEIGHT,
            width=WRIST_CAMERA_WIDTH,
            data_types=["rgb"],
            spawn=WRIST_CAMERA_SPAWN_CFG,
            offset=CameraCfg.OffsetCfg(
                pos=WRIST_FRONT_CAMERA_POS,
                rot=_look_at_quat_world(WRIST_FRONT_CAMERA_POS, WRIST_CAMERA_TARGET),
                convention="world",
            ),
        )

        self.scene.left_wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/WristLeftCamera",
            update_period=WRIST_CAMERA_UPDATE_PERIOD,
            height=WRIST_CAMERA_HEIGHT,
            width=WRIST_CAMERA_WIDTH,
            data_types=["rgb"],
            spawn=WRIST_CAMERA_SPAWN_CFG,
            offset=CameraCfg.OffsetCfg(
                pos=WRIST_LEFT_CAMERA_POS,
                rot=_look_at_quat_world(WRIST_LEFT_CAMERA_POS, WRIST_CAMERA_TARGET),
                convention="world",
            ),
        )

        self.scene.corner_wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/WristCornerCamera",
            update_period=WRIST_CAMERA_UPDATE_PERIOD,
            height=WRIST_CAMERA_HEIGHT,
            width=WRIST_CAMERA_WIDTH,
            data_types=["rgb"],
            spawn=WRIST_CAMERA_SPAWN_CFG,
            offset=CameraCfg.OffsetCfg(
                pos=WRIST_CORNER_CAMERA_POS,
                rot=_look_at_quat_world(WRIST_CORNER_CAMERA_POS, WRIST_CAMERA_TARGET),
                convention="world",
            ),
        )


@configclass
class ParallelTransmissionAgibX1WristOutJointPosCameraEnvCfg_PLAY(
    ParallelTransmissionAgibX1WristOutJointPosCameraEnvCfg
):
    """Small-scene Agib X1 wrist output-joint position camera showcase for interactive use."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 1
        self.scene.env_spacing = 1.0
        self.scene.clone_in_fabric = False
