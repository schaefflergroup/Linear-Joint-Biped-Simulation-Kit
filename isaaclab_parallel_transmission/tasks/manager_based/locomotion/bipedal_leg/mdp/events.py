# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Schaeffler calibration randomization and closed-chain reset events."""

import itertools

import numpy as np
import torch
import warp as wp

from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul, yaw_quat

from isaaclab_parallel_transmission.tasks.common.mdp.events import (
    sync_parallel_transmission_display_joints,
)

from ..constants import TRANSMISSION_NAMES
from ..motion import SchaefflerMotion


class RandomizeJointDefaultPosition(ManagerTermBase):
    """Randomize selected output zeros in radians and refresh the action's native-unit offsets.

    Samples are relative to the original defaults, never accumulated. This changes
    the nominal pose/action calibration, not USD joint frames or linkage geometry.
    The usual ordered reset subsequently brings display rods into closure.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._joint_ids = torch.as_tensor(asset_cfg.joint_ids, device=env.device)
        self._nominal_positions = self._asset.data.default_joint_pos[:, self._joint_ids].clone()

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        asset_cfg: SceneEntityCfg,
        action_name: str,
        position_range: tuple[float, float],
    ) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        positions = self._nominal_positions[env_ids]
        positions = positions + torch.empty_like(positions).uniform_(*position_range)
        limits = self._asset.data.soft_joint_pos_limits[env_ids[:, None], self._joint_ids]
        positions.clamp_(min=limits[..., 0], max=limits[..., 1])
        self._asset.data.default_joint_pos[env_ids[:, None], self._joint_ids] = positions
        env.action_manager.get_term(action_name).refresh_default_offsets(env_ids)


class ResetFromMotion(ManagerTermBase):
    """Mix named reference states into ordinary resets, for PPO as well as AMP.

    Run after the ordinary root/output reset and before display IK/foot clearance.
    The reset hook aligns commands and native-unit targets AFTER the action and
    command managers reset. Observation histories use the normal reset padding;
    no reference actions or fabricated pre-reset histories are supplied.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        asset_cfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._joint_ids = asset_cfg.joint_ids
        self._joint_pos = None
        self._joint_vel = None
        self._root_state = None
        self._frame_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._reset_env_ids = torch.empty(0, dtype=torch.long, device=env.device)
        self._sampled_count = 0

    def __call__(
        self,
        env,
        env_ids,
        asset_cfg: SceneEntityCfg,
        motion_file: str | None,
        reference_probability: float,
        command_name: str,
    ) -> None:
        if not 0.0 <= reference_probability <= 1.0:
            raise ValueError("reference_probability must be in [0, 1].")
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        self._reset_env_ids = env_ids.clone()
        self._frame_ids[env_ids] = -1
        self._sampled_count = 0
        if motion_file is None or reference_probability == 0.0 or len(env_ids) == 0:
            return
        if self._joint_pos is None:
            motion = SchaefflerMotion(motion_file, asset_cfg.joint_names)
            self._joint_pos = torch.as_tensor(motion.joint_pos, device=env.device)
            self._joint_vel = torch.as_tensor(motion.joint_vel, device=env.device)
            self._root_state = torch.as_tensor(motion.root_state, device=env.device)
        selected = env_ids[torch.rand(len(env_ids), device=env.device) < reference_probability]
        self._sampled_count = len(selected)
        if len(selected) == 0:
            return
        limits = self._asset.data.soft_joint_pos_limits[selected][:, self._joint_ids]
        # Simulator caps are initialized before reset; the actuator's soft-speed
        # cache remains zero until the first write_data_to_sim call.
        speed_limits = self._asset.data.joint_vel_limits[selected][:, self._joint_ids]
        valid = (
            (self._joint_pos[None] >= limits[:, None, :, 0]) & (self._joint_pos[None] <= limits[:, None, :, 1])
        ).all(dim=-1)
        valid &= (self._joint_vel[None].abs() <= speed_limits[:, None]).all(dim=-1)
        available = valid.any(dim=1)
        selected = selected[available]
        if len(selected) == 0:
            return
        frames = torch.multinomial(valid[available].float(), 1).squeeze(1)
        self._frame_ids[selected] = frames
        state = self._root_state[frames].clone()
        # Retain the ordinary reset's horizontal location/heading, rotating both
        # reference orientation and world-frame velocities by the same yaw delta.
        data = self._asset.data
        rotation = quat_mul(yaw_quat(data.root_quat_w[selected]), quat_conjugate(yaw_quat(state[:, 3:7])))
        state[:, :2] = data.root_pos_w[selected, :2]
        state[:, 2] += env.scene.env_origins[selected, 2]
        state[:, 3:7] = quat_mul(rotation, state[:, 3:7])
        state[:, 7:10] = quat_apply(rotation, state[:, 7:10])
        state[:, 10:13] = quat_apply(rotation, state[:, 10:13])
        self._asset.write_root_link_state_to_sim(state, env_ids=selected)
        self._asset.write_joint_state_to_sim(
            self._joint_pos[frames], self._joint_vel[frames], joint_ids=self._joint_ids, env_ids=selected
        )

    def reset(self, env_ids=None) -> None:
        if len(self._reset_env_ids) == 0:
            return
        selected = self._reset_env_ids[self._frame_ids[self._reset_env_ids] >= 0]
        if len(selected) > 0:
            frames = self._frame_ids[selected]
            data = self._asset.data
            # The following clearance event can reject a pose and restore the
            # nominal state. Do not label that fallback as a reference reset.
            retained = torch.isclose(data.joint_pos[selected][:, self._joint_ids], self._joint_pos[frames]).all(dim=1)
            retained &= torch.isclose(data.joint_vel[selected][:, self._joint_ids], self._joint_vel[frames]).all(dim=1)
            self._frame_ids[selected[~retained]] = -1
            selected = selected[retained]
        if len(selected) > 0:
            command = self._env.command_manager.get_term(self.cfg.params["command_name"])
            velocity = quat_apply_inverse(yaw_quat(data.root_quat_w[selected]), data.root_link_lin_vel_w[selected])
            command.vel_command_b[selected, 0] = velocity[:, 0].clamp(*command.cfg.ranges.lin_vel_x)
            command.is_standing_env[selected] = False
            # Full displays already hold their solved state. Linear drives need
            # metres in their command slots, not the physical output angles.
            targets = data.joint_pos.clone()
            for actuator in self._asset.actuators.values():
                if getattr(actuator.cfg, "command_mode", None) == "linear_position":
                    targets[:, actuator.joint_indices], _ = actuator.compute_control_state(
                        data.joint_pos[:, actuator.joint_indices]
                    )
            self._asset.set_joint_position_target(targets[selected], env_ids=selected)
            self._asset.set_joint_velocity_target(
                torch.zeros_like(data.joint_vel[selected][:, self._joint_ids]),
                joint_ids=self._joint_ids,
                env_ids=selected,
            )
        count = len(self._reset_env_ids)
        self._env.extras.setdefault("log", {}).update(
            {
                "Reset/reference_fraction": len(selected) / count,
                "Reset/reference_rejected_fraction": (self._sampled_count - len(selected)) / count,
            }
        )
        self._reset_env_ids = self._reset_env_ids[:0]


def reset_bipedal_leg_displays(
    env,
    env_ids: torch.Tensor | None,
    asset_name: str = "robot",
    actuator_names: tuple[str, ...] = TRANSMISSION_NAMES,
) -> None:
    """Recompute display state after resetting outputs, including resets within the same simulation tick."""
    asset = env.scene[asset_name]
    indices = slice(None) if env_ids is None else env_ids
    cache = getattr(env, "_parallel_transmission_observation_cache", {})
    for actuator_name in actuator_names:
        # Reset may change measured joints without advancing the observation cache's clock token.
        cache.pop((asset_name, actuator_name), None)
        sync_parallel_transmission_display_joints(env, env_ids, asset_name, actuator_name)
        actuator = asset.actuators[actuator_name]
        if actuator.display_joint_names:
            joint_ids, _ = asset.find_joints(actuator.display_joint_names, preserve_order=True)
            _, position, velocity = actuator.get_display_joint_state()
            asset.write_joint_state_to_sim(position[indices], velocity[indices], joint_ids=joint_ids, env_ids=env_ids)


def _collision_box_corners(body: Usd.Prim) -> np.ndarray:
    """Bound enabled collision geometry in the link frame, including importer collision Xforms."""
    cache = UsdGeom.XformCache()
    body_inverse = cache.GetLocalToWorldTransform(body).GetInverse()
    bounds = []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Boundable):
            continue
        owner = prim
        while owner != body and not owner.HasAPI(UsdPhysics.CollisionAPI):
            owner = owner.GetParent()
        if not owner.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get():
            continue
        if prim.IsA(UsdGeom.Mesh):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        else:
            extent = UsdGeom.Boundable.ComputeExtentFromPlugins(UsdGeom.Boundable(prim), Usd.TimeCode.Default())
            points = np.asarray(list(itertools.product(*zip(*extent))))
        transform = np.asarray(cache.GetLocalToWorldTransform(prim) * body_inverse)
        points = points @ transform[:3, :3] + transform[3, :3]
        bounds.append((points.min(axis=0), points.max(axis=0)))
    if not bounds:
        raise ValueError(f"No enabled foot collision geometry found under '{body.GetPath()}'.")
    lower = np.min([bound[0] for bound in bounds], axis=0)
    upper = np.max([bound[1] for bound in bounds], axis=0)
    return np.asarray(list(itertools.product(*zip(lower, upper))), dtype=np.float32)


@wp.kernel
def _terrain_height_bound(
    mesh: wp.uint64,
    points: wp.array(dtype=wp.vec3),
    indices: wp.array(dtype=wp.int32),
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
    heights: wp.array(dtype=wp.float32),
):
    """Upper-bound every terrain triangle overlapping the projected foot box, not just ray samples."""
    i = wp.tid()
    query = wp.mesh_query_aabb(
        mesh, wp.vec3(lower[i][0], lower[i][1], -1.0e6), wp.vec3(upper[i][0], upper[i][1], 1.0e6)
    )
    face = int(0)
    height = -wp.inf
    while wp.mesh_query_aabb_next(query, face):
        for vertex in range(3):
            height = wp.max(height, points[indices[3 * face + vertex]][2])
    heights[i] = height


class ResetRootHeightForFootClearance(ManagerTermBase):
    """Lift only reset environments to clear the feet, without advancing physics.

    Foot boxes conservatively bound the USD collision geometry, including foot tilt.
    Generated terrain uses the height scanner's static mesh, not its cached ray hits
    or the environment origin. A rejected pose gets one nominal-pose retry; an
    unsafe nominal pose raises an error instead of silently applying a large lift.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0.0 <= cfg.params["min_clearance"] <= cfg.params["max_lift"]:
            raise ValueError("Reset clearance must satisfy 0 <= min_clearance <= max_lift.")
        asset_cfg = cfg.params["asset_cfg"]
        self._asset = env.scene[asset_cfg.name]
        self._body_ids = asset_cfg.body_ids
        robot_prim = sim_utils.find_first_matching_prim(self._asset.cfg.prim_path, stage=env.scene.stage)
        self._corners = torch.as_tensor(
            np.stack([_collision_box_corners(robot_prim.GetChild(name)) for name in asset_cfg.body_names]),
            device=env.device,
        )
        terrain = env.scene["terrain"]
        self._terrain_mesh = None
        if terrain.cfg.terrain_type != "plane":
            self._terrain_mesh = env.scene["height_scanner"].meshes[terrain.cfg.prim_path]
        self._display_actuator_names = tuple(
            name for name, actuator in self._asset.actuators.items() if getattr(actuator, "display_joint_names", ())
        )
        self._metrics = {}

    def __call__(self, env, env_ids, asset_cfg: SceneEntityCfg, min_clearance: float, max_lift: float) -> None:
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        if len(env_ids) == 0:
            return
        clearance = self._clearance(env_ids)
        lift = (min_clearance - clearance).clamp_min(0.0)
        fallback = ~torch.isfinite(clearance) | (lift > max_lift) | ~self._display_valid(env_ids)
        if fallback.any():
            self._restore_nominal_pose(env_ids[fallback], asset_cfg.name)
            clearance[fallback] = self._clearance(env_ids[fallback])
            lift = (min_clearance - clearance).clamp_min(0.0)
        unsafe = ~torch.isfinite(clearance) | (lift > max_lift) | ~self._display_valid(env_ids)
        if unsafe.any():
            raise RuntimeError(
                f"Unsafe Schaeffler reset in environments {env_ids[unsafe].tolist()}: "
                "nominal pose has invalid display IK,"
                f" missing terrain, or needs more than {max_lift:g} m lift. Inspect the pose, colliders and terrain."
            )
        corrected = lift > 0.0
        if corrected.any():
            root_pose = self._asset.data.root_link_pose_w[env_ids[corrected]].clone()
            root_pose[:, 2] += lift[corrected]
            self._asset.write_root_pose_to_sim(root_pose, env_ids=env_ids[corrected])
        # This read refreshes FK after root/joint writes, also during automatic resets.
        after = self._clearance(env_ids)
        if not torch.all(torch.isfinite(after) & (after >= min_clearance - 1.0e-5)):
            raise RuntimeError("Schaeffler reset foot clearance failed after the root-height correction.")
        self._metrics = {
            "Reset/foot_clearance_min_m": after.min().item(),
            "Reset/root_lift_mean_m": lift.mean().item(),
            "Reset/root_lift_max_m": lift.max().item(),
            "Reset/root_lift_fraction": corrected.float().mean().item(),
            "Reset/nominal_pose_fallback_fraction": fallback.float().mean().item(),
        }

    def reset(self, env_ids=None) -> None:
        # ManagerBasedRLEnv creates extras['log'] AFTER applying reset events.
        # Publish here, when EventManager.reset calls the class terms, so metrics survive.
        self._env.extras.setdefault("log", {}).update(self._metrics)
        self._metrics = {}

    def _clearance(self, env_ids: torch.Tensor) -> torch.Tensor:
        # ArticulationData invalidates this buffer on writes and updates PhysX FK on access.
        poses = self._asset.data.body_link_pose_w[env_ids[:, None], self._body_ids]
        corners = self._corners.unsqueeze(0).expand(len(env_ids), -1, -1, -1)
        world = quat_apply(poses[..., 3:].unsqueeze(2).expand(-1, -1, 8, -1), corners) + poses[..., :3].unsqueeze(2)
        lower, upper = world.amin(dim=2), world.amax(dim=2)
        if self._terrain_mesh is None:
            return lower[..., 2].amin(dim=1)  # TerrainImporter plane is at world Z = 0.
        heights = torch.empty(lower.shape[:2], device=self.device)
        mesh = self._terrain_mesh
        wp.launch(
            _terrain_height_bound,
            dim=heights.numel(),
            inputs=[
                mesh.id,
                mesh.points,
                mesh.indices,
                wp.from_torch(lower.reshape(-1, 3).contiguous(), dtype=wp.vec3),
                wp.from_torch(upper.reshape(-1, 3).contiguous(), dtype=wp.vec3),
                wp.from_torch(heights.flatten()),
            ],
            device=mesh.device,
            stream=wp.stream_from_torch(heights.device) if heights.is_cuda else None,
        )
        # A missing mesh intersection gives -inf, which the caller rejects (never a zero-height fallback).
        return (lower[..., 2] - heights).amin(dim=1).masked_fill(~torch.isfinite(heights).all(dim=1), float("nan"))

    def _display_valid(self, env_ids: torch.Tensor) -> torch.Tensor:
        valid = torch.ones(len(env_ids), dtype=torch.bool, device=self.device)
        for name in self._display_actuator_names:
            valid &= self._asset.actuators[name].display_joint_ik_valid[env_ids].all(dim=-1)
        return valid

    def _restore_nominal_pose(self, env_ids: torch.Tensor, asset_name: str) -> None:
        asset = self._asset
        state = asset.data.default_root_state[env_ids].clone()
        state[:, :3] += self._env.scene.env_origins[env_ids]
        asset.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
        asset.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)
        positions, velocities = asset.data.default_joint_pos[env_ids], asset.data.default_joint_vel[env_ids]
        asset.write_joint_state_to_sim(positions, velocities, env_ids=env_ids)
        asset.set_joint_position_target(positions, env_ids=env_ids)
        asset.set_joint_velocity_target(velocities, env_ids=env_ids)
        if self._display_actuator_names:
            reset_bipedal_leg_displays(self._env, env_ids, asset_name, self._display_actuator_names)
