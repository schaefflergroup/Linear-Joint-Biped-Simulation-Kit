# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Kinematically replay Schaeffler NPZ motion with closed-chain display rods, without training or physics steps."""

import time
from types import SimpleNamespace


def replay_motion(app, args):
    """Task replay entry point called by the generic launcher with parsed playback options."""
    import numpy as np
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene

    from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg import SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES

    from .config.rotary_env_cfg import SchaefflerSceneCfg
    from .constants import DEFAULT_MOTION_FILE, TRANSMISSION_NAMES
    from .mdp.events import reset_bipedal_leg_displays
    from .motion import SchaefflerMotion

    motion = SchaefflerMotion(
        args.motion_file or DEFAULT_MOTION_FILE,
        SCHAEFFLER_BIPEDAL_LEG_OUTPUT_JOINT_NAMES,
        args.clip_index,
        args.full_clip,
    )
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=args.device, dt=motion.frame_dt))
    scene_cfg = SchaefflerSceneCfg(num_envs=1, env_spacing=3.0)
    scene_cfg.contact_forces = None
    scene_cfg.robot.spawn.activate_contact_sensors = False
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    robot = scene["robot"]
    joint_ids, names = robot.find_joints(motion.joint_names, preserve_order=True)
    if names != motion.joint_names:
        raise ValueError("Robot outputs do not match the motion joint mapping.")
    root_states = torch.as_tensor(motion.root_state, device=sim.device).clone()
    # Centre XY for viewing; SchaefflerMotion has applied the manifest's ground-height calibration.
    root_states[:, :2] -= root_states[0, :2].clone()
    root_states[:, :3] += scene.env_origins[0]
    joint_positions = torch.as_tensor(motion.joint_pos, device=sim.device)
    joint_velocities = torch.as_tensor(motion.joint_vel, device=sim.device)
    limits = robot.data.joint_pos_limits[0, joint_ids]
    outside = ((joint_positions < limits[:, 0]) | (joint_positions > limits[:, 1])).any(dim=0)
    if outside.any():
        print(f"[WARN] Recorded angles exceed USD limits: {[names[i] for i in outside.nonzero().flatten().tolist()]}")
        print("[WARN] Replay preserves recorded angles; it does not clamp or retarget motion.")
    context = SimpleNamespace(scene=scene, device=sim.device, num_envs=1)
    print(f"[INFO] {motion.path}: frames [{motion.start_frame}, {motion.end_frame}), {motion.fps:g} Hz.")
    print(f"[INFO] Motion ground-height calibration: {motion.root_height_offset:+g} m.")
    print("[INFO] Kinematic replay only: 12 mapped outputs plus solved display rods; no physics integration.")
    frame_count = 0
    with torch.inference_mode():
        while app.is_running() and (args.loops == 0 or frame_count < args.loops * motion.num_frames):
            started = time.perf_counter()
            frame = frame_count % motion.num_frames
            position = robot.data.default_joint_pos.clone()
            velocity = robot.data.default_joint_vel.clone()
            position[:, joint_ids] = joint_positions[frame]
            velocity[:, joint_ids] = joint_velocities[frame]
            robot.write_root_link_state_to_sim(root_states[frame : frame + 1])
            robot.write_joint_state_to_sim(position, velocity)
            reset_bipedal_leg_displays(context, None)
            for name in TRANSMISSION_NAMES:
                actuator = robot.actuators[name]
                if not actuator.display_joint_ik_valid.all():
                    raise RuntimeError(f"Frame {motion.start_frame + frame}: display IK invalid for {name}.")
            if not torch.isfinite(robot.data.joint_pos).all() or not torch.isfinite(robot.data.joint_vel).all():
                raise RuntimeError(f"Frame {motion.start_frame + frame}: nonfinite replay joint state.")
            sim.forward()
            if not args.headless:
                target = root_states[frame, :3].cpu().numpy()
                sim.set_camera_view(target + np.array([2.5, 2.5, 1.0]), target)
            sim.render()
            scene.update(motion.frame_dt)
            frame_count += 1
            if not args.headless:
                time.sleep(max(0.0, motion.frame_dt / args.speed - (time.perf_counter() - started)))
    print(f"[INFO] Replayed {frame_count} frames; all display IK states valid.")
    # Remove the standalone stop callback before closing the stage: it otherwise
    # keeps rendering while the stopped timeline waits for the viewer to resume.
    sim.clear_all_callbacks()
    sim.clear_instance()
