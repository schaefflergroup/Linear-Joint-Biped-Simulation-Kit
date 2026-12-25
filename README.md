# Bipeds with Linear Actuators and Prismatic Joints in Isaac Lab

**English** | [简体中文](README_zh-CN.md)

**Reuse rotary-joint policies on robots driven by linear actuators.**

`isaaclab_parallel_transmission` separates the policy-facing control interface
from the mechanism-specific transmission model. In the recommended
output-joint mode, policies observe and command rotary output joints while the
transmission models how actuator forces and motor torques act through the
configured linkage. You can adjust geometry within the four supported
mechanism types without putting linkage-specific mechanics in the policy. The
transmission models this behavior in Isaac Lab without adding closed loops to
PhysX. To our knowledge, this is the first
open-source Isaac Lab extension to model coupled biped linkages this way.

- **Four mechanisms:** bell-crank, four-bar, dual linear and dual rotary drives.
- **Batched PyTorch actuators:** command joints or drives, set limits, and add
  encoder feedback, delay or friction without modifying Isaac Lab.
- **Tools and examples:** generate actuator settings from a USD, move a
  Schaeffler leg or AGIB X1 wrist, and train and export locomotion policies.

[![Schaeffler leg transmission in motion](docs/media/clean-preview.jpg)](docs/media/clean-web.mp4)

[Watch the 20-second demo](docs/media/clean-web.mp4) ·
[Explore the geometry](docs/diagrams/README.md) ·
[Configure your own robot](#configure-your-own-robot)

## Schaeffler linear joint modules

Schaeffler's prototype linear actuator platform offers modules for humanoid
robot joints, with choices to match your load, travel and integration needs.

- **Force range:** maximum thrust ratings from 500 to 7,500 N across the portfolio.
- **Size options:** strokes from 35 to 110 mm, with module weights starting at
  0.28 kg without an electronic control unit (ECU).
- **Integration options:** configurations with or without an ECU.

See the [linear joint modules product overview (PDF)](docs/actuators/Schaeffler%20Humanoid%20Product_Roadmap_Linear%20Joint%20Modules_onepage%20-%20To%20C.pdf)
for specifications by model, including thrust, speed, stroke, weight and dimensions.
All dimensions listed in the product overview can be adjusted based on customer
requirements.

The Schaeffler simulation examples use **SGC-LJ-46-3.5** and **SGC-LJ-61-6.5**
linear joint modules.

Use this simulation kit to explore how linkage geometry converts linear
actuator force into joint torque in Isaac Lab.

## Install on Windows

Start with a working [Isaac Lab installation](https://github.com/isaac-sim/IsaacLab/tree/4df6560e187f2cc66685b41b21b259f4485d0c22/docs/source/setup/installation)
and Git LFS. The examples use Isaac Sim 5.1 and Python 3.11. Training also
needs `isaaclab_rl` and `rsl-rl-lib==5.0.1`. The compatibility baseline is Isaac Lab commit
`4df6560e187f2cc66685b41b21b259f4485d0c22`.

From the repository root, activate your Isaac Lab environment and install:

```powershell
conda activate env_isaaclab
git lfs install
git lfs pull
python -m pip install --no-deps --no-build-isolation -e .
```

Replace `env_isaaclab` with your environment name. Git LFS downloads the robot
USDs and videos. Standard Isaac Lab assets need network access or a local mirror.

## Run the examples

### Move a linkage

```powershell
python scripts/teleoperation/teleop_se3_agent.py --task Isaac-Bipedal-Leg-Schaeffler-Play-v0 --teleop_device keyboard --num_envs 1 --device cuda:0
```

Press **B** to switch legs and **R** to reset. See the [keyboard controls](isaaclab_parallel_transmission/tasks/manager_based/manipulation/bipedal_leg/README.md).
For the AGIB X1 wrist, change `--task` to
`Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Play-v0`.

### Train and play a policy

Train a Schaeffler biped on flat terrain with PPO. Adjust `--num_envs` to fit
your GPU, then pass a checkpoint from `logs/rsl_rl/` to the matching Play task.

```powershell
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --headless --num_envs 64 --device cuda:0 agent.device=cuda:0
python scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Play-v0 --checkpoint "C:/path/to/model_100.pt" --num_envs 1 --real-time --device cuda:0 agent.device=cuda:0
```

Playback exports TorchScript and ONNX policies beside the checkpoint in
`exported/`. See the [locomotion guide](isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/README.md)
for AMP, terrain options and reference motion replay.

To reuse a compatible rotary-joint policy, preserve its observation layout and
history, joint order, action scaling, offsets and control rate. Use the
[joint command modes](docs/actuators/drive_feedback.md#command-modes-and-units)
and configure your robot's linkage geometry, gains and actuator limits. Evaluate
the policy in simulation and fine-tune as needed. Hardware deployment requires
the corresponding command and feedback mapping in your robot's controller.

### Recommended control mode

For policies that command joint angles, use
[`output_joint_position`](docs/actuators/drive_feedback.md#command-modes-and-units)
(out-joint position). The policy stays in rotary output-joint coordinates while
the transmission maps joint effort to linear-actuator force, so it can be
trained with rotary joints; direct prismatic-joint training is not required.

## Configure your own robot

1. Start with a USD that exposes one revolute output joint (Type 1) or a
   pitch/roll pair (Types 2 and 3). Open the robot at its zero pose.
2. Add `tools/isaacsim` to Isaac Sim's extension search paths. Enable the
   [CFG Generator](tools/isaacsim/isaaclab_parallel_transmission_cfg_extension/README.md),
   select the mechanism and its points, then export the actuator configuration.
3. Set the gains, limits and [command and feedback modes](docs/actuators/drive_feedback.md)
   in your robot preset. Use `ParallelTransmissionArticulationCfg` to apply
   output limits. For display joints in the same articulation, add their drives
   and set `auto_sync_display_joints=True`.

Use **Full** to see the rods and cranks move. **Fast** skips display updates
while retaining the same drive-to-joint effort mapping.

## Point definitions

[Explore all four linkages in the browser](docs/diagrams/README.md) without
Isaac Sim. Specify coordinates in metres at the physical zero pose.

### Type 1: Bell-crank and four-bar

| Type 1A: Bell-crank | Type 1B: Four-bar |
| --- | --- |
| ![Type 1A: B and C share a crank about O](docs/images/type1a-points.png) | ![Type 1B: a coupler joins B and C](docs/images/type1b-points.png) |

Use the transmission root frame for all points. **A** and **B** are the fixed
and moving ends of the linear actuator. In Type 1A, B and C rotate together
about **O**. In Type 1B, B pivots about **P** and the coupler BC drives the
output rocker CO.

| Point | Configuration field |
| --- | --- |
| A: actuator mount | `actuator_mount` |
| B: driven pin | `driven_pin_home` |
| C: output pin | `output_pin_home` |
| O: output pivot | `output_pivot` |
| P: input pivot (Type 1B only) | `input_pivot` |

### Types 2 and 3: Coupled pitch and roll

| Type 2: Dual linear | Type 3: Dual rotary |
| --- | --- |
| ![Type 2: A5 to B5 and A6 to B6](docs/images/type2-points.png) | ![Type 3: M5 to C5 to B5 and M6 to C6 to B6](docs/images/type3-points.png) |

Enter drive 5 in row 0 and drive 6 in row 1. Both drives act on the same
output link; they are not individual pitch and roll motors.

| Point | Configuration field and frame |
| --- | --- |
| A5, A6: fixed linear actuator mounts (Type 2) | `base_anchors` in the root frame |
| M5, M6: motor centers (Type 3) | `motor_centers` in the root frame |
| C5, C6: crank pins (Type 3) | Computed from motor angles, crank axes and `crank_radius` |
| B5, B6: moving output attachments (both) | `foot_anchors` in the output-link frame |

Type 2 varies the lengths AB. Type 3 rotates the cranks MC while the rods CB
stay at `rod_length`.

Use the [benchmark commands](docs/benchmarks/README.md) to measure actuator
computation time on your hardware.

## License

Project code is licensed under [BSD-3-Clause](LICENSE).

The Schaeffler robot assets are licensed under
[CC BY-NC-ND 4.0](isaaclab_parallel_transmission/assets/robots/Schaeffler/LICENSE).
Noncommercial use and sharing of unchanged assets with attribution are allowed.
Private noncommercial modifications and necessary format conversions are allowed.
Commercial use and sharing of adapted assets require separate permission.

See the third-party notices for
[Isaac Lab](isaaclab_parallel_transmission/LICENSE.isaaclab),
[EngineAI](isaaclab_parallel_transmission/algorithms/rsl_rl/amp/LICENSE.engineai),
[Humanoid-Gym](isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/LICENSE.humanoid_gym)
and [three.js](docs/diagrams/vendor/LICENSE.three.txt).
