# Actuator commands and feedback

**English** | [简体中文](drive_feedback_zh-CN.md)

Set `command_mode` to match what your controller sends and `feedback_mode`
to choose what it measures. These settings are independent.

## Command modes and units

| `command_mode` | Types | Target | Where PD runs |
| --- | --- | --- | --- |
| `output_joint_position` | All | Output angles (rad) | Output joints |
| `joint_position` | All | Output angles (rad) | Drives, after conversion |
| `linear_position` | 1A, 1B, 2 | Full actuator lengths (m) | Linear drives |
| `stretch_diff` | 2 | Mean length and half-difference (m) | Linear drives |
| `motor_position` | 3 | Motor angles (rad) | Rotary drives |
| `joint_effort` | All | Output torque (Nm) | No PD |
| `linear_effort` | 1A, 1B | Actuator force (N) | No PD |
| `motor_effort` | 3 | Motor torque (Nm) | No PD |

`joint_position` and `output_joint_position` targets use physical Isaac joint
coordinates in actuator-group joint order. The runtime applies `joint_sign`
and `joint_position_offset`. `joint_effort` torques use the same physical
joint order.

Set gains in the space where PD runs. Position modes accept target rates in
the same units per second and feedforward effort in the PD space. For Types 2/3,
drive targets and drive feedforward efforts use
[drive order](../../README.md#point-definitions) `[5, 6]`. For `stretch_diff`, `[mean, diff]` gives drive lengths
`[mean + diff, mean - diff]`; its control-state feedback remains the two drive
lengths.

## PD gains for Types 2 and 3

Set gains on the exported actuator config in your robot preset before creating
the articulation. The CFG window currently has transmission-gain fields for
Type 1 only.

| Type | Kp field | Kd field | Active command modes |
| --- | --- | --- | --- |
| 2: Dual linear | `linear_stiffness` | `linear_damping` | `linear_position`, `stretch_diff`, `joint_position` |
| 3: Dual rotary | `motor_stiffness` | `motor_damping` | `motor_position`, `joint_position` |

Both Full and Fast accept a non-negative scalar for shared gains, a two-element
list of non-negative independent gains, or a **2x2 matrix for coupled drive gains**.
Matrix rows and columns use drive order **[5, 6]**. All gains must be finite;
matrices must also be symmetric and positive semidefinite. Negative off-diagonal
entries are allowed. Omitted gains are zero.

For example, after importing a generated **Type 2** config:

```python
cfg = PARALLEL_TRANSMISSION_ACTUATOR_CFG
cfg.command_mode = "joint_position"
cfg.linear_stiffness = [[1000.0, -200.0], [-200.0, 1000.0]]  # N/m
cfg.linear_damping = [[10.0, -2.0], [-2.0, 10.0]]  # N*s/m
```

These values illustrate the format; tune them for your mechanism and timestep.
For Type 3, use `motor_stiffness` (N*m/rad) and `motor_damping` (N*m*s/rad).
Set `force_limit` (Type 2, N) or `motor_torque_limit` (Type 3, N*m), and
`output_torque_limit` (N*m), to match your robot.

For **output pitch/roll PD** (`output_joint_position`), use
`output_joint_stiffness` (N*m/rad) and `output_joint_damping` (N*m*s/rad).
They accept a scalar, a list in `output_joint_names` order (`[pitch, roll]`),
or a joint-name mapping. They support independent gains only; coupled 2x2
output-joint gains are not supported. The generic `stiffness` and `damping`
fields are forced to zero by these explicit actuators.

## Choose feedback

- `joint_state` (default) uses simulator joint positions and velocities.
- `drive_state` reconstructs joint positions and velocities from drive encoders
  for the controller. The physical torque mapping still uses simulator state.

In the normal simulation path, encoder samples are generated from the current
simulator drive state. To supply external measurements to an actuator, pass both
`drive_position` and `drive_velocity` to its `compute()` method.

To enable encoder feedback, set these fields on an existing actuator config.
This example uses the Schaeffler Type 2 ankle in pitch, roll order:

```python
from isaaclab_parallel_transmission.actuators import DriveFeedbackCfg

cfg.feedback_mode = "drive_state"
cfg.drive_feedback = DriveFeedbackCfg(
    initial_joint_position=[-0.25, 0.0],
    joint_position_limits=[[-0.85, 0.45], [-0.55, 0.55]],
    position_scale=[1.0, 1.0],
    position_offset=[0.0, 0.0],
)
```

Use your mechanism's home pose and measurement ranges in model radians. Keep
the range on one assembly branch where each encoder reading identifies a
unique pose. These ranges do not set PhysX stops. Invalid measurements raise
an error rather than switching to simulator feedback.

Set `position_scale` and `position_offset` in drive order so that
`scale * reading + offset` gives the full attachment-to-attachment length in
meters (Types 1 and 2) or motor angle in radians (Type 3).

To try the [Schaeffler preset](../../isaaclab_parallel_transmission/robots/schaeffler_bipedal_leg_locomotion.py),
use `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-v0` in the
[training command](../../isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/README.md#train).
This preset uses a narrower ankle range to keep encoder readings unambiguous.
