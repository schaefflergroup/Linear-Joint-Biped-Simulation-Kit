# Isaac Lab Parallel Transmission CFG Generator

**English** | [简体中文](README_zh-CN.md)

Generate a Python actuator configuration from the joints and markers in an
open USD stage. The extension reads the stage without modifying it.

## Open the generator

1. In Isaac Sim's Extension Manager, add the absolute path to this repository's
   `tools/isaacsim` directory to the extension search paths.
2. Enable **Isaac Lab Parallel Transmission CFG Generator** and open the
   **Parallel Transmission CFG** window.
3. Open your robot USD. Set the physical output joints to zero and align the
   display rods with the reference pose.

Use metres for geometry and radians for model limits. Prismatic display
calibration requires `metersPerUnit=1` and unscaled rigid-body transforms.

## Select the mechanism

Choose a type, select each prim in the Stage panel and click **Sel** next to
the corresponding field. Use the [labeled diagrams](../../../README.md#point-definitions)
to identify the markers.

| Type | Links and joints | Markers |
| --- | --- | --- |
| 1A: Bell-crank | Root and output links, then **Auto Joint** | A, B, C and O |
| 1B: Four-bar | Root and output links, then **Auto Joint** | A, B, C, O and input pivot P |
| 2: Dual linear | Root and foot links, then **Auto Chain** | A5, A6, B5 and B6 |
| 3: Dual rotary | Root and foot links, then **Auto Chain** | M5, M6, C5, C6, B5, B6 and crank frames 5/6 |

**Auto Chain** expects two revolute joints. The foot link is the moving output,
including when configuring a wrist. For linear drives, click **Measure** to
obtain the home lengths. Type 3 uses the reference crank pins to select the
assembly branch and motor phase. Each crank frame's local Y/Z axes define
its crank plane.

## Export and use the configuration

1. Select a [command mode](../../../docs/actuators/drive_feedback.md) and check
   joint signs and offsets. Use **USD (automatic)** for output limits or choose
   a narrower **Custom working range**.
2. For visible linkage motion, select the display joints separately. Use
   **Calibrate from USD** for prismatic displays. For a two-axis rod, enter the
   revolute joints in parent-to-child order. To export their drives, enable
   **Export a separate display-only ImplicitActuatorCfg**.
3. Click **Generate Preview** and review **Derived Calibration** and the status
   messages. Enter an absolute `.py` file path in **Save to**, then click
   **Save File**.
4. With the [runtime installed](../../../README.md#install-on-windows), add the
   exported `PARALLEL_TRANSMISSION_ACTUATOR_CFG` to the `actuators` dictionary
   of your `ParallelTransmissionArticulationCfg` under a unique group name.

Generate and Save reread the current USD. If generation fails, correct the
issue shown in the status message; an existing saved file is left unchanged.

For Types 2/3, set transmission gains and drive limits in Python after export,
before creating the articulation.
Full and Fast support **coupled 2x2 drive PD gains**; output pitch/roll PD uses
independent gains. See [gain fields, units and an example](../../../docs/actuators/drive_feedback.md#pd-gains-for-types-2-and-3).
The CFG window does not currently expose these Type 2/3 gain fields.

If exported, add `PARALLEL_TRANSMISSION_DISPLAY_ACTUATOR_CFG` as a separate
group with no shared output joints. For display joints on the same articulation,
set `auto_sync_display_joints=True`. Fast actuators skip display updates.

See the [right-leg preset](../../../isaaclab_parallel_transmission/robots/schaeffler_bipedal_leg_right.py)
for an example of actuator groups in a complete robot configuration.
