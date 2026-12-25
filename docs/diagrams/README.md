# Linkage geometry viewer

**English** | [简体中文](README_zh-CN.md)

Explore the four linkages in a browser and see how their drives move with
the output joints. The viewer uses schematic geometry and runs independently
of Isaac Sim.

## Open the viewer

From the repository root:

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory docs/diagrams
```

Open <http://127.0.0.1:8000/> in a browser with WebGL 2 support. Three.js is
bundled locally. Stop the server with **Ctrl+C**.

| Mechanism | Move | Readout |
| --- | --- | --- |
| Type 1A: Bell-crank | Output angle, -10° to 30° | Actuator length AB |
| Type 1B: Four-bar | Output angle, -20° to 20° | Actuator length AB |
| Type 2: Dual linear | Pitch ±6°, roll ±5° | Both actuator lengths |
| Type 3: Dual rotary | Pitch ±6°, roll ±5° | Both crank angles |

Select **Reference pose** to return to zero. The slider ranges are for the
drawings only. Use your robot's geometry and limits in the [configuration
fields](../../README.md#point-definitions). Runtime angles use radians.

## How effort reaches the robot

![Torque and state flow](../images/torque-flow.png)

The viewer shows geometry only. In Isaac Lab, the [controller](../actuators/drive_feedback.md)
sets drive effort. The actuator uses the current linkage geometry to map that
effort to joint torque. PhysX advances the robot and returns the next state.

See [benchmark instructions](../benchmarks/README.md) to measure actuator cost,
or [illustrations](../images/README.md) to update the figures.
