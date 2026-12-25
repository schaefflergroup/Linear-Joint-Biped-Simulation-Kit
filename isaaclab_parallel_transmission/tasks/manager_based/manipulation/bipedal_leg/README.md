# Schaeffler keyboard showcase

**English** | [简体中文](README_zh-CN.md)

Move a fixed-base biped and watch the four-bar hips and knees and dual-linear
ankles follow the joint targets. For walking, use the [locomotion tasks](../../locomotion/bipedal_leg/README.md).

From the repository root, in your [Isaac Lab environment](../../../../../README.md#install-on-windows):

```powershell
python scripts/teleoperation/teleop_se3_agent.py --task Isaac-Bipedal-Leg-Schaeffler-Play-v0 --teleop_device keyboard --num_envs 1 --device cuda:0
```

## Controls

The left leg starts active. Hold a key to change a joint target and release it
to hold the position. **B** switches legs; the other leg keeps its target.
After switching, release and press the movement key again. **R** resets both
legs and selects the left leg.

| Joint | Increase | Decrease |
| --- | --- | --- |
| Hip pitch | W | S |
| Knee pitch | A | D |
| Hip roll | Q | E |
| Hip yaw | C | V |
| Ankle pitch | T | G |
| Ankle roll | Z | X |

## Other presets

Change `--task` in the same command:

- `Isaac-Bipedal-Leg-Schaeffler-Right-Play-v0` controls only the right leg.
  Use hip pitch, knee pitch, ankle pitch, ankle roll and reset.
- `Isaac-Bipedal-Leg-Schaeffler-Fast-Play-v0` runs both legs without updating
  the display rods. Use the default showcase to inspect linkage motion.
