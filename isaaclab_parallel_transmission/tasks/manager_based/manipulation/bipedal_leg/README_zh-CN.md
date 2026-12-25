# Schaeffler 键盘演示

[English](README.md) | **简体中文**

移动固定基座双足机器人，观察髋部和膝部的四杆机构以及双线性踝关节跟随关节目标。
如需行走，请使用[运动任务](../../locomotion/bipedal_leg/README_zh-CN.md)。

在仓库根目录的 [Isaac Lab 环境](../../../../../README_zh-CN.md#install-on-windows)中运行：

```powershell
python scripts/teleoperation/teleop_se3_agent.py --task Isaac-Bipedal-Leg-Schaeffler-Play-v0 --teleop_device keyboard --num_envs 1 --device cuda:0
```

## 控制

默认控制左腿。按住按键可改变关节目标，松开后保持当前位置。按 **B** 切换腿部；另一条腿保持原目标。
切换后，请先松开按键，再重新按下移动按键。按 **R** 重置双腿并选择左腿。

| 关节 | 增大 | 减小 |
| --- | --- | --- |
| 髋部俯仰 | W | S |
| 膝部俯仰 | A | D |
| 髋部横滚 | Q | E |
| 髋部偏航 | C | V |
| 踝部俯仰 | T | G |
| 踝部横滚 | Z | X |

## 其他预设

在同一命令中更改 `--task`：

- `Isaac-Bipedal-Leg-Schaeffler-Right-Play-v0` 只控制右腿。可控制髋部俯仰、膝部俯仰、
  踝部俯仰、踝部横滚，并可重置。
- `Isaac-Bipedal-Leg-Schaeffler-Fast-Play-v0` 控制双腿，但不更新显示连杆。要查看连杆运动，
  请使用默认演示任务。
