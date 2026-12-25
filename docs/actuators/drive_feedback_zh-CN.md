# 执行器命令与反馈

[English](drive_feedback.md) | **简体中文**

设置 `command_mode` 以匹配控制器发送的命令，设置 `feedback_mode` 以选择控制器读取的反馈量。
这两项设置相互独立。

<a id="command-modes-and-units"></a>
## 命令模式和单位

| `command_mode` | 类型 | 目标量 | PD 控制器运行位置 |
| --- | --- | --- | --- |
| `output_joint_position` | 全部 | 输出关节角度（rad） | 输出关节 |
| `joint_position` | 全部 | 输出关节角度（rad） | 驱动器，先进行坐标转换 |
| `linear_position` | 1A、1B、2 | 执行器总长度（m） | 线性驱动器 |
| `stretch_diff` | 2 | 平均长度和半差值（m） | 线性驱动器 |
| `motor_position` | 3 | 电机角度（rad） | 旋转驱动器 |
| `joint_effort` | 全部 | 输出转矩（N·m） | 无 PD |
| `linear_effort` | 1A、1B | 执行器推力（N） | 无 PD |
| `motor_effort` | 3 | 电机转矩（N·m） | 无 PD |

`joint_position` 和 `output_joint_position` 的目标值使用 actuator group 中关节顺序对应的
Isaac 物理关节坐标。运行时会应用 `joint_sign` 和 `joint_position_offset`。
`joint_effort` 转矩也使用相同的物理关节顺序。

增益应设置在 PD 控制器实际运行的坐标空间中。位置模式接受与目标量相同单位、每秒为单位的
目标变化率；前馈力或转矩也使用 PD 空间的单位。对于 Types 2/3，驱动器目标值和驱动器前馈力
按[驱动器顺序](../../README_zh-CN.md#point-definitions) `[5, 6]` 排列。
对于 `stretch_diff`，`[均值, 半差值]` 生成的驱动器长度为 `[均值 + 半差值, 均值 - 半差值]`；
其控制状态反馈仍为两个驱动器长度。

<a id="pd-gains-for-types-2-and-3"></a>
## Types 2 和 3 的 PD 增益

在创建 articulation 之前，在机器人预设的导出执行器配置上设置增益。CFG 窗口目前只提供 Type 1
的传动增益字段。

| 类型 | Kp 字段 | Kd 字段 | 支持的命令模式 |
| --- | --- | --- | --- |
| 2：双线性驱动 | `linear_stiffness` | `linear_damping` | `linear_position`、`stretch_diff`、`joint_position` |
| 3：双旋转驱动 | `motor_stiffness` | `motor_damping` | `motor_position`、`joint_position` |

Full 和 Fast 均接受非负标量（两个驱动器共用）、包含两个非负独立增益的列表，或用于耦合驱动器
增益的 **2×2 矩阵**。矩阵的行和列均按驱动器顺序 **[5, 6]** 排列。所有增益必须为有限值；
矩阵还必须对称且半正定。非对角元素可以为负数。省略的增益默认为零。

下面的 Type 2 配置示例展示了格式：

```python
cfg = PARALLEL_TRANSMISSION_ACTUATOR_CFG
cfg.command_mode = "joint_position"
cfg.linear_stiffness = [[1000.0, -200.0], [-200.0, 1000.0]]  # N/m
cfg.linear_damping = [[10.0, -2.0], [-2.0, 10.0]]  # N*s/m
```

这些数值仅用于说明格式；请根据机构和仿真步长调整。Type 3 使用 `motor_stiffness`
（N·m/rad）和 `motor_damping`（N·m·s/rad）。根据机器人设置 `force_limit`（Type 2，N）
或 `motor_torque_limit`（Type 3，N·m），以及 `output_torque_limit`（N·m）。

对于**输出俯仰/横滚 PD**（`output_joint_position`），使用 `output_joint_stiffness`
（N·m/rad）和 `output_joint_damping`（N·m·s/rad）。增益可以是标量、按
`output_joint_names` 顺序排列的列表（`[pitch, roll]`），或关节名称映射。此处只支持独立增益；
不支持耦合的 2×2 输出关节增益。显式执行器会将通用的 `stiffness` 和 `damping` 字段强制设为零。

## 选择反馈

- `joint_state`（默认）使用仿真器中的关节位置和速度。
- `drive_state` 根据驱动器编码器重建控制器使用的关节位置和速度。实际转矩映射仍使用仿真状态。

在常规仿真流程中，编码器采样由当前仿真驱动器状态生成。若要向执行器传入外部测量值，调用
其 `compute()` 方法时同时传入 `drive_position` 和 `drive_velocity`。

要启用编码器反馈，请在已有的执行器配置中设置以下字段。示例采用 Schaeffler Type 2 踝关节，
顺序为俯仰、横滚：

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

请使用机构的零位姿和测量范围，并以模型弧度表示。范围应位于同一个装配分支内，确保每个编码器
读数只对应唯一位姿。这些范围不会设置 PhysX 限位。测量值无效时会报错，不会改用仿真器反馈。

`position_scale` 和 `position_offset` 按驱动器顺序设置，使 `scale * reading + offset` 得到
以米为单位的两连接点间总长度（Types 1 和 2），或以弧度为单位的电机角度（Type 3）。

要试用 [Schaeffler 预设](../../isaaclab_parallel_transmission/robots/schaeffler_bipedal_leg_locomotion.py)，
请在[训练命令](../../isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/README_zh-CN.md#train)
中使用 `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-v0`。此预设使用较窄的踝关节范围，
以保持编码器读数的唯一性。
