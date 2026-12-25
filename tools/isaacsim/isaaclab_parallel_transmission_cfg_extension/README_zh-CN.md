# Isaac Lab Parallel Transmission CFG Generator

[English](README.md) | **简体中文**

从已打开的 USD 场景中的关节和标记点生成 Python 执行器配置。此扩展只读取场景，不会修改场景。

<a id="open-the-generator"></a>
## 打开生成器

1. 在 Isaac Sim 的 Extension Manager 中，将本仓库 `tools/isaacsim` 目录的绝对路径添加到扩展搜索路径。
2. 启用 **Isaac Lab Parallel Transmission CFG Generator**，然后打开 **Parallel Transmission CFG** 窗口。
3. 打开机器人 USD。将物理输出关节设为零位，并将显示用连杆对齐到参考姿态。

几何尺寸使用米，模型限位使用弧度。移动关节显示标定要求 `metersPerUnit=1`，且刚体变换不能带缩放。

<a id="select-the-mechanism"></a>
## 选择机构

选择机构类型，在 Stage 面板中选择每个 prim，然后点击对应字段旁的 **Sel**。请使用
[标注图](../../../README_zh-CN.md#point-definitions)确定标记点。

| 类型 | 连杆和关节 | 标记点 |
| --- | --- | --- |
| 1A：转角杠杆 | 根连杆和输出连杆，然后点击 **Auto Joint** | A、B、C、O |
| 1B：四杆机构 | 根连杆和输出连杆，然后点击 **Auto Joint** | A、B、C、O 和输入转轴 P |
| 2：双线性驱动 | 根连杆和足部连杆，然后点击 **Auto Chain** | A5、A6、B5、B6 |
| 3：双旋转驱动 | 根连杆和足部连杆，然后点击 **Auto Chain** | M5、M6、C5、C6、B5、B6 和曲柄坐标系 5/6 |

**Auto Chain** 要求有两个旋转关节。足部连杆是活动输出端；配置腕部时也一样。对于线性驱动，
点击 **Measure** 获取零位长度。Type 3 使用参考曲柄销确定装配分支和电机相位。每个曲柄坐标系的
局部 Y/Z 轴定义其曲柄平面。

<a id="export-and-use-the-configuration"></a>
## 导出并使用配置

1. 选择[命令模式](../../../docs/actuators/drive_feedback_zh-CN.md)，并检查关节符号和偏移量。
   输出限位可选 **USD (automatic)**，也可选择更窄的 **Custom working range**。
2. 如需显示连杆运动，单独选择显示关节。移动关节显示选择 **Calibrate from USD**。对于双轴连杆，
   按从父关节到子关节的顺序填写旋转关节。如要导出其驱动器，启用
   **Export a separate display-only ImplicitActuatorCfg**。
3. 点击 **Generate Preview**，检查 **Derived Calibration** 和状态消息。在 **Save to** 中输入
   `.py` 文件的绝对路径，然后点击 **Save File**。
4. 按照[安装说明](../../../README_zh-CN.md#install-on-windows)安装运行时后，将导出的
   `PARALLEL_TRANSMISSION_ACTUATOR_CFG` 以唯一组名添加到 `ParallelTransmissionArticulationCfg`
   的 `actuators` 字典中。

Generate 和 Save 都会重新读取当前 USD。如果生成失败，请根据状态消息修正问题；现有保存文件不会被修改。

对于 Types 2/3，请在导出后、创建 articulation 前，于 Python 配置中设置传动增益和驱动器限制。
Full 和 Fast 支持**耦合的 2×2 驱动器 PD 增益**；输出俯仰/横滚 PD 使用独立增益。请参阅
[增益字段、单位和示例](../../../docs/actuators/drive_feedback_zh-CN.md#pd-gains-for-types-2-and-3)。
CFG 窗口目前不提供 Type 2/3 的这些增益字段。

如果导出了 `PARALLEL_TRANSMISSION_DISPLAY_ACTUATOR_CFG`，请将其作为独立组添加，且不要与其他组共享输出关节。
同一 articulation 中的显示关节需要设置 `auto_sync_display_joints=True`。Fast 执行器会跳过显示更新。

完整机器人配置中的执行器组示例见[右腿预设](../../../isaaclab_parallel_transmission/robots/schaeffler_bipedal_leg_right.py)。
