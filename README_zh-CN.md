# 在 Isaac Lab 中使用线性执行器和移动关节进行双足机器人仿真

[English](README.md) | **简体中文**

**在线性执行器驱动的机器人上复用旋转关节策略。**

`isaaclab_parallel_transmission` 将策略使用的控制接口与机构专属的传动模型
分离。采用推荐的输出关节控制模式时，策略观察并控制旋转输出关节；传动模型
描述执行器力和电机转矩如何经过配置的连杆机构作用于这些关节。四种已支持
机构的几何尺寸均可调整，无需将机构专属的力学关系写入策略。该传动行为在
Isaac Lab 中建模，无需在 PhysX 中添加闭环关节。据我们所知，这是首个以此
方式建模耦合双足连杆机构的开源 Isaac Lab 扩展。

- **四种机构：** 转角杠杆（bell-crank）、四杆机构、双线性驱动和双旋转驱动。
- **批处理 PyTorch 执行器：** 可控制关节或驱动器、设置限制，并加入编码器反馈、
  延迟或摩擦，无需修改 Isaac Lab。
- **工具和示例：** 从 USD 生成执行器配置、驱动 Schaeffler 腿部或 AGIB X1 腕部，
  并训练和导出运动策略。

[![Schaeffler 腿部传动机构演示](docs/media/clean-preview.jpg)](docs/media/clean-web.mp4)

[观看 20 秒演示](docs/media/clean-web.mp4) ·
[查看连杆机构](docs/diagrams/README_zh-CN.md) ·
[配置自己的机器人](README_zh-CN.md#configure-your-own-robot)

## Schaeffler 线性关节模块

Schaeffler 原型线性执行器平台提供多种适用于人形机器人关节的模块，可根据
负载、行程和集成需求进行选择。

- **推力范围：** 产品系列的最大推力额定值为 500 至 7,500 N。
- **尺寸选择：** 行程为 35 至 110 mm；不含电子控制单元（ECU）的模块重量低至
  0.28 kg。
- **集成选项：** 提供带 ECU 和不带 ECU 的配置。

请参阅[线性关节模块产品概览（PDF，英文）](docs/actuators/Schaeffler%20Humanoid%20Product_Roadmap_Linear%20Joint%20Modules_onepage%20-%20To%20C.pdf)，
查看各型号的推力、速度、行程、重量和尺寸等规格。产品概览中列出的所有尺寸
均可根据客户需求调整。

Schaeffler 仿真示例使用 **SGC-LJ-46-3.5** 和 **SGC-LJ-61-6.5** 线性关节模块。

可使用此仿真套件在 Isaac Lab 中研究连杆机构几何如何将线性执行器推力转换为关节转矩。

<a id="install-on-windows"></a>
## 在 Windows 上安装

请先安装可用的 [Isaac Lab](https://github.com/isaac-sim/IsaacLab/tree/4df6560e187f2cc66685b41b21b259f4485d0c22/docs/source/setup/installation)
和 Git LFS。示例使用 Isaac Sim 5.1 和 Python 3.11。训练还需要 `isaaclab_rl`
和 `rsl-rl-lib==5.0.1`。兼容性基线为 Isaac Lab 提交
`4df6560e187f2cc66685b41b21b259f4485d0c22`。

在仓库根目录激活 Isaac Lab 环境并安装：

```powershell
conda activate env_isaaclab
git lfs install
git lfs pull
python -m pip install --no-deps --no-build-isolation -e .
```

请将 `env_isaaclab` 替换为你的环境名称。Git LFS 会下载机器人 USD 文件和视频。
Isaac Lab 的标准资源需要网络连接或本地镜像。

## 运行示例

### 驱动连杆机构

```powershell
python scripts/teleoperation/teleop_se3_agent.py --task Isaac-Bipedal-Leg-Schaeffler-Play-v0 --teleop_device keyboard --num_envs 1 --device cuda:0
```

按 **B** 切换腿部，按 **R** 重置。请参阅[键盘控制说明](isaaclab_parallel_transmission/tasks/manager_based/manipulation/bipedal_leg/README_zh-CN.md)。
要控制 AGIB X1 腕部，请将 `--task` 改为
`Isaac-Parallel-Transmission-Linear-Agib-X1-Wrist-Out-Joint-Pos-Play-v0`。

### 训练和运行策略

在平地上使用 PPO 训练 Schaeffler 双足机器人。根据 GPU 能力调整 `--num_envs`，
然后将 `logs/rsl_rl/` 下的检查点传给对应的 Play 任务。

```powershell
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --headless --num_envs 64 --device cuda:0 agent.device=cuda:0
python scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Play-v0 --checkpoint "C:/path/to/model_100.pt" --num_envs 1 --real-time --device cuda:0 agent.device=cuda:0
```

运行时会在检查点旁的 `exported/` 目录中导出 TorchScript 和 ONNX 策略。有关 AMP、
地形选项和参考动作回放，请参阅[运动训练指南](isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/README_zh-CN.md)。

若要复用兼容的旋转关节策略，请保持其观测布局和历史帧、关节顺序、动作缩放、
偏移量和控制频率不变。选择合适的[关节命令模式](docs/actuators/drive_feedback_zh-CN.md#command-modes-and-units)，
并配置机器人的连杆几何、增益和执行器限制。在仿真中评估策略，并按需微调。
部署到硬件时，机器人控制器也必须实现相应的命令和反馈映射。

### 推荐的控制模式

对于输出关节角度命令的策略，建议使用
[`output_joint_position`](docs/actuators/drive_feedback_zh-CN.md#command-modes-and-units)
（输出关节位置）模式。策略继续使用旋转输出关节坐标，传动模型则将关节力矩映射为
线性执行器推力，因此可以使用旋转关节进行训练，无需直接使用移动关节训练策略。

<a id="configure-your-own-robot"></a>
## 配置自己的机器人

1. 准备一个 USD：Type 1 需要一个旋转输出关节，Types 2 和 3 需要俯仰/横滚关节对。
   将机器人打开到零位姿。
2. 将 `tools/isaacsim` 添加到 Isaac Sim 的扩展搜索路径。启用
   [CFG Generator](tools/isaacsim/isaaclab_parallel_transmission_cfg_extension/README_zh-CN.md)，
   选择机构和标记点，然后导出执行器配置。
3. 在机器人预设中设置增益、限制以及[命令和反馈模式](docs/actuators/drive_feedback_zh-CN.md)。
   使用 `ParallelTransmissionArticulationCfg` 设置输出限制。同一 articulation 中若含有
   显示关节，请添加其 drives 并设置 `auto_sync_display_joints=True`。

选择 **Full** 可查看连杆和曲柄的运动。**Fast** 会跳过显示更新，但保留相同的
驱动器到关节力矩映射。

<a id="point-definitions"></a>
## 点位定义

无需 Isaac Sim，即可在[浏览器中查看四种机构](docs/diagrams/README_zh-CN.md)。
请在物理零位姿下以米为单位指定坐标。

### Type 1：转角杠杆和四杆机构

| Type 1A：转角杠杆 | Type 1B：四杆机构 |
| --- | --- |
| ![Type 1A：B 和 C 绕 O 一起转动](docs/images/type1a-points.png) | ![Type 1B：连杆连接 B 和 C](docs/images/type1b-points.png) |

所有点均使用传动根坐标系。**A** 和 **B** 分别是线性执行器的固定端和活动端。
Type 1A 中，B 和 C 绕 **O** 一起转动。Type 1B 中，B 绕 **P** 转动，连杆 BC
驱动输出摇杆 CO。

| 点位 | 配置字段 |
| --- | --- |
| A：执行器安装点 | `actuator_mount` |
| B：驱动销 | `driven_pin_home` |
| C：输出销 | `output_pin_home` |
| O：输出转轴 | `output_pivot` |
| P：输入转轴（仅 Type 1B） | `input_pivot` |

### Types 2 和 3：俯仰与横滚耦合

| Type 2：双线性驱动 | Type 3：双旋转驱动 |
| --- | --- |
| ![Type 2：A5 到 B5、A6 到 B6](docs/images/type2-points.png) | ![Type 3：M5 到 C5 到 B5、M6 到 C6 到 B6](docs/images/type3-points.png) |

驱动器 5 填在第 0 行，驱动器 6 填在第 1 行。两个驱动器共同作用于同一个输出连杆；
它们不是分别控制俯仰和横滚的电机。

| 点位 | 配置字段和坐标系 |
| --- | --- |
| A5、A6：线性执行器固定安装点（Type 2） | 根坐标系中的 `base_anchors` |
| M5、M6：电机中心（Type 3） | 根坐标系中的 `motor_centers` |
| C5、C6：曲柄销（Type 3） | 根据电机角度、曲柄轴和 `crank_radius` 计算 |
| B5、B6：活动输出连接点（两种类型） | 输出连杆坐标系中的 `foot_anchors` |

Type 2 改变 AB 长度。Type 3 转动曲柄 MC，连杆 CB 的长度保持为 `rod_length`。

使用[基准测试命令](docs/benchmarks/README_zh-CN.md)测量你的硬件上的执行器计算耗时。

## 许可证

项目代码采用 [BSD-3-Clause](LICENSE) 许可证。

Schaeffler 机器人资源采用
[CC BY-NC-ND 4.0](isaaclab_parallel_transmission/assets/robots/Schaeffler/LICENSE)
许可证。允许注明出处后进行非商业用途和原样分享。允许私人非商业修改以及必要的
格式转换。商业用途及分享改编后的资源须另行获得许可。

第三方声明：
[Isaac Lab](isaaclab_parallel_transmission/LICENSE.isaaclab)、
[EngineAI](isaaclab_parallel_transmission/algorithms/rsl_rl/amp/LICENSE.engineai)、
[Humanoid-Gym](isaaclab_parallel_transmission/tasks/manager_based/locomotion/bipedal_leg/LICENSE.humanoid_gym)
和 [three.js](docs/diagrams/vendor/LICENSE.three.txt)。
