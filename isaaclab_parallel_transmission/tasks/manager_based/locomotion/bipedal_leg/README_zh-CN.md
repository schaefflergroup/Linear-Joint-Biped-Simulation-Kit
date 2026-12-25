# Schaeffler 双足运动训练

[English](README.md) | **简体中文**

训练浮动基座双足机器人跟踪速度命令。在完成[安装](../../../../../README_zh-CN.md#install-on-windows)后，
从仓库根目录运行以下命令。

<a id="train"></a>
## 训练

从平地上的 PPO 训练开始。根据 GPU 能力设置 `--num_envs`。

```powershell
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --headless --num_envs 64 --device cuda:0 agent.device=cuda:0
```

更改 `--task` 以选择其他预设：

| 目标 | 训练任务 |
| --- | --- |
| 使用[跑步片段](data/README_zh-CN.md)加入对抗式动作先验（AMP） | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-v0` |
| 在崎岖地面训练 | `Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-v0` |
| 对连杆关节直接命令执行器长度 | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-v0` |
| 加入执行器延迟和摩擦 | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-v0` |
| 使用[驱动器编码器](../../../../../docs/actuators/drive_feedback_zh-CN.md) | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-v0` |
| 跳过显示关节更新 | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Fast-v0` |

标准任务命令旋转输出关节角度。`-Linear` 任务直接命令执行器长度，但仍保留旋转输出关节观测。

其他组合见[已注册任务](__init__.py)。AMP 训练请使用一块 GPU。

## 监控和恢复训练

检查点和事件文件位于 `logs/rsl_rl/<experiment>/<run>/`。在另一个终端运行
`tensorboard --logdir logs/rsl_rl` 查看训练进度。恢复训练时，使用相同的训练任务和配置覆盖参数，
然后添加 `--resume --load_run "<run>" --checkpoint model_100.pt`，并替换为你的运行目录名和检查点文件名。
保存的 `params/` 文件记录了本次运行的配置。

训练器不会恢复环境的课程学习步数计数器。请将
`env.rewards.track_linear_velocity.params.step_offset` 设为每个环境已完成的控制步数，包括之前恢复训练时
已累积的偏移量。例如，在课程学习进行到 32,000 个控制步时继续训练，可添加
`env.rewards.track_linear_velocity.params.step_offset=32000`。如果启用了相应奖励，也要为
`env.rewards.track_com_linear_velocity.params.step_offset` 设置相同偏移量。这里统计策略/控制步数，
不要乘以 `num_envs` 或物理子步数；偏移量保持为零会从头开始跟踪调度。

## 运行和导出

在训练任务 ID 的 `-v0` 前插入 `-Play`，并提供检查点路径。例如，运行 AMP 策略：

```powershell
python scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-Play-v0 --checkpoint "C:/path/to/model_100.pt" --num_envs 1 --real-time --device cuda:0 agent.device=cuda:0
```

启动器会在检查点旁的 `exported/` 目录中写入 `policy.pt` 和 `policy.onnx`。

<a id="replay-the-reference-motion"></a>
## 回放参考动作

不使用策略或物理仿真，查看录制的关节姿态：

```powershell
python scripts/reinforcement_learning/rsl_rl/replay.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --device cuda:0 --speed 0.5 --loops 1
```

添加 `--full-clip` 播放完整录制，或添加 `--motion-file` 并提供兼容的 JSON 清单路径，以使用其他片段。

第三方声明：[EngineAI 奖励](LICENSE.engineai)、[Humanoid-Gym](LICENSE.humanoid_gym)
和 [AMP](../../../../algorithms/rsl_rl/amp/LICENSE.engineai)。
