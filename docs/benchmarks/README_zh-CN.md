# 执行器基准测试

[English](README.md) | **简体中文**

使用合成机构测量 Full/Fast 执行器计算耗时，并检查数值一致性。在仓库根目录、
[Isaac Lab 环境](../../README_zh-CN.md#install-on-windows)中运行以下命令：

```powershell
python scripts/benchmarks/benchmark_linear_linkage_actuator.py --headless --device cuda:0 --num-envs 4096 --steps 200 --warmup-steps 20 --topology both --command-mode output_joint_position --full-display
python scripts/benchmarks/benchmark_parallel_transmission_actuator.py --headless --device cuda:0 --num-envs 4096 --steps 200 --warmup-steps 20 --kind both --command-mode output_joint_position --full-rod-display
```

每个脚本会报告整个**批次**每次计算调用的毫秒数、Full/Fast 耗时比，以及力或转矩与控制状态的比较结果。
比较失败时，脚本会报错退出。

- 根据工作负载和可用内存调整 `--num-envs`。
- 使用 `--device cpu` 测量 CPU 执行耗时。
- 省略 `--full-display` 或 `--full-rod-display`，可在 Full 模型中排除可选的显示计算。
- 使用 `--help` 查看其他命令模式和反馈设置。

耗时包含执行器计算、Python 调度，以及使用 GPU 时经过同步的 CUDA 工作；不包含 PhysX 步进、渲染和训练。
请在相同设置下重复运行数次，并记录 GPU、软件版本和批次大小，以便分享结果。这些数据衡量的是执行器开销；
要评估仿真吞吐量，请单独测量完整任务。
