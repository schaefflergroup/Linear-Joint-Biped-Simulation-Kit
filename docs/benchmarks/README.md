# Actuator benchmarks

**English** | [简体中文](README_zh-CN.md)

Measure Full/Fast actuator computation and check numerical agreement using
synthetic mechanisms. Run these commands from the repository root in your
[Isaac Lab environment](../../README.md#install-on-windows):

```powershell
python scripts/benchmarks/benchmark_linear_linkage_actuator.py --headless --device cuda:0 --num-envs 4096 --steps 200 --warmup-steps 20 --topology both --command-mode output_joint_position --full-display
python scripts/benchmarks/benchmark_parallel_transmission_actuator.py --headless --device cuda:0 --num-envs 4096 --steps 200 --warmup-steps 20 --kind both --command-mode output_joint_position --full-rod-display
```

Each script reports milliseconds per compute call for the **whole batch**,
the Full/Fast timing ratio, and effort and control-state comparison results.
A failed comparison makes the script exit with an error.

- Adjust `--num-envs` to match your workload and available memory.
- Use `--device cpu` to measure CPU execution.
- Omit `--full-display` or `--full-rod-display` to exclude the optional display
  calculations from the Full model.
- Use `--help` to select other command modes and feedback settings.

Timings cover actuator evaluation, including Python dispatch and synchronized
CUDA work when using a GPU. PhysX stepping, rendering and training are excluded.
Run several repetitions with identical settings and record your GPU, software
versions and batch size when sharing results. These timings measure actuator
cost; measure your complete task separately to assess simulation throughput.
