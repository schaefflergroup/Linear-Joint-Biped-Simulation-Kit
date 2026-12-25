# Schaeffler locomotion

**English** | [简体中文](README_zh-CN.md)

Train the floating-base biped to follow velocity commands. Run these commands
from the repository root after [installation](../../../../../README.md#install-on-windows).

## Train

Start with PPO on flat terrain. Set `--num_envs` to fit your GPU.

```powershell
python scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --headless --num_envs 64 --device cuda:0 agent.device=cuda:0
```

Change `--task` to select a different preset:

| Goal | Training task |
| --- | --- |
| Add an adversarial motion prior (AMP) from the [running clip](data/README.md) | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-v0` |
| Train on uneven ground | `Isaac-Velocity-Rough-Schaeffler-Bipedal-Leg-v0` |
| Command actuator lengths on the linked joints | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Linear-v0` |
| Include actuator delay and friction | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Delayed-Friction-v0` |
| Use [drive encoders](../../../../../docs/actuators/drive_feedback.md) | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Drive-Feedback-v0` |
| Skip display-joint updates | `Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-Fast-v0` |

The standard tasks command rotary output-joint angles. The `-Linear` tasks
command actuator lengths directly while retaining rotary output-joint observations.

See [registered tasks](__init__.py) for other combinations. Use one GPU for AMP.

## Monitor and resume

Checkpoints and event files are in `logs/rsl_rl/<experiment>/<run>/`.
Run `tensorboard --logdir logs/rsl_rl` in a second terminal to view progress.
To resume, use the same training task and configuration overrides, then add
`--resume --load_run "<run>" --checkpoint model_100.pt`, substituting your
run directory name and checkpoint filename. The saved `params/` files record
the run's configuration.

The runner does not restore the environment's curriculum step counter. Set
`env.rewards.track_linear_velocity.params.step_offset` to the completed control
steps per environment, including any previous resume offset. For example,
append `env.rewards.track_linear_velocity.params.step_offset=32000` when
continuing a curriculum at 32,000 control steps. Use the same offset for
`env.rewards.track_com_linear_velocity.params.step_offset` if that reward is
enabled. Count policy/control steps, without multiplying by `num_envs` or
physics substeps; leaving the offset at zero restarts the tracking schedule.

## Play and export

Insert `-Play` before `-v0` in the training task ID and supply the path to
your checkpoint. For example, for an AMP policy:

```powershell
python scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-AMP-Play-v0 --checkpoint "C:/path/to/model_100.pt" --num_envs 1 --real-time --device cuda:0 agent.device=cuda:0
```

The launcher writes `exported/policy.pt` and `exported/policy.onnx` next to
the checkpoint.

## Replay the reference motion

View the recorded joint poses without a policy or physics integration:

```powershell
python scripts/reinforcement_learning/rsl_rl/replay.py --task Isaac-Velocity-Flat-Schaeffler-Bipedal-Leg-v0 --device cuda:0 --speed 0.5 --loops 1
```

Add `--full-clip` to play the entire recording or `--motion-file` followed by
the path to a compatible JSON manifest to use another clip.

Third-party notices: [EngineAI rewards](LICENSE.engineai),
[Humanoid-Gym](LICENSE.humanoid_gym) and [AMP](../../../../algorithms/rsl_rl/amp/LICENSE.engineai).
