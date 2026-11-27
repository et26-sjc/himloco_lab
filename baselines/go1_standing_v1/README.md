# Go1 Standing v1：真机反馈有效的7500轮基线

Git标签：`go1-standing-v1-7500`。本目录包含原始checkpoint（含两个optimizer）、
对应CPU TorchScript、原训练配置、指纹与固定协议评测摘要。

这是用户报告真机接管、静止、走停和后退效果良好的版本。前进仍有轻微横摆，原地
转向和台阶部署能力仍有不足；它不是所有地形的最佳模型，也没有自动best筛选机制。
选择7500是基于用户真机反馈，而不是以训练总reward选取。

## 保存内容与边界

- `model_7500.pt`：原文件逐字复制，SHA256
  `a8c523c61e4fa45783d5839a90af6b13a7449a4b6e695ca4733e26b399eb6ecd`。
- `policy.pt`：Estimator+Actor，输入270D当前帧在前的六帧历史，输出12D归一动作；
  不依赖Critic或特权观测。CPU batch1/17/64与PyTorch对照误差均为0。
- `training/env.yaml`、`training/agent.yaml`、`training/standing_curriculum_env_cfg.py`：
  原训练目录直接复制，未改参数。
- `manifest.json`：模型/配置SHA、课程实际状态、版本、W&B身份、代码来源。
- `training_metrics.json`、`paired_eval_reference.json`：7401–7500轮训练摘要及
  后续固定初态PhysX评测的7500参照；不把仿真表现等同于真机全部能力。

原训练base commit为`7c8b241`，当时大量源码尚未跟踪，未保存完整diff。
本次兼容代码快照为`d8b2d3c`，保存的环境配置与原run文件逐字一致。
**原配置和模型可精确追溯，完整历史工作树与逐位重训复现不能承诺。**

有效训练条件为Kp40/Kd1、action scale .25、PhysX GPU、dt .005、decimation4、
4096环境、seed1、100 rollout steps，累计3,072,000,000 transitions。
7500轮的执行器DR进度实际为0，平地前速上限1.0m/s；已有质量/COM/接触材料等
原域随机化仍存在。“无执行器DR”不表示完全无随机化。

原W&B项目`himloco-go1-baseline_lab`，run `c6k4hmtu`，group `go1-standing`，
name `go1_pd_standing_curriculum_seed1`。原训练总预算12000轮，本目录选取其中7500。

流程历史标签为Isaac Lab 3.0 Early Access；实际editable distribution记录为
`isaaclab==17.0.2`，同时保留两种标识，避免把源码目录名当作pip版本。
Python3.12.15、PyTorch2.11.0+cu128、Isaac Sim6.1.0.0、Warp1.16.0。

## 检验与播放

```bash
conda activate himloco_lab
python baselines/go1_standing_v1/verify.py
python scripts/himloco_rsl_rl/play.py \
  --task Unitree-Go1-Velocity-PD-Standing-Curriculum-Play \
  --checkpoint baselines/go1_standing_v1/model_7500.pt \
  --num_envs 16 --velocity 0.6 0 0
```

## 原始训练命令与未来固定名义条件实验

原训练命令：

```bash
WANDB_PROJECT=himloco-go1-baseline_lab WANDB_MODE=online \
python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Curriculum --headless \
  --num_envs 4096 --seed 1 --max_iterations 12000 \
  --logger wandb --run_name go1_pd_standing_curriculum_seed1 \
  --wandb_group go1-standing --wandb_tags go1 isaaclab3 physx pd standing dr
```

原配置允许课程升档，但该次训练的7500权重实际DR进度为0。
未来若专门研究这套基线的名义PD条件，应显式在新训练命令后添加：

```bash
env.dynamics_profile=pd env.standing_curriculum.enable_speed_curriculum=False
```

这是固定有效条件的新实验，不能称为原命令的逐字重现。续训需遵守checkpoint课程
配置一致性，不要把新配置直接强塞进原checkpoint。本次目标软墙实验使用独立任务
和续训副本，不覆盖本目录或原日志。

## 部署契约

用户确认当前硬件副本停机范围为hip±1.067198、thigh[-1.067198,4.521]、
calf[-2.838,-.817758]rad。仓库的历史Python/C++部署guard仍有旧窄值；本存档没有
替换它们。目标角、实测角和SDK保护需与实际部署副本分别核对。
网络输出不是绝对位置：目标为`q0+.25*action`，按真实关节名映射，不重复缩放。
