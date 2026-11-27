# Go1 PD Standing：候选 baseline

2026-11-17，分支 `feat/go1-standing-baseline`，从已验证的 `feat/go1-pd-baseline` / `b482a92` 开发。原任务 `Unitree-Go1-Velocity-PD` 保持原配置；新增 `Unitree-Go1-Velocity-PD-Standing` 和 `Unitree-Go1-Velocity-PD-Standing-Play`。候选实现已通过工程验证，尚未完成10000轮训练或证明姿态/真机效果改善。

2026-11-18 更新：已完成 10,000 轮训练及最终权重的 PhysX 对照。静止内收明显减轻，平地零指令仍出现右后足不承重，持续前进跟踪弱于原 PD。完整训练、回放及交叉初姿数据见 [最终策略评估](artifacts/go1_standing_evaluation_20261118/README.md)。下文保留初始设计和工程验证记录。

## 动机和设计

[实际 PhysX 站姿检查](artifacts/go1_standing_review_20261117/README.md)确认旧策略在名义平地零指令下会主动输出内收目标，接管后机身下降、足距变窄；两种启动条件均复现。这不等同于用户实机出现三足步态，也不排除真实负载/跟踪差异。

原自定义速度命令类遗漏了原生standing采样和heading后的三维清零。为了保留已验证baseline的行为，本次在新命令子类实现此功能，仅由新任务使用；没有直接改变旧类。

| 项目 | 新任务配置 |
|---|---|
| 全程静止episode | 每次reset独立随机抽样，概率0.10；不固定env编号 |
| 其他episode开头 | 三维零命令1–2秒 |
| 首段运动 | 6–8秒，沿用baseline速度分布与heading |
| 中途停步 | 三维零命令1–2秒 |
| 此后 | 恢复原10秒命令重采样 |
| 静止姿态项 | `standing_joint_pose`，权重−0.05，12关节默认角偏差的L1 sum |
| 关节容忍区 | 每关节0.03rad以内不计入成本；超出部分求和 |
| Play | 禁用训练停步排程；固定命令与原Play用法相同 |

每个正常reset的episode立即遇到零命令；提前终止时不保证完整完成起始或中段窗口。训练Runner保留原来的随机首episode长度，首次部分episode可能较短。全程静止比例是按episode抽样概率，不是保证任何时刻恰好10%环境静止。中途停步为活到该时间的episode提供move-stop-move覆盖。

静止判定使用最终物理命令，而非实测速度。显式静止在heading计算后强制三维为0；其余平移与yaw分别以1e-6（m/s、rad/s）的数值容差判断全零。基线0.2m/s的平移门限保持：例如(0.1,0,0)变成完整零命令，同样受静止姿态约束；(0.1,0,0.3)变为原地转向，(0,0,0.05)仍是慢转，不施加此项。没有新增yaw死区或改动低速门限。

奖励为软成本，站立也允许因受扰或地形改变姿态和迈步；不强制每足等承重，不硬锁q0，也不把默认姿态的足距作为行走硬指标。实际PD承重有静差，因此加入0.03rad容忍区。

其余配置保持原PD：官方Go1 USD、q0、Kp40/Kd1、action scale0.25、dt0.005×decimation4、rough terrain/随机化、原有11个reward、机身高度target0.30/weight−1、运动heading比例、HIM-PPO/Estimator/网络和45/270/238维接口。初始姿态随机化仍是原0.5–1.5倍率，没有为了站姿演示关闭训练随机化。新Runner仅改experiment_name=`go1_rough_pd_standing`。

## 指标与对比注意事项

新增reward自动出现在`Episode/rew_standing_joint_pose`和`Episode_Reward/standing_joint_pose`。命令模块另记录：

- `Metrics/base_velocity/standing_fraction`：本批reset episode的有效静止采样比例。
- `Metrics/base_velocity/standing_seconds`：本批reset episode平均静止秒数。
- `Metrics/base_velocity/standing_posture_l1`：静止时的原始姿态L1偏差（未扣容忍区，单位rad）。
- `Metrics/base_velocity/moving_error_vel_xy`、`moving_error_vel_yaw`：仅对非零命令样本统计的mean L2/mean absolute误差，**不是RMSE**；本批episode没有运动样本时不记录，不填假0。

以上是按reset批次汇总的诊断；Runner照常对日志批次求均值。原全episode指标也保留，便于追溯。静止样本增加会改变总体tracking reward和误差，不能仅用全episode平均值断言运动进步。原速度课程逻辑保持，其门限仍依据全episode奖励，可能受新增静止覆盖影响；正式验收需单独固定运动指令评估并检查课程进展。

## 已实际完成的验证

详见[机器可读结果](artifacts/go1_standing_baseline/validation.json)。

- CPU 20项测试全部通过：原14项回归和6项新测试。新旧完整配置逐项比较，只允许命令实现/排程和一个新reward不同；Runner仅实验名不同。包含部分reset隔离、随机episode抽样、heading不覆盖stop、小yaw排除、自然门限清零、关节选择和容忍区。
- 真实PhysX平地32环境×20秒排程：3个episode全静止，其余29个全部经历运动→中途静止。每个episode均有静止采样；强制timeout后初始命令清零、终止privileged观测与history等HIM合同通过。
- 同一集成测试实际完成100步rollout和1次PPO更新。Actor/Estimator参数最大变化约0.00439/0.00457，两个optimizer保存/加载成功；policy45、history270、critic238、action12。
- CLI 32环境、2轮原rough任务，W&B offline+TensorBoard日志正常，checkpoint成功保存。
- CLI 4096环境、3轮原rough任务，1,228,800 transitions，loss有限，无OOM；从model3恢复1轮至model4，1,638,400 transitions。PPO和Estimator optimizer step均60→80。
- model4完成4环境、100步headless Play；Play禁用排程。这里的策略仅训练4轮，不能宣称已学会行走。
- model4独立CPU进程验证JIT/ONNX，batch1/7/64及32条真实rollout history；JIT最大误差0，ONNX最大误差约1.79e−7。
- 原baseline最终checkpoint SHA256仍为`3e2ec748f7657ac502334ce69e1275780ecf4cf63251c8afad7b25f5615b29f3`。

```bash
conda activate himloco_lab
python -m unittest discover -s tests
python scripts/himloco_rsl_rl/validate_go1.py \
  --task Unitree-Go1-Velocity-PD-Standing --flat --headless --num_envs 32 \
  --output logs/go1_standing_validation/recheck
```

本次原始日志位于`logs/go1_standing_validation/`，训练目录位于`logs/himloco_rsl_rl/go1_rough_pd_standing/`。checkpoint和二进制trace按原规则留本地，不加入Git。

## 正式训练与Play

正式对照从随机初始化开始。下列命令不带`--resume`或旧checkpoint；不将旧baseline微调结果混为从头训练结果。

```bash
conda activate himloco_lab
cd /home/sjc/himloco_lab
WANDB_PROJECT=himloco-go1-baseline_lab WANDB_MODE=online \
python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing --headless \
  --num_envs 4096 --seed 1 --max_iterations 10000 \
  --logger wandb --run_name go1_pd_standing_seed1 \
  --wandb_group go1-standing-baseline --wandb_tags go1 isaaclab3 physx pd standing
```

默认logger仍为TensorBoard；需要时将`--logger wandb`改为`--logger tensorboard`。最大训练轮数继承Go1的10000，可CLI覆盖。checkpoint自动保存两个optimizer，日志目录独立。

```bash
# 将路径改为正式训练的具体checkpoint。去掉--checkpoint则按新实验目录自动查找。
python scripts/himloco_rsl_rl/play.py \
  --task Unitree-Go1-Velocity-PD-Standing-Play \
  --checkpoint /path/to/model_10000.pt --num_envs 4 --velocity 0 0 0 --real-time

# 固定前进/后退/横移/转向测试时分别调整--velocity。
python scripts/himloco_rsl_rl/inspect_go1_standing.py --headless --device cuda:0 \
  --checkpoint /path/to/model_10000.pt --warmup 2 --output logs/standing_policy_review
```

恢复训练使用新任务和`--resume --checkpoint /path/to/model_N.pt`。原Runner的`--max_iterations K`表示**额外K轮**，例如从5000继续到10000应设置5000。环境状态/排程不保存在checkpoint，恢复时按正常reset重新开始episode；网络、optimizer和训练累计计数恢复，不保证仿真逐位续接。

导出格式不变：270D历史→Estimator+Actor→12D动作，可用原`validate_export.py`单独导出校验。Play仍默认不导出。新策略若用于现有部署包，需要更新对应JIT与完整SHA校验链；本次不修改部署包或保护，也没有连接真机。

## 升级baseline之前的验收

先完成正式训练，再和原PD最终模型同条件比较：长时零指令站立、自然清零的小命令、走停走、前进/后退/横移/原地转向及rough。至少检查实际/目标hip偏差、前后足距、逐足受力/滑移、膝净空、实际机身高度、速度跟踪和终止情况。不能只看reward总分，也不能保证静止改进自动解决所有运动问题。

若方向成立，可把本任务作为后续研究起点；旧PD任务与原checkpoint继续作为对照。目前只验证功能正确，尚不将其宣布为效果更好的baseline。

## Standing Straight 直行训练对照

`Unitree-Go1-Velocity-PD-Standing-Straight` 基于 Standing Balance。完成原命令抽样后，从非静止且 `vx` 在 `[0.25, 1.0] m/s` 的运动段中独立抽取 20%。这些段保留 `vx` 和持续时间，令 `vy=0、wz=0`，本段跳过 heading 换算。后续段重新抽样。约 7% 的运动段会命中，具体步数占比由 `Metrics/base_velocity/straight_motion_fraction` 记录。该指标按有运动样本的 reset 批次统计。可以通过 Hydra 参数 `env.commands.base_velocity.straight_probability` 调整概率。

静止排程、默认姿态代价、承重曲线和 `0.3 s` 承重渐入沿用 Balance。两套配置共享相同的地形、速度课程、PD、观测和 HIM-PPO 参数。Play 复用 Balance Play 的配置，`--velocity` 允许指定三维命令。独立实验目录为 `logs/himloco_rsl_rl/go1_rough_pd_standing_straight/`。

2026-11-22 的验证通过了 30 项 CPU 回归。用原命令采样器配对抽样，速度课程初期和末期的纯直行段占比约为 7.47% 和 6.72%。PhysX 平地 64 个环境完成走停排程测试，并验证 PPO 更新、checkpoint 加载与 JIT/ONNX。正式粗糙地形配置用 4096 个环境跑了 2 轮，共 819,200 步，日志和 checkpoint 正常。另用短测权重完成了 100 步无界面 Play。短测验证工程流程，步态和航向目标由完整训练后的配对回放验收。[短测记录](logs/go1_straight_validation_20261122/)

```bash
conda activate himloco_lab
WANDB_PROJECT=himloco-go1-baseline_lab python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Straight --headless \
  --num_envs 4096 --seed 1 --max_iterations 10000 \
  --logger wandb --run_name go1_pd_straight_seed1 \
  --wandb_group go1-standing-baseline --wandb_tags go1 isaaclab3 physx pd straight

python scripts/himloco_rsl_rl/play.py \
  --task Unitree-Go1-Velocity-PD-Standing-Straight-Play --num_envs 1 \
  --checkpoint /path/to/straight/model_10000.pt --velocity 0.6 0 0 --real-time
```

从随机初始化训练，以相同 seed 的 Balance 为主要对照。固定纯前向命令回放时，`compare_standing_policies.py` 的 `straight_path` 记录第 2–12 秒的航向变化、相对起始朝向的横移，以及完成整个窗口的副本数。建议同时检查 `0.3`、`0.6`、`1.0 m/s`，对中速两档先以航向变化绝对值中位数 ≤5°、横向位移中位数 ≤0.25 m 为目标。同步检查 `0.3 m/s` 四腿换步、走停后的逐足承重，以及原粗糙地形的终止率。台阶可允许短时调整朝向，主要比较通过率和持续走偏。

```bash
python scripts/himloco_rsl_rl/compare_standing_policies.py --headless --device cuda:0 \
  --support /path/to/support/model_10000.pt --balance /path/to/balance/model_10000.pt \
  --candidate straight /path/to/straight/model_10000.pt --terrain plane --replicas 8 \
  --cases stand forward_03 forward_06 forward_10 move_stop_move --output logs/go1_straight_comparison
```

## Standing Straight Yaw 训练对照

`Unitree-Go1-Velocity-PD-Standing-Straight-Yaw` 沿用 Straight 的纯前进采样和 Balance 的承重、姿态、走停排程。和 Straight 的训练配置只差 `straight_yaw_drift` 一项。Play 复用 Balance Play，独立权重目录为 `logs/himloco_rsl_rl/go1_rough_pd_standing_straight_yaw/`。

在每段显式纯前进命令内，用 `heading_w` 每步的有符号环绕差计算过去 `0.5 s` 的平均偏航速率。窗口填满才启用代价。每个环境独立维护窗口和命令段计数，停步、横移、转向、新段或 reset 都重新积累。默认容忍区 `0.005 rad/s`、归一化尺度 `0.05 rad/s`，代价系数 `−0.03`。用机身下方高度扫描判断地面起伏，`2 cm` 以内满权重，`2–8 cm` 线性衰减。这个门控只作用于新奖励。日志项为 `Episode/rew_straight_yaw_drift` 和 `Episode_Reward/straight_yaw_drift`。

已通过 36 项 CPU 测试，含窗口、跨 `±π`、命令切换、部分 reset 和地形门控。用已保存的 Balance 轨迹复算，代价与离线计算一致。PhysX 平地 64 环境完成排程、PPO/Estimator 更新、checkpoint 复载和导出验证。粗糙地形 4096 环境跑完 3 轮、1,228,800 步，新奖励项有非零记录。新 Play 入口通过 100 步无界面短测。完整训练后的偏航、步态和承重仍按下列工况验收。[短测记录](logs/go1_straight_yaw_validation/)

```bash
conda activate himloco_lab
WANDB_PROJECT=himloco-go1-baseline_lab WANDB_MODE=online \
python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Straight-Yaw --headless \
  --num_envs 4096 --seed 1 --max_iterations 10000 \
  --logger wandb --run_name go1_pd_straight_yaw_seed1 \
  --wandb_group go1-standing-baseline --wandb_tags go1 isaaclab3 physx pd straight yaw
```

从随机初始化开始，原 Straight 用于匹配采样的奖励消融，Balance 用于衡量运动和承重是否保持。用上面的配对脚本加入 `--candidate yaw /path/to/yaw/model_10000.pt`，以固定 `wz=0` 复测平地 `0.6`、`1.0 m/s` 航向和横偏，以及 `0.3 m/s` 四足换步。再用 `--staggered-stops --extended` 验证不同相位下前进及右转停步承重，用 `--terrain rough --extended --rough-levels 2 5 8` 验证原粗糙地形。域随机化使用与对照相同的配置。
