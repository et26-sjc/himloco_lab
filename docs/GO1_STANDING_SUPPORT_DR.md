# Go1 Standing Support 动力学随机化

`Unitree-Go1-Velocity-PD-Standing-Support-DR` 继承 Standing Support。奖励、指令排程、课程、地形、HIM-PPO 和 270D Actor 输入结构沿用原任务。该实验在 PhysX 上改变关节被动阻力、目标交付时间以及关节速度的报告方式。训练结果进入 `logs/himloco_rsl_rl/go1_rough_pd_standing_support_dr/`。

## 参数

| 项目 | 训练任务 | `-Play` 固定名义配置 |
|---|---|---|
| 髋阻力上限 | 0–0.2 N·m | 前 0.134704，后 0.185037 N·m |
| 大腿阻力上限 | 0.1–0.3 N·m | 前 0.271561，后 0.165533 N·m |
| 膝阻力上限 | 0.2–0.4 N·m | 前 0.461305，后 0.324121 N·m |
| 目标交付延迟 | 10、15、20 ms 等概率 | 20 ms |
| `dq` 报告 | 移位 `7 × s ms`，低通时间常数 `2 × s ms`，`s ~ U(0.9, 1.1)` | 移位 7 ms，低通时间常数 2 ms |
| PD 与主动上限 | 40/1，髋和大腿 23.7 N·m，膝 35.55 N·m | 同训练 |

每个环境在回合 reset 时抽取一次摩擦分位数。三类关节共用该分位数，每一类的四条腿共享对应值。动作延迟和 `dq` 尺度分别独立抽样，12 个关节共享各自参数。本项目使用 PhysX 的绝对静摩擦和动摩擦，二者均设为同一个阻力上限，黏性摩擦为零。原 Isaac Gym 的有界零速驱动在近零速度时允许微小蠕动。单关节测试已经验证了这里的绝对阻力量级和载荷独立性。

50 Hz 的原始策略动作仍用于 `last_action` 和 smoothness。动作管理器照常把动作转换成绝对位置目标，再以 200 Hz 交付上一份到期目标。部分 reset 用该环境的默认站姿填入目标队列。PD 以当前机械位置和速度计算力矩。每个物理步完成后，速度报告缓存做低通，依据移位时间线性插值。Actor 和 Critic 仍读取同一组 12 维速度项，原有缩放、噪声和顺序沿用。重置关节状态之后，用新机械速度填充报告缓存。

固定名义配置用文档里的前后分组摩擦值。17.812931 ms 的名义请求延迟在 5 ms 网格上按下一物理边界取为 20 ms。前膝名义阻力高于训练上界，可作为单独的泛化评测点。名义测评关闭原有扰动与观测噪声，接触材料摩擦固定为 1。

首轮保留原 Standing Support 的足地随机化、PD 增益和主动限幅，以隔离关节阻力及两条时序路径。原文还为每个环境分别抽取 ±10% 的 Kp 和 Kd 尺度，12 个关节共享这对尺度。其主动限幅为全关节 23.7 N·m。后续消融可用 `'env.scene.robot.pd_gain_scale_range=[0.9,1.1]'` 启用增益随机化。全关节限幅可通过实验配置中的 `scene.robot.actuators.base_legs.actuator_effort_limit` 单独控制。

## 配对短训

两组均从同一份 Support 权重恢复网络和优化器。当前 Runner 的 `--max_iterations` 是额外更新轮数，恢复时环境和课程重新初始化。

```bash
cd /home/sjc/himloco_lab
conda activate himloco_lab
support=logs/himloco_rsl_rl/go1_rough_pd_standing_support/2026-11-18_17-34-50_go1_pd_standing_support_seed1/model_10000.pt

python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Support-DR --headless --num_envs 4096 --seed 1 \
  --resume --checkpoint "$support" --max_iterations 600 --logger tensorboard --run_name support_dr_resume600

python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Support --headless --num_envs 4096 --seed 1 \
  --resume --checkpoint "$support" --max_iterations 600 --logger tensorboard --run_name support_control_resume600
```

使用在线 W&B 时可改为 `--logger wandb` 并为每条短训命令显式传入不同的 `--wandb_run_id`。两组独立记录训练累计步数。

## 同协议回放

```bash
python scripts/himloco_rsl_rl/play.py \
  --task Unitree-Go1-Velocity-PD-Standing-Support-DR-Play \
  --checkpoint "$support" --num_envs 1 --velocity 0.3 0 0 --real-time

for dynamics in pd aligned-nominal; do
  python scripts/himloco_rsl_rl/compare_standing_policies.py --headless --device cuda:0 \
    --support "$support" --terrain plane --replicas 8 --dynamics "$dynamics" --deployment-start \
    --cases stand forward_03 forward_06 backward_03 move_stop_move \
    --output "logs/support_dr_comparison/$dynamics"
done
```

回放先用默认姿态目标站稳。接管后保持零指令，1 秒内渐入策略动作，2 秒时给出运动指令。以此近似真机接管和起步的时序。用第一步机身垂向速度、前足宽度、转停承重、速度跟踪、后膝高度和小腿接触做比较。

## 已验证

- 40 项 CPU 回归测试覆盖原有任务、整包动作延迟、部分 reset、分数移位和两组任务配置的隔离。
- 48 环境运行时断言验证了实际关节阻力、可选增益范围、三个子步交付时刻、Actor/Critic 报告速度、原始动作历史和部分 reset。
- 64 环境续训 1 轮及 4096 环境续训 3 轮均成功。4096 环境新增 1,228,800 步，Actor、Critic 和 Estimator 参数均更新，两个优化器分别增加 60 次 minibatch 更新，保存了 `model_10003.pt`。
- 新 Play 入口完成 100 步无界面推理，Actor 输入保持 270D。
- Support 10000 和 Balance 9000 在原 PD 和名义动力学中分别完成平地配对回放，每个工况 8 个副本，未观察到提前终止。[评测目录](../logs/go1_standing_support_dr_validation_20261124/)

旧 Support 的动力学敏感性回放

| 指标 | 原 PD | 固定名义动力学 |
|---|---:|---:|
| 稳态静止前足横向间距 | 31.8 cm | 32.0 cm |
| 0.3 m/s 起步首秒机身垂向速度绝对值 P95 | 0.048 m/s | 0.100 m/s |
| 0.6 m/s 指令下的实际平均前向速度 | 0.527 m/s | 0.716 m/s |
| −0.3 m/s 后退时后膝刚体原点高度 P05 | 5.2 cm | 4.2 cm |

上述数据来自同一份旧权重。后续比较两组续训后的策略时，也使用这套固定名义模型及相同回放协议。

## 零指令接管试验

`Unitree-Go1-Velocity-PD-Standing-Takeover-DR` 从 Standing Support DR 继承地形、课程、承重奖励和任务动力学。两项附加代价仅在最终速度指令为零且地面较平时生效。足印内的地面高度跨度在 `0.02–0.08 m` 间时逐渐减弱，相关射线无效时跳过相应代价。

- `standing_front_hip_target` 读取进入延迟队列前的左右前髋位置目标。用校准站姿作参考，两侧分别惩罚向外超过 `0.05 rad` 的部分，以 `0.10 rad` 归一化后平方、限幅并平均。权重为 `−0.15`。
- `standing_height_floor` 分别计算机身根部和前髋中点的离地高度，下限是 `0.275 m` 和 `0.281 m`。前髋下方的地面用现有宽扫描器的前部射线估计。取两处短缺中较大的一处，以 `0.04 m` 归一化后平方并限幅，权重为 `−0.15`。零指令持续 `0.3 s` 后到达全权重，非零指令和环境重置清空计时。低于下限 `2 cm` 时，满权重下的代价为 `0.0375`。原来对 `0.30 m` 的高度项继续使用。

正式训练使用完整的文档摩擦和延迟分布，从随机初始化跑 `10000` 轮。使用 `--policy_init_seed` 记录初始参数指纹，方便以后与同奖励、原 PD 动力学的 `Unitree-Go1-Velocity-PD-Standing-Takeover` 配对。两任务保留既有足地接触参数和其他随机化。配对任务间的差异是附加关节阻力、目标延迟和速度报告模型。

```bash
cd /home/sjc/himloco_lab
conda activate himloco_lab
WANDB_PROJECT=himloco-go1-baseline_lab WANDB_MODE=online \
python -u scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Takeover-DR --headless --device cuda:0 \
  --num_envs 4096 --seed 1 --policy_init_seed 1 --max_iterations 10000 \
  --logger wandb --run_name takeover_dr_v2_seed1 --wandb_group go1-standing-support \
  agent.save_interval=500 --wandb_tags go1 isaaclab3 physx pd takeover dr
```

原 PD 和名义动力学可分别用 `--dynamics pd` 和 `--dynamics aligned-nominal` 回放。两次回放都在默认位置目标下站稳，以同样的时间表接管。`segment=takeover` 的 `takeover` 字段包含目标与实测前髋的外展峰值、前足最大外张增量、最低机身高度、低于 27.5 cm 的时间占比和四足承重时长比例。这里的目标是执行器实际收到的目标，训练代价读取的是延迟之前的目标。

平地回放在 `takeover.trunk_at_hips` 分别报告左右前髋和左右后髋的高度均值、各对的最小高度及最大下沉、前端最大下沉那一帧的后端下沉、俯仰角，便于区分整机一起下沉和机头单独下沉。

```bash
python scripts/himloco_rsl_rl/compare_standing_policies.py --headless --device cuda:0 \
  --dynamics aligned-nominal --deployment-start --terrain plane --seed 1 --replicas 8 \
  --cases stand forward_03 forward_06 backward_03 move_stop_move \
  --support "$support" --candidate takeover "$takeover_checkpoint" \
  --output logs/takeover_dr_v2_eval/plane_nominal
```

短训只检查训练入口、奖励计算和 checkpoint。正式评测等策略在固定前后向指令下能够持续移动，再比较同一条训练曲线上相邻 checkpoint 的接管、行走和小台阶表现。`takeover_dr_probe150` 是早期仅约束机身中心高度的原型记录。旧 Support 10000 可作为成熟策略回放参考。
