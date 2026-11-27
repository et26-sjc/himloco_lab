# Go1 PD 站立与鲁棒性课程

训练任务是 `Unitree-Go1-Velocity-PD-Standing-Curriculum`，播放任务在末尾加 `-Play`。实验记录在 `logs/himloco_rsl_rl/go1_rough_pd_standing_curriculum`。使用 Isaac Sim 6.1、Isaac Lab 3.0 与 PhysX GPU，策略和物理周期分别为 20 ms、5 ms。Actor、Estimator、HIM-PPO 和 270/238/12 维接口沿用 Standing Support。

## 从头训练

```bash
cd /home/sjc/himloco_lab
conda activate himloco_lab
WANDB_PROJECT=himloco-go1-baseline_lab WANDB_MODE=online \
python scripts/himloco_rsl_rl/train.py \
  --task Unitree-Go1-Velocity-PD-Standing-Curriculum --headless \
  --num_envs 4096 --seed 1 --max_iterations 12000 \
  --logger wandb --run_name go1_pd_standing_curriculum_seed1 \
  --wandb_group go1-standing --wandb_tags go1 isaaclab3 physx pd standing dr
```

省略日志参数即可使用默认 TensorBoard。第 10,000 轮是与旧实验的同预算比较点。默认上限 12,000 轮，每 500 轮保存。续训提供 `--resume --checkpoint /path/to/model_5000.pt --max_iterations 7000`。续训的迭代数是追加值，课程和在线窗口统计从 checkpoint 恢复，环境按恢复的课程重新抽样。

## 接管和奖励

- 每个 reset 按 50% 概率尝试恢复 PhysX 下用原 PD 保持 `q0` 两秒后测得的承重姿态。根高采用真实局部地面加 0.30216 m。四只脚的支撑区域与中心都向真实地形发射垂直射线，只有全部有效且高度跨度不超过 5 mm 才采用该姿态。未通过几何检查的候选使用原 40 cm 冷启动和 0.5–1.5 倍关节角。贴地回合的实际占比受地形影响。
- Actor 首帧的上次动作和旧历史为零，延迟队列填满默认目标 `q0`。贴地实测关节角包含负载偏移，底层目标仍为 `q0`。
- 关节姿态使用 70% 实测角和 30% 位置目标，权重为 −0.06，四个 hip 的系数为其他关节的两倍。目标部分从初始零指令的第一步全权重计分。四足合计竖向载荷连续两个物理样本达到 25% 体重后，实测关节角、承重、三点高度和朝向立即全权重计分。触地状态锁存。仅运动转为零指令时采用 0.4 s 渐入。
- 静止四足承重权重为 −0.25，单足目标为 10% 体重，左右差容忍区为 5% 体重，前轴和后轴分别计算。中心、前髋中点、后髋中点共用相对局部地面的 28 cm 软下限。中心系数 0.30，最差的一端只补罚超过中心欠高的部分，系数 0.10。零指令姿态代价允许 5° 的航向偏差和 3° 的倾斜。全程 30 cm 中心高度参考和 −1.0 权重沿用旧配置。
- 原机身系足高项由腿部碰地项替换。PhysX 只读大腿、小腿到地形网格的法向力，同一腿取较大值。力在 3–12 N 内线性增加并饱和，四条腿、四个物理子步取平均，权重为 −0.30。去掉局部坡度后按 2–6 cm 残差跨度淡出，上下楼梯关闭。关节平方加速度也按四个子步取平均，其初始权重为 −6e−8。

## 课程与诊断

| 最早轮次 | 允许的执行器随机化 |
| --- | --- |
| 0–500 | 原 PD |
| 500–1,800 | 延迟逐步覆盖 0/5 ms，关节阻力和速度报告时间尺度达到全幅的 25% |
| 1,800–4,000 | 逐步引入 10/15 ms，阻力和报告时间尺度最高到 65%，独立 PD 增益最高 ±5% |
| 4,000–5,000 | 逐步引入 20 ms，表现允许时可达到全幅 |

全幅主组的延迟为等概率 10/15/20 ms。hip/thigh/calf 阻力分别为 0–0.2 / 0.1–0.3 / 0.2–0.4 Nm，三类共用均匀分位数。报告移位 7 ms、低通 2 ms 共用独立的 0.9–1.1 尺度。Kp、Kd 分别按 ±10% 采样。每回合重置时抽样，20% 锚点回合使用原 PD、零额外延迟和当前机械速度。当前 calf 上限仍为 35.55 Nm。需要做同任务的原 PD 对照时，可显式设置 `env.dynamics_profile=pd`。

每 250 轮用足量平地样本检查两种动力学的四足承重、站立偏航、正反低速换步、拖腿及提前倒地。连续两窗达标才向许可幅度靠近。样本不足时保持，持续不达标时幅度降低一小档。在线低速数据来自前后向 0.25–0.35 m/s 的显式指令。高速上限独立检查同档高速数据，每个检查窗口最多放宽 DR 或高速其中一项。

地形为 30% 平地、25% 粗糙、20% 斜坡、15% 下楼、10% 上楼。平地和粗糙地形的移动指令中，25% 是常规纯前向，速度分别为 0.35–0.80 和 0.35–0.60 m/s。15% 进入直行速度尾部。平地尾部条件达标后依次允许 1.0、1.2、1.5 m/s。低速纯前向和低速纯后退各占 12%，横移占 10%，原地转向占 8%，混合指令占 12%，宽范围后退占 6%。混合指令中，直接采样偏航速度和闭环航向各占一半。粗糙、斜坡、上下楼按当前地形行降低速度上限。平移死区 0.15 m/s。

静止和纯转向不推动地形课程。楼梯升级需要走过起始平台外的踏步。如果回合累计请求至少 1 m 平移且发生物理终止，可以从第一级台阶直接降级。楼梯法线、Symmetry、CaT、指令低通留作后续独立对照。

`Standing/cold/*` 和 `Standing/grounded/*` 分别记录首步、100 ms 和稳态承重。第 2,000 与 5,000 轮重点检查静止下限附近的比例、偏航 4–5° 及超过 5° 的比例、平地运动低于 24 cm 的比例。 `Curriculum/anchor/*` 与 `Curriculum/randomized/*` 记录升档依据，`Commands/*` 记录按策略时间抽样的分地形指令覆盖。

## 从 7,500 轮比较执行器随机化

`run_standing_dr_comparison.py` 从 7,500 轮恢复策略、价值网络、Estimator、两个 Adam 优化器和累计计数，只新增执行器 DR 续训。对照直接读取原训练的同轮次 checkpoint。脚本核对两组环境数、种子、累计步数、平地速度上限和对照的执行器 DR 状态。续训重新采样环境，原训练的对照来自连续 rollout。

```bash
conda activate himloco_lab
python scripts/himloco_rsl_rl/run_standing_dr_comparison.py \
  --checkpoint logs/himloco_rsl_rl/go1_rough_pd_standing_curriculum/2026-11-25_21-48-26_go1_pd_standing_curriculum_seed1/model_7500.pt \
  --num-envs 4096 --iterations 4500 --min-full-dr-iterations 2000 --seed 1 \
  --output logs/go1_standing_dr_7500_to_12000_seed1
```

`--iterations` 是额外训练轮数。以上命令会训练 4,500 轮并使用原分支的 `model_12000.pt` 作同预算对照。启动时 DR 幅度为 0.10，新增延迟为 0 或 5 ms，同时小幅随机化阻力和速度报告。原 PD 锚点为 20%，平地前速上限固定为 1.0 m/s。第 7,875、8,375 和 9,000 轮的许可上限分别为 0.25、0.65 和 1.0。每 125 轮按承重、低速正反走、腿触地与终止率决定幅度可否提前扩大。

本次对照设置一条逐步上升的幅度下限，最晚在第 9,750 轮进入全幅并保持到结束。固定过程允许课程在承重或跟踪达标较慢时仍覆盖完整动力学。回合可以在约 10 个更新内自然换成全幅采样。结束时验收至少 2,000 个换档后的全幅更新，以及实测 0/10/15/20 ms 档位均有样本。日志分别记录 `Curriculum/dr_required_progress`、`Curriculum/dr_progress` 和 `Dynamics/active_delay_*ms_fraction`。原静止航向指标继续记录。

结束后对起始 7,500 轮、原 12,000 轮与新增 DR 12,000 轮做同初态 PhysX 回放。平地对照包含零延迟、15/20 ms 仅动作延迟、20 ms 名义组合。地形对照包含原 PD 和仅加 20 ms 延迟。统计前进横摇、速度波动、10 秒偏航、站立与走停承重、上下楼梯通过率和候选目标角范围，结果写入 `summary.json`。台阶通过指 20 秒内保持在 ±1 m 走廊并沿指令方向走满 3.8 m。

## 短测和播放

```bash
python -m unittest discover -s tests -q
python scripts/himloco_rsl_rl/validate_go1_standing_curriculum.py \
  --output logs/go1_standing_curriculum_validation/physx_reset_contract.json

python scripts/himloco_rsl_rl/play.py \
  --task Unitree-Go1-Velocity-PD-Standing-Curriculum-Play \
  --checkpoint /path/to/model_2000.pt --num_envs 16 --velocity 0 0 0
```

Play 默认用原 PD。可用 `env.dynamics_profile=nominal` 复测固定的名义对齐动力学。短程 checkpoint 用于核验启动和推理，运动质量需评测正式训练保存的权重。

本机通过了 55 项回归测试，包括中速纯直行覆盖、mixed 偏航模式、楼梯第一级跌倒降级和四足载荷锁存。256 环境物理验证开启训练质量、质心随机化，两次 reset 中原 PD 的 105 个贴地样本和全幅 DR 的 92 个贴地样本均在首步四足承重，前 200 ms 的大腿和小腿地面接触峰值均为 0 N。验证也检查了地形速度上限、零动作历史、`q0` 延迟预填和 20 步走停渐入。4,096 环境从头训练 3 轮并写出 W&B 离线日志。从植入全幅课程进度的短测副本恢复后再训练 1 轮，累计计数达到 1,638,400。对应 checkpoint 通过 100 步确定性 headless Play。
