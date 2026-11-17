# PD baseline 静止姿态与接管内收问题：审查建议

2026-11-17，基于 `feat/go1-pd-baseline` / `b482a92`。本轮切回此分支并审查源码，没有修改任务、奖励、控制参数、部署保护或启动训练。

**同日后续：已完成真实 PhysX 检查。** 用户明确目前实机未观察到三足倾向。本次确认名义平地零指令下存在策略主动内收和静止承重不均，不能将此前 Newton 的三足现象套用于当前实机。后续的实测数据、边界和更新后的实施建议，以[实际仿真报告](../artifacts/go1_standing_review_20261117/README.md)为准；以下保留的是仿真前的源码审查和初步建议。

## 观察与解释边界

用户报告：PD baseline 接管后机身下降、后腿内收，后退时有碰膝；DeployV1 还表现出部分腿不协调、落脚点差。单张实机照片能显示姿态，但不能判断接触力、打滑或某足是否整周期未离地。运动中支撑足暂时固定在地面是正常的；若长期不换步、或承重时相对地面滑动，才需要分别检查接触时序和滑移。左右不对称还可能涉及负载、跟踪和地面差异，不能只归因于 reward。

默认 q0 是动作 offset 和 reset 参考，不是现有 Actor 必须维持的姿态。部署在标定/READY 阶段先保持 q0，接管后执行 q0 + 0.25 * action；如果策略在零指令下输出非零动作，它可以选出另一种静止姿态。PD 负载下也存在实际 q 与 target 的静差，不能要求实际关节严格等于 q0。

已知训练/部署 calf 角度边界差异独立记录。本轮不通过放宽硬件限位或裁剪动作来解决它。

## 已确认的源码缺口

1. `source/himloco_lab/himloco_lab/tasks/locomotion/mdp/commands/commands.py` 的 `_resample_command` 覆盖父类但没有采样 `is_standing_env`；`_update_command` 没有父类最后的 standing 三维清零操作。因此仅增加 `rel_standing_envs` 不生效。
2. 当前 `min_command_norm=0.2` 只处理 vx/vy，yaw 仍由 heading 生成，零平移不是完整静止。训练默认 `rel_heading_envs=1.0`，指令重采样间隔 10 秒，episode 最长 20 秒。
3. `mdp/rewards.py:stand_still` 已有默认姿态 L1 偏差函数，但当前 `RewardsCfg` 没有启用。另一个 `joint_position_penalty` 同样未启用，且它会在运动时惩罚姿态偏离，不能当作纯静止项直接打开。
4. 单纯 reset 到 q0 不会迫使训练中的 Actor 在零指令下保持 q0。baseline 的 joint reset 还使用 0.5–1.5 的姿态倍率随机化。
5. baseline 未启用足距、非足部接触、air-time variance 或脚滑 reward。静止姿态约束不会自动保证运动时的四足支撑或摆腿净空。

## 实际运行的有限验证

`logs/standing_posture_review_20261117/audit_commands.py` 从实际源码 AST 提取上述两个方法，使用 CPU Torch 和合成缓冲区执行；不是物理仿真。

4096 环境，seed=1，配置 `rel_standing_envs=0.25`：

- standing 标记采样数：0。
- xy 为零的命令：131；xyz 三维完全为零：0。
- 人工标记 1024 个 standing 环境后，更新函数仍让全部 1024 个保留非零命令。

结果见 `logs/standing_posture_review_20261117/command_audit.json`。该验证证明当前方法没有实现 standing 语义，不证明它是实机问题的唯一原因。

## 建议的最小实验

另建 PhysX PD 任务变体，保留 baseline 对照；先只改变静止命令覆盖和静止姿态 reward：

- 每次 reset 随机选择约 10% episode 全程零指令，避免固定 env 编号与地形/高速组绑定。
- 其余 episode 起始安排 1–2 秒零指令；在存活到中段的 episode 再安排一次 1–2 秒零指令，训练运动→停步→再运动。起始零指令能让每个 episode 都遇到静止；提前终止的 episode 不可能保证完整完成后续窗口。
- 必须在 heading 更新后对 standing mask 强制设置 `[vx,vy,wz]=[0,0,0]`；mask 同时传给静止 reward。只靠概率重采样不能保证每个 episode 都有静止。
- 第一版默认姿态 L1 偏差权重建议 -0.1，仅在显式 standing mask 下生效。可加约 0.03–0.05 rad 容忍区，减少对正常 PD 静差的惩罚；这是待实测的初值。
- q0、PD40/1、action scale、机身高度 target=0.30/weight=-1、heading 运动阶段、rough terrain、随机化、HIM 算法均保持。暂不同时恢复 DeployV1 的高度、低速门限及 heading 比例改动。
- 避免以“实际速度已接近零”作为唯一启用条件，否则刹车失败时反而收不到约束。静止指令触发奖励，可短暂渐入以容许正常停步。
- 在阶梯/斜坡上柔和约束 q0，不硬锁关节；如有明显地形冲突，再做地形条件化的对照。

预期改善零指令接管、站姿和停步恢复，但不能保证消除运动中的内收或后退碰膝。若静止改善、运动内收仍在，下一轮单独对照弱 hip 姿态或最小足距约束；不先同时加入多项新 reward。

## 必须测量的结果

- 全静止命令真实占比、每 episode 静止秒数与覆盖率；heading 开启时 yaw 也确实为零。
- q0 邻域无/微扰接管与长时站立；每关节 raw action、target、measured q、dq，区分策略主动内收和跟踪误差。
- 左右前/后足的机身坐标横向位置、四足接触比例、最长连续悬空时间、承重滑移；防止以“存活”误判步态正常。
- 默认姿态偏差、实际机身高度和 tilt；前进/后退/横移/原地转向及 move-stop-move 的速度跟踪、膝净空与限位候选拒绝。
- 平地和 rough 分开评估，保留原 baseline 和 DeployV1 作为参考。正式训练从随机初始化；若先微调，仅作为 warm-start 预实验单独标记。
