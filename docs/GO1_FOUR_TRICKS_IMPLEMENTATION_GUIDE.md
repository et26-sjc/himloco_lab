# Go1 Isaac Lab（HIMLoco）四项待验证 Trick 实现方法与避坑指南

> 本文档面向当前 `feat/go1-standing-baseline` 分支下的 `Unitree-Go1-Velocity-PD-Standing-Curriculum` 与 `HIM-PPO` 架构，系统整理四项待验证改进的**实现方案、代码落点、核心易错点与验收清单**。四项改进均建议保持独立配置开关，按单变量依次对照验证，避免混改导致无法归因。

---

## 总览与推荐验证顺序

| 序号 | Trick | 解决的核心痛点 | 主要改动层 | 推荐验证时机 |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **台阶姿态法线改为楼梯倾角** | 上下楼梯时水平姿态惩罚与自然抬头/低头冲突 | Reward（仅改奖励参考，不改观测） | DR 验证后单开开关对照 |
| 2 | **Symmetry（Mirror Loss / Data Augmentation）** | 前进重心微偏、直线横偏、左右承重/步态不对称 | `HIMPPO`（及 `HIMEstimator` / Critic） | **成熟权重续训先试 Mirror Loss；从头训优先 Data Augmentation** |
| 3 | **CaT + 软墙（关节部署限位）** | 上下 8–18 cm 台阶触发真机部署关节目标超限停机 | Reward（软墙）或 `HIMRolloutStorage` + `HIMPPO`（Soft-CaT） | 先做目标软墙快速对照，压不住再上 Soft-CaT |
| 4 | **指令速度低通滤波 / 斜坡平滑** | 起步/刹车瞬时阶跃导致的垂向颠动与停步偏载 | Command + **同步修改部署端** | 单独验证，务必保证训推一致 |

---

## Trick 1：台阶地形将 `orientation` 参考法线改为楼梯倾角

### 1.1 目标与核心边界
* **只改奖励，绝不改观测或物理重力**：策略输入中的 `projected_gravity`、物理仿真重力、真机部署 IMU 观测必须保持世界竖直定义不变。
* **物理依据**：现有 `flat_orientation_l2`（[velocity_env_cfg.py](../source/himloco_lab/himloco_lab/tasks/locomotion/velocity_env_cfg.py#L328)）全程要求机身保持 `0°` 水平。但实测 Go1 在 `0.6 m/s` 攀爬约 `21–22°` 楼梯时，自然上楼抬头约 `14°`、下楼低头约 `12°`。将踏步区的姿态参考适当向楼梯平均坡度对齐，可消除惩罚与自然爬楼姿态的对抗。

### 1.2 实现方法
1. **跨多踏面平面拟合（复用 `height_scanner`）**：
   * 在 `height_scanner`（`1.6 m × 1.0 m`，已按机身 yaw 对齐）中选取机身前后跨 **2–4 个踏面** 的点集（例如 `|x| <= 0.60 m, |y| <= 0.30 m`），对局部高度 $z(x, y)$ 做最小二乘平面拟合：
     $$z(x, y) \approx a x + b y + c$$
   * 机头前向平均坡角：$\theta_{\text{slope}} = \operatorname{atan}(a)$（$a > 0$ 表示机头前方地面更高，即面向斜坡/楼梯向上）。
2. **仅对齐部分俯仰角，横滚严格保持水平**：
   * 设定部分对齐系数 $\alpha$（首试 `0.60`）与安全限幅 $\theta_{\max}$（首试 `±15°`，即 `0.2618 rad`）：
     $$\theta_{\text{ref}} = \operatorname{clip}\!\big(\alpha \cdot \theta_{\text{slope}},\; -\theta_{\max},\; +\theta_{\max}\big)$$
   * **门控**：只在满足以下全部条件时启用非零 $\theta_{\text{ref}}$，否则目标退回 `0°`：
     * 所在地形为楼梯（`family >= STAIRS_DOWN`）；
     * 确实处于踏步区而非中央平坦平台（拟合窗内总高度跨度 `span > 0.03 m`，且所有射线有限）；
     * 以纵向移动为主（静止、纯原地转向、横移为主时退回 `0°`）。
   * **进出踏步区平滑**：对 $\theta_{\text{ref}}$ 做约 `0.3 s` 时间常数的一阶平滑（进入/离开踏步区不发生目标跳变），`reset(env_ids)` 时归零。
3. **构造目标参考重力方向并计算误差**：
   * 在标准右手系（`+X` 机头前、`+Y` 机身左、`+Z` 上）下：
     * 机头抬头 $\theta > 0$（绕 `+Y` 负向旋转）时，世界重力向量 $[0, 0, -1]^T$ 投影到该理想机身坐标系中为：
       $$\mathbf{g}^*_{b} = \begin{bmatrix} +\sin\theta_{\text{ref}} \\ 0 \\ -\cos\theta_{\text{ref}} \end{bmatrix}$$
     * 实测 `projected_gravity_b` 记为 $\mathbf{g}_b = [g_x, g_y, g_z]^T$。
     * 将误差定义为 $\mathbf{g}_b$ 与 $\mathbf{g}^*_b$ 的切向平方误差（或直接用 $\|\mathbf{g}_b - \mathbf{g}^*_b\|^2$，也可先将 $\mathbf{g}_b$ 绕机身 Y 轴反向旋转 $\theta_{\text{ref}}$ 得到 $\tilde{\mathbf{g}}_b$ 后计算 $\tilde{g}_x^2 + \tilde{g}_y^2$）：
       $$\tilde{g}_x = g_x \cos\theta_{\text{ref}} + g_z \sin\theta_{\text{ref}}, \qquad \tilde{g}_y = g_y, \qquad c_{\text{ori}} = \tilde{g}_x^2 + \tilde{g}_y^2$$
     * 校验退化性：当 $\theta_{\text{ref}} = 0$ 时，$\tilde{g}_x = g_x, \tilde{g}_y = g_y$，**精确退化为原版 `flat_orientation_l2`**（$g_x^2 + g_y^2$）！

### 1.3 极易出错的点（必防）
1. **俯仰角正负号写反（最高频 Bug）**：
   * 一旦把 $\sin\theta_{\text{ref}}$ 符号写反，上楼时反而会逼着机器人低头扎进台阶！
   * **验证铁律**：写 CPU 单测构造明确几何场景——机头前方高 $a = \tan(20^\circ) > 0$，机器人抬头 $12^\circ$（右手系 `pitch = -12°`，此时 `projected_gravity_b = [+sin(12°), 0, -cos(12°)]`），代入上式 $\tilde{g}_x = \sin(12^\circ)\cos(12^\circ) - \cos(12^\circ)\sin(12^\circ) = 0$，必须断言“抬头 $12^\circ$ 的代价为 `0` 且远小于水平姿态的代价”。
2. **用地形名硬编码上下坡方向**：
   * 本项目从中央平台向外走时，`pyramid_stairs` 实际是**下楼**，`pyramid_stairs_inv` 才是**上楼**；而且机器人可能倒退上下楼或斜切台阶。**必须直接由 yaw-aligned 高度扫描拟合出的 $a = \partial z / \partial x_{\text{body}}$ 决定符号**，绝不能用 `family == STAIRS_UP` 硬编码正负号。
3. **采样窗过窄，落入单个踏面或单级垂直立面**：
   * Go1 台阶踏面宽 `0.30 m`。如果误用窄扫描器 `base_height_scanner`（`0.3 m × 0.4 m`），射线可能全落在同一块水平踏面上（斜率骤降为 `0`）或横跨一个垂直阶梯边缘（斜率抖动极大）。必须使用宽 `height_scanner` 覆盖前后至少 `±0.5 ~ ±0.6 m`（跨 3–4 级踏面）。
4. **忘记屏蔽中央平台与静止态**：
   * 机器人出生在 `3.0 m × 3.0 m` 的平坦中央平台上，虽然 `family` 已经属于 `STAIRS_UP/DOWN`，但实际脚下是平地。若仅靠 `family` 门控而忘记看 `span`，且外圈射线扫到台阶边缘，会导致机器人在平地上站立时就被要求歪着身子。
5. **权重过弱导致“改了像没改”**：
   * 当前 `flat_orientation_l2` 权重仅 `-0.20`（末段仅占总负奖励约 `1.5%–2%`）。对照实验时应单独记录楼梯段的 `flat_orientation_l2` 分项和实际俯仰角分布，确认它确实产生了可测的梯度影响。

---

## Trick 2：Symmetry（Data Augmentation 与 Mirror Loss）

### 2.1 Go1 + HIMLoco 的完整矢状面镜像契约
本仓库关节顺序固定为 `GO1_JOINT_NAMES`（`FL/FR/RL/RR` 依次排 `hip` → `thigh` → `calf`），现有校验过的参考实现见 `logs/go1_takeover_v2_final_eval_20261125/next_baseline_audit/mirror_contract.py`。实施时**必须核对全部 5 个数据通道**：

| 数据通道 | 维度 | 镜像规则（矢状面 XZ 翻转） |
| :--- | :---: | :--- |
| **Action / Joint 向量** | 12 | 索引置换 `[1,0,3,2, 5,4,7,6, 9,8,11,10]`（FL↔FR, RL↔RR）；符号：`hip` 乘 `-1`，`thigh`/`calf` 乘 `+1` |
| **Policy 单帧观测** | 45 | `cmd[0:3] * [+1,-1,-1]`；`ang_vel[3:6] * [-1,+1,-1]`；`gravity[6:9] * [+1,-1,+1]`；`q_rel[9:21]`、`dq_rel[21:33]`、`last_act[33:45]` 均按 Joint 规则翻转 |
| **Policy 历史观测** | 270 | `reshape(..., 6, 45)` 对 6 帧逐帧应用 Policy 单帧镜像再展平 |
| **Critic / Next Critic 观测** | 238 | `[0:45]` 同 Policy 单帧；`base_lin_vel[45:48] * [+1,-1,+1]`；`base_ext_force[48:51] * [+1,-1,+1]`；`height_scan[51:238]` 按射线起点 `(x, y) → (x, -y)` 查表置换 `ray_ids` |
| **HIMEstimator 输出** | 3 + 16 | `pred_vel[0:3]` 自动满足 `[+1,-1,+1]` 监督；**`latent z[3:19]` 绝对不要手工指定符号或置换**，由网络在镜像样本上自主学习 |

### 2.2 两种实现形式及适用场景

#### 形式 A：Mirror Loss（推荐用于成熟权重续训，如从 7,500 / 12,000 轮微调）
* **做法**：Rollout 采集、GAE、PPO 概率比与 Critic 全部不变。在 [him_ppo.py](../source/himloco_lab/himloco_lab/rsl_rl/algorithms/him_ppo.py#L120-L185) 每个 mini-batch 中：
  1. 计算原始确定性动作均值 $\mu = \text{act\_inference}(obs)$（梯度仅传 Actor，Estimator 保持独立优化，即 `with torch.no_grad(): vel, z = estimator(obs)`）；
  2. 计算镜像观测的确定性动作均值 $\mu_{\text{mir}} = \text{act\_inference}(M_h(obs))$；
  3. 增加镜像损失：
     $$L_{\text{sym}} = \lambda_{\text{sym}} \cdot \text{MSE}\big(\mu,\; M_a(\mu_{\text{mir}})\big)$$
     首试建议从轻量 $\lambda_{\text{sym}} \in [0.05, 0.20]$ 起步（也可先对照 `mu_mir.detach()` vs 双向不 detach）；
  4. **同步增强 Estimator**：在 `estimator.update()` 中同时喂入 `(M_h(obs_batch), M_c(next_critic_obs_batch))`（纯监督 + SwAV，无 PPO ratio 问题），避免 Estimator 输出不对称的 `z` 反过来与 Actor Mirror Loss 对抗。

#### 形式 B：Data Augmentation（推荐用于从头训练，参考 Mittal 2024 式 (6) & RSL-RL `ppo.py`）
* **做法**：在 `HIMPPO.update()` 的每个 mini-batch 中将样本翻倍拼接 `[orig, mir]`：
  * **Estimator**：`obs_aug = cat(obs, M_h(obs))`，`next_critic_aug = cat(next_critic, M_c(next_critic))` → 正常调用 `estimator.update(obs_aug, next_critic_aug, lr=...)`；
  * **Critic**：`critic_aug = cat(critic, M_c(critic))`，`returns_aug = cat(returns, returns)`，`target_values_aug = cat(target_values, target_values)`；
  * **Actor（PPO Surrogate）**：
    * `obs_aug = cat(obs, M_h(obs))`，`actions_aug = cat(actions, M_a(actions))`，`adv_aug = cat(adv, adv)`；
    * **分母必须复用原 rollout 保存的 `old_actions_log_prob`**：`old_log_prob_aug = cat(old_log_prob, old_log_prob)`！
    * **计算量评估**：当前 4,096 环境单轮采集 `~6.0 s`、学习仅 `~0.45 s`，batch 翻倍后总单轮耗时只增加约 `6%–7%`，却白赚 2× 对称样本。

### 2.3 极易出错的点（必防）
1. **PPO 重要性采样分母写错（重大数学坑）**：
   * 镜像样本 $(M_s(s), M_a(a))$ 是对行为策略 $\pi_{\text{old}}(\cdot|s)$ 采出的样本做保体积变换得到的，其真实采样密度就是原 `old_actions_log_prob`，**不能用 $\pi_{\text{old}}(M_a(a)|M_s(s))$ 重算分母**（否则违背重要性采样定义）。
   * **直接推论**：已经高度收敛且 `std ≈ 0.18` 的成熟权重（如 `model_7500.pt`）**不适合直接切 Data Augmentation**——离线实测约 `92%` 的镜像样本 ratio 会落在 `[0.8, 1.2]` 之外被直接 clip 掉！因此：**续训用 Mirror Loss，从头训用 Data Augmentation**。
2. **自适应 KL 学习率被镜像样本污染（极隐蔽 Bug）**：
   * 在 `HIMPPO.update()` 计算 `kl_mean` 调整学习率时，**必须只使用原样本前半段**（`mu_batch[:N], sigma_batch[:N]` vs `old_mu_batch, old_sigma_batch`）。如果把翻倍后的镜像样本也算进 KL，策略初期轻微不对称会让 `kl_mean` 虚假飙高，瞬间把学习率砸死到 `1e-5`！
3. **漏掉 `HIMEstimator` 或手写 `latent z` 符号**：
   * HIMLoco 的 Actor 强依赖 Estimator 输出的 19D `[vel, z]`。若只镜像 Actor 而 Estimator 从未见过镜像样本，隐变量 `z` 仍带左右偏置；若强行给 `z` 手工指定正负号，则会破坏 SwAV 的 32 原型单位球面聚类结构。正确做法是**直接把镜像后的 270D 历史与 238D 下一帧 Critic 喂给 `estimator.update()`**。
4. **高度扫描 187 维射线用 `reshape + flip` 盲猜顺序**：
   * 不同 Isaac Lab 版本/扫描网格的 `GridPatternCfg` 展平顺序（row-major vs col-major）可能变化。**严禁硬编码切片翻转**，必须在初始化时读取 `ray_starts` 坐标，按 `(x, -y)` 最近邻动态生成 `ray_ids`，并断言最大坐标误差 `< 1e-6`、映射为双射且满足对合性 `M(M(x)) == x`。
5. **只盯 Mirror Loss 数值，忽略实际直线横偏与起步迟滞**：
   * 必须用两项真实验收指标检验：① 零指令接管偏航与左右载荷差；② `0.6 m/s` 纯前进 10 s 横向偏移中位数、机身横滚 RMS、以及从静止突然起步时的首秒响应（防止过强 Mirror Loss 在完全对称静止态引入短暂起步迟滞）。

---

## Trick 3：CaT（Constraints as Terminations）+ 软墙处理真机部署关节超限

### 3.1 问题定位与两级实现方案
真机部署（[contract.py](../go1_lab_deploy/go1_lab_deploy/himloco/contract.py#L40-L44)、[runner.py](../go1_lab_deploy/go1_lab_deploy/himloco/runner.py#L263-L281)）对候选位置目标 `q_target = q0 + 0.25 * action` 执行**硬拦截停机**（不裁剪），其范围严于训练 USD 限位：

| 关节类型 | 真机部署硬拦截范围 (`contract.py`) | 训练 USD 物理范围 | 推荐软墙内缩裕度（首试） |
| :--- | :---: | :---: | :---: |
| `hip` | `[-0.8029, +0.8029] rad` | `[-0.863, +0.863] rad` | `0.05–0.08 rad`（约 `±0.72–0.75`） |
| `thigh` | `[-1.0472, +4.1888] rad` | `[-0.686, +4.501] rad` | `0.05–0.08 rad` |
| **`calf`** | **`[-2.6965, -0.9163] rad`** | **`[-2.818, -0.888] rad`** | **`0.05–0.08 rad`（下限约 `-2.62 ~ -2.65`）** |

#### 方案 A（推荐首试对照）：双侧目标软墙惩罚
* 读取延迟队列前的策略候选目标 `q_target = action_term.processed_actions`（按关节名匹配部署限位）。
* 设内缩缓冲带 $m \in [0.05, 0.08]\text{ rad}$，计算双侧越界量：
  $$c_j = \max\!\big(0,\; (q_{\text{low},j} + m) - q_{\text{target},j},\; q_{\text{target},j} - (q_{\text{high},j} - m)\big)$$
* 归一化平方/Huber 惩罚（全程生效，包括楼梯！），不改 PPO 与 Storage，不改变导出 JIT 接口。

#### 方案 B（软墙压不住时升级）：Soft-CaT（保留物理轨迹，参照 Chane-Sane et al. 2024 Algorithm 1）
1. **将违背量映射为单步终止概率 $p_t \in [0, p_{\max}]$**：
   * 对所有关节目标越界（及可选实测角越界）取最大值而非求和，防止多关节叠加越界超过 1：
     $$p_t = \max_j \left( p_{\max} \cdot \operatorname{clip}\!\left(\frac{c_j}{c_{\text{scale}, j}},\; 0,\; 1\right) \right)$$
   * 推荐参数：`m = 0.06 rad`（软墙起罚线），`c_scale = 0.08–0.10 rad`（到达硬红线附近饱和），**$p_{\max}$ 从小值做课程（如 `0.0 → 0.03 → 0.08`）**。
2. **接入 `HIMRolloutStorage` 与 `HIMPPO`（核心公式）**：
   * 物理环境**不因 CaT 概率强制 reset**（保留完整爬楼梯轨迹和 `HIMEstimator` 连续 6 帧历史）；
   * 在 [him_rollout_storage.py](../source/himloco_lab/himloco_lab/rsl_rl/storage/him_rollout_storage.py#L69-L115) 新增 `self.cat_probs` 缓冲（shape `[T, N, 1]`），并在 `compute_returns()` 中修改两处：
     * **当步有效奖励**：只削减非负部分（防负奖励符号反转，见避坑点 1）：
       $$r'_t = \max(r_t, 0)\cdot (1 - p_t) + \min(r_t, 0)$$
     * **GAE 存活掩码**：将 `next_is_not_terminal` 由 `1 - dones` 改为：
       $$\text{survive}_t = (1.0 - \text{dones}_t)\cdot (1.0 - p_t)$$
       $$\delta_t = r'_t + \text{survive}_t \cdot \gamma \cdot V_{t+1} - V_t, \qquad A_t = \delta_t + \text{survive}_t \cdot \gamma \lambda A_{t+1}$$

### 3.2 极易出错的点（必防）
1. **致命符号 Bug：对负奖励直接乘 `(1 - p_t)` 会“奖励超限”！**
   * CaT 原论文假设 $r_t \ge 0$。但本仓库总奖励是纯加法且允许为负！如果某步 $r_t = -0.5$，直接乘 `(1 - p_t)` 变成 `-0.35`，反而减小了负惩罚、变相鼓励超限。**务必只对正奖励部分乘 `(1 - p_t)`**（`r.clamp_min(0.) * (1. - p) + r.clamp_max(0.)`）。
2. **50 Hz 下 $p_{\max}$ 设太大导致策略“吓瘫”或停在台阶前**：
   * 50 Hz 下，若 $p_{\max} = 0.25$，连续 5 步（`0.1 s`）超限就会把未来回报打折到 $0.75^5 = 23.7\%$（削掉 76%）。必须从小概率（`0.03–0.08`）配课程起步，并在仿真 **8 cm 和 18 cm 台阶**上同时监控“走廊通过率”与“零越界通过率”，谨防策略学会“停在台阶前不走以换取 0 越界”。
3. **内缩缓冲带拍脑袋设太大（如全关节 `0.12 rad`）**：
   * 实测 7,500 轮 `+0.3 m/s` 上楼 36 条轨迹：原合规 `24/36`，内缩 `0.08 / 0.10 / 0.12 rad` 分别剩 `22 / 15 / 5` 条！缓冲带应从 **`0.05–0.08 rad`** 起步。
4. **`timeout` bootstrapping 与 CaT 折扣顺序搞混**：
   * [him_ppo.py](../source/himloco_lab/himloco_lab/rsl_rl/algorithms/him_ppo.py#L102-L108) 在 `process_env_step` 里会把 `gamma * V(final_obs)` **直接加进 `transition.rewards[timeout]`**。如果把 CaT 的 `r_eff` 作用在已经加完 `gamma * V` 的 `rewards` 上，会把 `timeout` 的终值错误削减或二次打折！正确顺序：**先记录原始 `step_reward` 做 CaT 奖励缩减，再将 `(1 - p_t) * gamma * V(final_obs)` 加给 `timeout` 样本**。
5. **读错目标角通道（读了延迟后目标而非候选目标）**：
   * 真机保护拦截的是延迟队列**之前**的策略原始候选目标 `q0 + 0.25 * raw_action`。训练里必须读 `action_term.processed_actions`，不能读经过 `PositionTargetDelay` 交付给执行器的滞后目标。
6. **必须加零值退化单元测试**：
   * 必须用单测验证：当 `p_t == 0` 时，新 `compute_returns` 算出的 `returns` 和 `advantages` 与原版 `HIMRolloutStorage` **逐位完全一致**（`atol=0`）；且当 `p_t > 0` 时，物理 `dones`、`final_obs` 和 `HIMEstimator` 的 `next_critic_obs` 监督完全不受干扰。

---

## Trick 4：指令速度变换时用低通滤波 / 斜坡平滑指令

### 4.1 两种数学形式与推荐设计
仿真里 `StandingVelocityCommand` 切换指令是在 1 个策略步（20 ms）内完成瞬时阶跃（如 `0 → 0.8 m/s` 或 `1.0 → 0`），而真机摇杆天然是连续变化的。有两种平滑形式：

1. **一阶低通滤波（EMA / LPF）**：
   $$c_{\text{filt}}[t] = (1 - \alpha)\,c_{\text{filt}}[t-1] + \alpha\,c_{\text{raw}}[t], \qquad \alpha = 1 - e^{-\Delta t / \tau}$$
   * 50 Hz（$\Delta t = 0.02\text{ s}$）下，推荐时间常数 $\tau \in [0.08, 0.15]\text{ s}$（约 `0.2–0.35 s` 到达 90%），**必须配吸附归零阈值**（见避坑点 1）。
2. **斜坡限速（Rate Limiter，强烈建议作为首选或对照）**：
   $$c_{\text{filt}}[t] = c_{\text{filt}}[t-1] + \operatorname{clip}\!\big(c_{\text{raw}}[t] - c_{\text{filt}}[t-1],\; -a_{\max}\Delta t,\; +a_{\max}\Delta t\big)$$
   * 推荐加速度上限：$a_{x,\max} \approx 2.0\text{ m/s}^2$、$a_{y,\max} \approx 1.5\text{ m/s}^2$、$a_{\omega,\max} \approx 3.0\text{ rad/s}^2$（从 `0` 加速或刹停 `0.6 m/s` 精确耗时 `0.30 s`，且有限步内严格归零）。

### 4.2 极易出错的点（表面最简单、实际坑最多！）
1. **头号大坑：指数低通永远不严格归零，直接废掉 `effective_standing`！**
   * 查看 [standing_commands.py](../source/himloco_lab/himloco_lab/tasks/locomotion/mdp/commands/standing_commands.py#L94-L98)：静止判定是 `||cmd_xy|| <= 1e-6` 且 `|cmd_wz| <= 1e-6`。
   * 若 $\tau = 0.15\text{ s}$，指令从 `0.6 m/s` 指数衰减到 `1e-6` 需要 **`2.0 秒`**！而训练中途停步只有 `1.0–2.0 秒`——结果**整个走→停阶段 `effective_standing` 永远是 `False`，所有站姿、四足承重、三点高度和静止朝向惩罚全部静默失效**！
   * **正确修法**：
     * 用有限步严格归零的 **Rate Limiter**；或对 LPF 强制加 **吸附归零（snap-to-zero）**：当 `raw_command` 全零且 `||c_filt[:2]|| < 0.02 m/s`、`abs(c_filt[2]) < 0.02 rad/s` 时立即置为精确 `0.0`；
     * 走→停的 `0.4 s` 渐入计时器必须从 **`filtered_command` 真正归零那一帧**开始（或者由于减速斜坡本身已耗时 ~0.25–0.3 s，归零后渐入时间可相应缩短至 `0.2 s`，不要双重拖长导致静止段没剩几帧！）。
2. **观测、跟踪奖励与在线指标读取的指令口径分裂**：
   * `command_manager.get_command("base_velocity")` 必须统一对外暴露 **滤波后的生效指令 `filtered_command`**，确保：
     * Policy 观测前 3 维；
     * `track_lin_vel_xy` / `track_ang_vel_z`；
     * `StandingMetrics` 的 `requested_distance`、`slow_forward`/`slow_backward` 窗口和 `effective_standing`；
     全部看到同一份平滑指令。绝不能“观测喂滤波后指令，奖励却按原始阶跃目标算”。
3. **训推不一致（忽略部署端同步滤波，或急停被滤波拖慢）**：
   * 一旦训练期加入指令滤波，策略就不再习惯 `0 → 0.6 m/s` 一步阶跃。**必须在 [runner.py](../go1_lab_deploy/go1_lab_deploy/himloco/runner.py#L244-L246) 的 `_command(state)` 与 MuJoCo/PhysX 评测脚本里加入完全同参数的滤波/斜坡**！
   * **安全硬底线**：真机的 **L2 / 运行中 R2 急停、故障保护** 必须直接绕过速度滤波器立即零增益停机，绝不能让低通拖延安全停机。
4. **`reset(env_ids)` 漏清滤波器历史状态**：
   * 环境部分重置时，必须把 `filtered_command[env_ids]` 立刻同步设为重置后的初始指令（`0.0`），否则上一回合临终前的 `1.0 m/s` 残余会泄漏进下一回合初始贴地接管，把首步四足站立彻底破坏！
5. **与 `heading_command` 闭环叠加产生相位滞后画龙**：
   * 训练中 `mixed` 样本有 50% 使用 `heading` 闭环实时更新 `wz = 0.5 * heading_error`。若对闭环输出的 `wz` 再叠加大时间常数低通（如 $\tau > 0.15\text{ s}$），容易引入相位滞后导致转向过冲画龙。建议 `wz` 通道时间常数更短（$\tau_\omega \le 0.06\text{–}0.08\text{ s}$ 或较快斜坡），或对 `heading` 闭环模式仅对平移通道做滤波。
6. **时间常数过大导致真机手感发“肉”**：
   * $\tau$ 超过 `0.20 s` 时，人手松开摇杆后机器人还要往前滑大半秒，极易撞障碍。同时建议训练期对 $\tau$ 做轻度随机化（或保留 20% 无滤波快速响应回合），确保真机快推/慢推摇杆都稳定跟手。

---

## 实施前通用验证清单（Checklist）

任何一项 trick 接入训练前，务必先通过以下最小验证：
1. **零开销退化检验**：开关关闭（或 `alpha=0` / `lambda=0` / `p_max=0` / `tau=0`）时，配置与数值输出与当前基线逐位一致，旧任务回归测试全部通过。
2. **专用单元测试**：
   * Trick 1：已知上坡抬头/下坡低头/水平/平台/倒退 5 组几何姿态符号单测；
   * Trick 2：270D/238D/12D 对合性 + FK 足端镜像误差 `0` + KL 仅用原样本 + Estimator/Critic/Actor 梯度隔离单测；
   * Trick 3：负奖励不被 `(1-p)` 缩小 + `timeout` bootstrap 正确性 + `p=0` GAE 精确等价 + 延迟前目标读取单测；
   * Trick 4：归零吸附使 `effective_standing` 正常触发 + 部分 reset 无残留泄漏 + 观测/奖励口径一致单测。
3. **固定协议配对验收**：任何新权重必须同时在 **原 PD、固定 20 ms 延迟、名义对齐动力学** 下，核对平地（接管首步/稳态承重、偏航、±0.3/0.6 跟踪与横偏、原地转向）与粗糙地形/8 cm 台阶（通过率 + 零越界通过率 + 最小限位余量）。
