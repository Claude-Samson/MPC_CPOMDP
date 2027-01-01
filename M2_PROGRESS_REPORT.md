# M2 阶段进度报告（M2_PROGRESS_REPORT）

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（未改动 `master`）  
> 前置基线：M0（`051f22f`）+ M0.5（`cb30a9c`）+ M1（`e1053a1`）  
> 阶段目标：建立受自车行为条件化的双 Agent 交互响应模型 $P(z'_i \mid z_i, a^E, c_t)$、模式切换滞回机制，并在 4 类交互场景中与恒速基线、独立多模态基线进行定量对照验证。

---

## 1. M2 完成项清单

| 工作项 | 模块路径 | 核心实现与契约 |
|---|---|---|
| 自车行为级动作契约 | `include/decision/BehaviorAction.hpp` | 定义 7 类行为级动作 `EgoBehavior`（`Keep / Follow / Yield / Proceed / Merge / Overtake / Abort`），纯 C++17 ABI |
| 条件交互响应转移模型 | `include/interaction/ResponseModel.hpp`、`src/interaction/ResponseModel.cpp` | 1. 提取物理交互上下文 `InteractionContext`（几何类型 `LeadFollowing / AdjacentMerge / CrossingConflict / OncomingConflict / NonInteractive`、耦合强度 $\rho \in [0,1]$、优先权及独立慢变量合作度先验 $\kappa \in [0,1]$）<br>2. 显式区分 `PredictionMode::Independent`（$P(z' \mid z)$）与 `PredictionMode::Responsive`（行向 Boltzmann 指数倾斜 $P(z' \mid z, a^E, c)$，数学上保证严格非负与行和 $=1$）<br>3. 提供恒速基线 `predictConstantVelocityTrajectory` 与意图加权轨迹预测 `predictBeliefWeightedTrajectory` |
| 模式切换滞回滤波器 | `ModeHysteresisFilter`（`ResponseModel.hpp/.cpp`） | 保留原始校准贝叶斯后验 `mode_probabilities` 不失真，单独输出防抖动稳定模式 `stabilized_mode`（需满足概率差 `switch_margin=0.12`、下限 `min_switch_prob=0.40` 与连续确认 `min_confirm_frames=2`，同时支持 `>=0.80` 紧急工况零延迟覆盖） |
| 估计器集成与反事实预测 | `include/interaction/IntentBelief.hpp`、`include/interaction/BayesianIntentEstimator.hpp`、`src/interaction/BayesianIntentEstimator.cpp` | 新增 `updateAgent(scene, id, ego_action, cooperativeness)` 与非破坏性反事实查询 `predictNextBelief(scene, id, dt, ego_action, cooperativeness)`；补充高速相邻车道汇入上下文中的 `Yield` 观测似然；100% 向后兼容 M1 API |

---

## 2. 定量基准对照与验证证据

完整构建与实测日志归档于 [docs/m2_logs/01_m2_build_and_ctest.log](docs/m2_logs/01_m2_build_and_ctest.log)（容器 `mpc-cpomdp-dev:ubuntu24.04`，`g++ 13.3.0`，`CMake 3.28.3`）：

### 2.1 条件转移合法性与反事实/滞回验证（`test_m2_response_model_and_hysteresis`）
- 覆盖全部 5 种交互几何 × 4 种优先权 × 3 档合作度 × 3 档耦合强度 × 7 种自车行为 × 5 档时间步长，共 **6,300 对（12,600 个）** 条件转移矩阵，行随机误差全部 $< 10^{-12}$。
- **相同观测下不同自车行为分化**：`Independent` 模式对自车动作严格不变（误差 $< 10^{-14}$）；`Responsive` 模式下，汇入场景中自车 `Yield` 相对 `Proceed` 显著抬升邻车 `P(Merge)`（差值 $> 0.08$），而自车 `Proceed` 显著抬升合作型邻车 `P(Yield+Brake)`；交叉口场景中能清晰区分合作让行与强硬抢行。
- **滞回防抖实测**：在 12 帧 `0.48/0.52` 振荡噪声下，原始 MAP 抖动 **11 次**，`ModeHysteresisFilter` 切换 **0 次**；在真实模式切换时 2 帧完成切换，高置信度急刹（`0.88`）0 帧延迟立即切换。

### 2.2 四类交互场景基线对照（`test_m2_interactive_scenarios_benchmark`）

| 场景 | 模型 | 预测 Intent NLL ↓ | 预测 Brier ↓ | 1.0s ADE (m) ↓ | 1.0s FDE (m) ↓ | Responsive 相对 Independent 增益 |
|---|---|---:|---:|---:|---:|---|
| **1. 双车汇入**（自车让行→邻车 S 曲线汇入） | Constant-Velocity | 6.4760 | 1.8750 | 0.2602 | 0.5797 | — |
| | Independent | 0.9199 | 0.4078 | 0.2718 | 0.4890 | — |
| | **Responsive** | **0.5345** | **0.3129** | **0.2382** | **0.4280** | NLL **-41.9%**，Brier **-23.3%**，ADE **-12.4%** |
| **2. 无保护左转**（自车通行→合作对向车让行） | Constant-Velocity | 6.9078 | 2.0000 | 0.5600 | 1.2000 | — |
| | Independent | 2.5888 | 1.3189 | 0.3830 | 0.8101 | — |
| | **Responsive** | **1.2999** | **0.7922** | **0.2608** | **0.5489** | NLL **-49.8%**，Brier **-39.9%**，ADE **-31.9%** |
| **3. 对向车抢行**（优先权激进对向车加速抢行） | Constant-Velocity | 6.9078 | 2.0000 | 0.6160 | 1.3200 | — |
| | Independent | 0.5743 | 0.2716 | 0.2602 | 0.5117 | — |
| | **Responsive** | **0.4860** | **0.2585** | **0.2210** | **0.4223** | NLL **-15.4%**，ADE **-15.1%**（相对 CV -64.1%） |
| **4. 跟车与急刹**（含 ±0.5 m/s² 噪声抖动） | Constant-Velocity | 6.9078 | 2.0000 | 0.9800 | 2.1000 | — |
| | Independent | 0.0774 | 0.0076 | 0.2615 | 0.4669 | — |
| | **Responsive + Hysteresis** | **0.0964** | **0.0122** | **0.2763** | **0.5006** | 相对 CV ADE **-71.8%**，滞回仅切换 1 次无抖动 |

### 2.3 全量回归结果（M0 + M0.5 + M1 + M2）

| 构建配置 | 构建退出码 | CTest 结果 | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **8/8 Passed (100%)** | 0.11 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **8/8 Passed (100%)** | 0.14 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **8/8 Passed (100%，0 sanitizer errors)** | 0.63 s |

---

## 3. M2 退出条件核对与 M3 衔接

- [x] 相同观测下不同自车行为产生有解释性的差异化响应分布
- [x] 全部 6,300 组条件转移矩阵严格合法（非负、有限、归一化误差 $< 10^{-12}$）
- [x] 滞回机制抑制噪声抖动（11 次 → 0 次）且保留紧急急刹零延迟响应
- [x] 4 类交互场景相对恒速与独立多模态基线有明确可复现的定量指标对照
- **下一步（M3）**：实现 **Multi-Agent Factorized Belief（$K=2, 3$）** —— 单 Agent 因子、稀疏 Pairwise Interaction Factor、稀疏交互图构建与近似推断，并配备**小规模精确联合枚举 Oracle** 量化近似误差及随 $K$ 增长的复杂度统计。
