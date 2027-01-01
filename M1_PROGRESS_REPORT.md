# M1 阶段进度报告（M1_PROGRESS_REPORT）

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（未改动 `master`）  
> 前置基线：M0（`051f22f`）+ M0.5 求解器优化（`cb30a9c`）  
> 阶段目标：建立交通交互语义输入层（`InteractionScene`）、Top-K 关键交互 Agent 选择器与单 Agent 多意图 Bayesian Intent Estimator 及确定性回放验证。

---

## 1. M1 完成项清单

| 工作项 | 模块路径 | 核心能力与工程契约 |
|---|---|---|
| Agent 状态契约 | `include/interaction/AgentState.hpp` | 严格 SI 单位（`s, m, m/s, m/s^2, rad`）；`vx/vy/ax/ay/yaw/length/width` 全部采用 `std::optional<double>`，**禁止静默用 0 替代缺失运动学或几何尺寸**；显式分类 `ObservationStatus`（`Valid / LowConfidence / Missing / Stale / Invalid`）；纯 C++17 STL ABI，不暴露 Eigen |
| 交通交互场景契约 | `include/interaction/InteractionScene.hpp` | 定义 `InteractionScene`、`RoadContext`、`ConflictZone`（空间包络与距离查询、优先权），使 M1+ 交互模块完全脱离 Cassandra 静态 `.POMDP` 文件 |
| Top-K 关键 Agent 选择 | `include/interaction/AgentSelection.hpp`、`src/interaction/AgentSelection.cpp` | `KeyAgentSelector` 综合冲突区时空重叠、自车可达走廊、TTC、预测最小间距、交通优先权与后方非接近车辆折扣；支持可配置 `top_k`（默认 $K=1$ 基线，已验证 $K=2, 3+$）；按 `(score DESC, agent_id ASC)` 确定性排序；自动排除 `Stale/Missing/Invalid` 观测并将非关键车辆保留在 `non_selected_agents` 供连续规划与独立安全检查使用 |
| 单 Agent 多意图 Belief 与评估指标 | `include/interaction/IntentBelief.hpp` | 定义 6 种行为模式 `ManeuverMode`（`KeepLane / Yield / Accelerate / Brake / Merge / Turn`）、`AgentIntentBelief`、`BeliefUpdateOutcome`、归一化校验及 `computeIntentNLL` / `computeIntentBrierScore` |
| Bayesian Intent Estimator 与确定性回放 | `include/interaction/BayesianIntentEstimator.hpp`、`src/interaction/BayesianIntentEstimator.cpp` | 基于运动学残差（纵向加速度、共向车道横向收敛速度、航向偏角、偏航角速度）与冲突区接近语义的对数域（log-sum-exp）贝叶斯更新；区分共向并行交通与交叉口垂直来车（防止垂直来车误判为 `Merge`）；显式处理低置信度调温（`LowConfidenceTempered`）、短时缺失/过期仅预测（`MissingObservationPriorOnly` / `StaleObservationPriorOnly`）、超时失效（`ExpiredInvalid`）、极端异常零似然回退（`ZeroLikelihoodFallbackPrior`）与乱序时间戳拒绝（`InvalidInputRejected`）；提供 `runDeterministicReplay()` 确定性回放接口 |

---

## 2. 自动化测试与验证证据

完整构建与测试日志归档于 [docs/m1_logs/01_m1_build_and_ctest.log](docs/m1_logs/01_m1_build_and_ctest.log)（容器 `mpc-cpomdp-dev:ubuntu24.04`，`g++ 13.3.0`，`CMake 3.28.3`）：

- **新增 M1 CTest 套件**：
  - `tests/unit/test_m1_scene_and_selection.cpp`：缺失/过期/非法/低置信度状态校验、$K=1/2/5$ Top-K 选择、确定性排序与异常车过滤。
  - `tests/unit/test_m1_bayesian_intent_replay.cpp`：
    1. **前车急刹（Lead Vehicle Braking）**：稳速 `KeepLane` → 急刹 `-3.5 m/s^2` 迅速切换至 `Brake`（`P(Brake) > 0.8`，Brier `< 0.08`），双次回放位级一致（`diff < 1e-15`）；
    2. **邻车切入（Adjacent Cut-in）**：并行 `KeepLane` → 横向切入识别为 `Merge`（`P(Merge) > 0.75`）；
    3. **交叉口来车让行（Intersection Yielding）**：垂直来车减速进入冲突区前识别为 `Yield`（`P(Yield) > 0.70`），且全程 `P(Merge) < 0.05`；
    4. **退化观测处理**：低置信度抖动不误翻转、过期与缺失保持归一化并增熵、超期标 `ExpiredInvalid`、极端零似然（`ax=-500`）安全回退无 `NaN`、乱序时间戳拒绝。

| 验证配置 | 构建退出码 | CTest 结果（含 M0 + M0.5 + M1 全量回归） | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **6/6 Passed (100%)** | 0.11 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **6/6 Passed (100%)** | 0.12 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **6/6 Passed (100%，0 sanitizer errors)** | 0.62 s |

---

## 3. M1 退出条件核对与 M2 衔接

- [x] 每帧 Belief 确定性可复现（位级一致）
- [x] 概率向量全程非负、有限、严格归一化（误差 `< 1e-9`）
- [x] 缺失、过期、低置信度与零似然异常观测均有显式状态与自动化测试
- [x] Top-K 选择默认 $K=1$ 基线并可配置 $K=2, 3$，且保留非关键车辆列表
- [x] 不破坏 M0/M0.5 全部回归及原始 `.POMDP` 示例
- **下一步（M2）**：在 `BayesianIntentEstimator` 之上建立受自车行为 $a^E$ 条件化的他车响应转移模型 $P(z'_i \mid z_i, a^E, c)$ 与切换滞回，并与恒速/独立多模态预测基线对照验证。
