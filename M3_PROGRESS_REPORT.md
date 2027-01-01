# M3 阶段进度报告（M3_PROGRESS_REPORT）

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（未改动 `master`）  
> 前置基线：M0（`051f22f`）+ M0.5（`cb30a9c`）+ M1（`e1053a1`）+ M2（`9cadd07`）  
> 阶段目标：建立支持 $K=2, 3$（可扩展至更大 $K$）的多 Agent 因子分解联合信念（Factorized Belief），包含单 Agent 一元因子、稀疏成对交互因子、稀疏交互图构建与近似推断，并配备**小规模精确联合枚举 Oracle** 量化近似误差及随 $K$/边数增长的复杂度统计。

---

## 1. M3 完成项清单

| 工作项 | 模块路径 | 核心实现与契约 |
|---|---|---|
| 多 Agent 因子图与近似推断接口 | `include/interaction/InteractionFactor.hpp` | 1. 显式方法与诚实性标签 `FactorInferenceMethod`（`Independent / DampedBeliefPropagation / MeanField / ExactJointOracle`）与 `FactorizedInferenceStats`（明确标记 `used_pairwise_factors`、`is_acyclic_graph`、`is_exact` 与 `approximation_summary`），杜绝把独立近似或有环 Loopy BP 混淆为精确联合推断<br>2. 定义 4 类物理语义成对交互因子 `PairwiseRelationType`（`CarFollowing / ConflictZone / MergeGap / OncomingYield`）、严格正有限势矩阵 `PairwiseFactorEdge`、稀疏交互图 `InteractionGraph`（含无环性检测 `computeIsAcyclic()`、因子表示内存估算与精确联合状态数 $|Z|^K$ 统计）<br>3. 纯 C++17 STL/POD ABI，不向公共头文件暴露 Eigen |
| 稀疏图构建、阻尼 BP、CAVI Mean-Field 与精确 Oracle | `src/interaction/InteractionFactor.cpp` | 1. `buildInteractionGraph`：基于场景几何与冲突区自动构建有界度数（`max_edges_per_node`）稀疏交互图，按耦合强度与 Agent ID 确定性排序建边<br>2. `runDampedBP`：阻尼和积置信传播（Sum-Product Damped BP），同时输出节点边缘分布与边成对边缘分布 `PairwiseMarginal`；树/森林图上精确，有环图显式标记 `is_exact = false`<br>3. `runMeanField`：顺序坐标上升变分推断（CAVI / Gauss-Seidel，原地更新保证变分自由能 $\text{KL}(q\|p)$ 单调下降，消除同步更新在排斥型冲突环上的 2-周期振荡）<br>4. `computeExactJointOracle`：小规模（$K \le 5$）全状态空间 $|Z|^K$ 精确联合枚举 Oracle，及 `computeApproximationError`（TV 距离、KL 散度、最大绝对误差） |
| M3 Oracle 对照与复杂度缩放自动化测试 | `tests/unit/test_m3_factorized_belief_oracle.cpp` | 1. 无环图精确性测试（$K=2$ 跟车边、$K=3$ 链式图、$K=3$ 星形图、0-边图）对比精确 Oracle<br>2. 有环图误差量化（$K=3$ 冲突三角形 $6^3=216$ 状态、$K=4$ 交互环 $6^4=1,296$ 状态），横向对照 `Independent` / `MeanField` / `Damped BP`<br>3. 真实 $K=3$ 交通场景端到端（`KeyAgentSelector` + `BayesianIntentEstimator` + `FactorizedBeliefEstimator`）与 $K=1\dots 6$ 复杂度/内存/时延缩放基准 |

---

## 2. 定量 Oracle 对照与复杂度实测证据

完整三配置构建与实测日志归档于 [docs/m3_logs/01_m3_build_and_ctest.log](docs/m3_logs/01_m3_build_and_ctest.log)（容器 `mpc-cpomdp-dev:ubuntu24.04`，`g++ 13.3.0`，`CMake 3.28.3`）：

### 2.1 无环图精确性验证（Tree / Forest Exactness）
- 在 **$K=2$ 单边跟车图**、**$K=3$ 链式图（$0-1-2$，216 联合状态）**、**$K=3$ 星形图** 及 **0-边图** 上，`DampedBeliefPropagation` 与 `ExactJointOracle` 在所有节点边缘分布和成对边缘分布上的最大绝对误差全部 $< 10^{-8}$，且统计结构体准确报告 `is_acyclic_graph = true`、`is_exact = true`。

### 2.2 有环图近似误差定量对照（vs Exact Joint Oracle）

| 测试图结构 | 推断方法 | `is_exact` | 收敛轮数 | Max TV ↓ | Mean TV ↓ | Max KL ↓ | Release 耗时 (µs) |
|---|---|---|---:|---:|---:|---:|---:|
| **$K=3$ 有环冲突三角形**<br>（$|Z|^K = 6^3 = 216$） | `Independent`（忽略 pairwise） | `false` | 0 | 0.15550 | 0.12176 | 0.05397 | — |
| | `MeanField`（顺序 CAVI） | `false` | 23 | 0.11519 | 0.09685 | 0.03450 | — |
| | **`Damped BP`（Loopy BP）** | `false` | 28 | **0.00368** | **0.00216** | **0.00003** | — |
| **$K=4$ 有环交互环**<br>（$|Z|^K = 6^4 = 1,296$） | `Independent`（忽略 pairwise） | `false` | 0 | 0.12326 | 0.07728 | — | — |
| | **`Damped BP`（Loopy BP）** | `false` | 28 | **0.00059** | **0.00030** | **< 0.00001** | **5.9**（Oracle: 72.0，**12.2×** 加速） |

> **关键发现**：在 $K=3$ 强耦合冲突三角形上，直接假设各 Agent 独立的误差高达 `max_TV = 0.1555`；引入成对交互因子后，顺序 CAVI Mean-Field 将误差降至 `0.1152`，而阻尼 Loopy BP 将最大 TV 误差压缩至 **`0.00368`**（相对独立近似下降 **97.6%**，KL 散度仅 `3e-5`），同时诚实标记 `is_exact = false`。

### 2.3 随 $K$ 与稀疏边数增长的复杂度、内存与时延缩放（Release 实测）

| 关键 Agent 数 $K$ | 稀疏边数 $|\mathcal{E}|$ | 图结构 | BP 迭代轮数 | Release 耗时 (µs) | 因子表示内存 (Bytes) | 精确联合状态数 $|Z|^K$ | 精确联合表内存 (Bytes) | 内存压缩比 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 无环 | 0 | 0.1 | 48 | 6 | 48 | 1.0× |
| 2 | 1 | 无环 | 22 | 1.7 | 480 | 36 | 288 | 0.6× |
| 3 | 3 | 有环 | 26 | 5.2 | 1,296 | 216 | 1,728 | 1.3× |
| 4 | 4 | 有环 | 28 | 7.7 | 1,728 | 1,296 | 10,368 | **6.0×** |
| 5 | 5 | 有环 | 30 | 7.3 | 2,160 | 7,776 | 62,208 | **28.8×** |
| 6 | 6 | 有环 | 31 | **13.2** | **2,592** | **46,656** | **373,248** | **144.0×** |

### 2.4 全量回归结果（M0 + M0.5 + M1 + M2 + M3）

| 构建配置 | 构建退出码 | CTest 结果 | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **9/9 Passed (100%)** | 0.12 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **9/9 Passed (100%)** | 0.15 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **9/9 Passed (100%，0 sanitizer errors)** | 0.65 s |

---

## 3. M3 退出条件核对与 M4 衔接

- [x] $K=2, 3$ 因子分解联合信念支持单 Agent 因子 + 稀疏 Pairwise Interaction Factor + 有界度数稀疏交互图
- [x] 无环图上阻尼 BP 与精确联合枚举 Oracle 一致（误差 $< 10^{-8}$），有环图上显式标记近似并定量记录 TV/KL 误差
- [x] 顺序 CAVI Mean-Field 修复了同步更新在冲突环上的振荡问题，23 轮单调收敛
- [x] $K=1\dots 6$ 内存、边数、迭代次数与计算耗时有完整实测统计，$K=6$ 仍仅 13.2 µs，避免 $|Z|^K$ 联合爆炸
- **下一步（M4）**：推进 **Multi-Agent C-POMDP 决策 MPC** —— 将 M1/M2/M3 形成的因子化交互意图信念接入 M0/M0.5 经过数学验证的 Chance-Constrained POMDP 求解器，建立行为级多 Agent 决策抽象、联合机会约束（含 Boole 上界 / 风险分配）、滚动重规划与安全降级策略，并搭建高难交互闭环场景基准验证。
