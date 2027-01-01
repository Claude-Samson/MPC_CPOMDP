# M4 阶段进度报告（M4_PROGRESS_REPORT）

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（未改动 `master`）  
> 前置基线：M0（`051f22f`）+ M0.5（`cb30a9c`）+ M1（`e1053a1`）+ M2（`9cadd07`）+ M3（`5ee41c0`）  
> 阶段目标：将 M1–M3 形成的多 Agent 因子化交互信念接入 M0/M0.5 经过数学验证的 C-POMDP 求解器，实现行为级动作屏蔽、时域累计风险预算（Boole Union Bound）、Warm-Start 滚动重规划、确定性/风险安全行为提取、异常回退与 NLOPT/IPOPT 一致性校验。

---

## 1. M4 完成项清单

| 工作项 | 模块路径 | 核心实现与契约 |
|---|---|---|
| 多 Agent 风险预算与 Boole 上界核算 | `include/decision/RiskBudget.hpp` | 定义 `RiskAllocationStrategy`（`Uniform / CriticalityWeighted / SeverityWeighted`）、`RiskBudgetAllocator`（保证 $\sum_{i=1}^K \epsilon_i = \epsilon_{\text{total}}$）与 `RiskBudgetReport`（显式区分保守联合上界 $\sum_i P(C_i)$ 与诊断参考独立联合 $1 - \prod_i (1 - P(C_i))$） |
| 行为决策结果、动作屏蔽与异常回退契约 | `include/decision/DecisionResult.hpp` | 纯 C++17 STL/POD ABI（不暴露 Eigen/NLOPT/IPOPT）：定义 `SolverBackend`（`NLOPT / IPOPT`）、`ActionMask`、`DecisionCostWeights`（Progress / Rule / Comfort / Interaction / Uncertainty 统一 `MinimizeCost`）、`ActionExtractionMode`（`DeterministicArgmax / RiskSafeDeterministic / StochasticSeededSample`）、`FallbackReason` 与完整可审计 `DecisionResult` |
| 线性规模多 Agent C-POMDP 映射与独立 Oracle | `include/decision/MultiAgentCPOMDP.hpp`、`src/decision/MultiAgentCPOMDP.cpp` | 1. **块对角精确稀疏建模**：为 $K$ 个关键 Agent 构造 $S = 7K$（每车 6 意图状态 + 1 吸收违规态）的块对角 `SparseModel`，使模型累计首次碰撞概率严格满足 $V_{\text{model}}(\gamma) \equiv \frac{1}{K}\sum_{i=1}^K P(C_i(\gamma))$；设置求解器阈值 $\epsilon_{\text{solver}} = \epsilon_{\text{total}} / K$ 即精确施加全时域 Boole Union Bound $\sum_{i=1}^K P(C_i) \le \epsilon_{\text{total}}$，状态规模线性 $O(K)$ 避免 $|Z|^K$ 爆炸<br>2. **行为级动作屏蔽**：自动按场景几何屏蔽不适用行为，禁止向被屏蔽动作分配非零概率，始终保留 `Abort` 安全兜底<br>3. **Warm-Start 跨动作集重映射**：支持在活跃动作集随场景变化时将上一周期策略前移并投影到新动作基<br>4. **风险安全行为提取（`RiskSafeDeterministic`）**：当活跃机会约束导致最优 $\gamma_0^*$ 为混合策略时，显式校验单步确定性执行风险并在需要时选取满足 $\epsilon_{\text{total}}$ 的最低代价确定性行为<br>5. **独立验证 Oracle（`MultiAgentPolicyOracle`）**：完全不依赖 `SparseModel` / `NLOPT` / `IPOPT`，独立计算多车累计首次违规与贴现代价及小规模参考最优解 |
| M4 自动化测试套件 | `tests/unit/test_m4_cpomdp_oracle_and_solvers.cpp`、`tests/unit/test_m4_rolling_mpc_scenarios.cpp` | 覆盖动作屏蔽、解析/Oracle 对照、NLOPT vs IPOPT 一致性、3 种行为提取模式、不可行/NaN/空动作集/超时回退，以及 $K=1$ 前车急刹、$K=2$ 双车汇入、$K=3$ 三车交叉口闭环滚动场景 |

---

## 2. 定量 Oracle 对照、NLOPT/IPOPT 一致性与多场景实测

完整三配置构建与实测日志归档于 [docs/m4_logs/01_m4_build_and_ctest.log](docs/m4_logs/01_m4_build_and_ctest.log)（容器 `mpc-cpomdp-dev:ubuntu24.04`，`g++ 13.3.0`，`CMake 3.28.3`，`NLOPT 2.7.1`，`IPOPT 3.11.9`）：

### 2.1 解析/独立 Oracle 对照与 NLOPT vs IPOPT 一致性（Release）

| 测试问题 | 求解方法 | 目标代价 $J^*$ ↓ | 策略联合上界风险 $\sum_i P(C_i)$ | 确定性执行风险 | 提取行为 | Release 求解耗时 (ms) |
|---|---|---:|---:|---:|---|---:|
| **$K=2, H=1$ 解析活跃约束**<br>（$\epsilon_{\text{total}} = 0.05$） | 解析精确解 / Oracle | 0.60000 | 0.05000 | — | 混合 `0.60 Proceed / 0.40 Yield` | — |
| | `NLOPT` (`RiskSafeDet`) | **0.60000** | **0.05000** | **0.00500** | `Yield`（拦截 `0.08` 越界） | < 0.1 |
| | `IPOPT` (`RiskSafeDet`) | **0.60000** | **0.05000** | **0.00500** | `Yield` | — |
| **$K=2, H=2$ 非凸活跃约束**<br>（$\epsilon_{\text{total}} = 0.07$） | `MultiAgentPolicyOracle` 网格参考 | 1.50083 | 0.06947 | — | — | — |
| | **`NLOPT`** | **1.49338** | **0.07000** | — | 一致 | **0.085** |
| | **`IPOPT`** | **1.49338** | **0.07000** | — | 一致 | 17.224 |
| **$K=3, H=3$ 交叉口场景**<br>（$\epsilon_{\text{total}} = 0.05$） | **`NLOPT`** | **3.82467** | **0.01037** | **0.01037** | **`Yield`** | **0.320** |
| | **`IPOPT`** | **3.82467** | **0.01037** | **0.01037** | **`Yield`** | 18.754 |

> **关键结论**：NLOPT 与 IPOPT 在 $K=2, H=1/2$ 与 $K=3, H=3$ 上目标值、联合上界风险、确定性执行风险与最终提取行为 **5 位小数完全一致**；在 `Release` 下 NLOPT 仅需 **0.085–0.320 ms** 即可完成多车 C-POMDP 求解。

### 2.2 多车闭环滚动 MPC 场景实测（Release，$\epsilon_{\text{total}} = 0.05$）

| 场景 | 预测模式 / 求解器 | 可行步数 | Warm-Start 命中 | 最大确定性风险 ↓ | 周期 P50 (ms) | 周期 P95 (ms) | 行为与交互验证 |
|---|---|---:|---:|---:|---:|---:|---|
| **1. 前车急刹（$K=1$，10 步）** | `Responsive / NLOPT` | 10/10 | 9/9 | 0.0500 | < 1.0 | < 1.0 | `P(Brake)` 升至 `1.0000`，平稳切换至 `Follow` |
| **2. 双车汇入（$K=2$，8 步）** | `Responsive / NLOPT` | 8/8 | 7/7 | **0.0459** | **1.10** | **1.15** | 启用 M3 成对交互因子，相对 `Independent`（`0.0479`）风险更低 |
| | `Independent / NLOPT` | 8/8 | 7/7 | 0.0479 | 0.82 | 0.85 | 全部可行，最终安全 `Yield` |
| | `Responsive / IPOPT` | 8/8 | 7/7 | **0.0459** | 31.15 | 32.46 | 与 NLOPT 风险与决策完全一致 |
| **3. 三车交叉口（$K=3$，8 步）** | **`Responsive / NLOPT`** | **8/8** | **7/7** | **0.0105** | **0.25** | **0.27** | Top-3 关键车 + M3 因子图 + 风险预算分配，对向强硬来车期间果断 `Yield` |
| | `Responsive / IPOPT` | 8/8 | 7/7 | **0.0105** | 12.81 | 14.37 | 与 NLOPT 风险与决策完全一致 |

### 2.3 异常与安全回退验证（`test_m4_cpomdp_oracle_and_solvers` Test 5）
- 不可行机会约束（$\epsilon_{\text{total}} = 10^{-4}$）、`NaN` 自车观测、空动作集、极小时间预算（`1e-9 s`）：NLOPT 与 IPOPT 全部显式触发 `fallback_triggered = true` 并报告准确 `FallbackReason`（`ConstraintInfeasible / InvalidScene / NoActiveActions / SolverTimeout`），未静默放宽任何风险阈值。

### 2.4 全量回归结果（M0 + M0.5 + M1 + M2 + M3 + M4）

| 构建配置 | 构建退出码 | CTest 结果 | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **11/11 Passed (100%)** | 0.55 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **11/11 Passed (100%)** | 1.08 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **11/11 Passed (100%，0 sanitizer errors)** | 2.97 s |

---

## 3. M4 退出条件核对与 M5 衔接

- [x] 行为级动作集与场景动作屏蔽（不适用动作严格排除且概率为 0）
- [x] 多 Agent 响应转移与全时域 Boole Union Bound 风险预算精确对应独立 `MultiAgentPolicyOracle`
- [x] Warm-Start 跨滚动周期（含动态动作集变化）稳定生效
- [x] 确定性/风险安全/固定种子随机三种行为提取语义明确可测
- [x] 超时、不可行、非法输入与数值异常 100% 触发显式安全回退
- [x] NLOPT 与 IPOPT 在 $K=2, 3$ 多车问题上目标值、风险与行为完全一致
- **下一步（M5）**：实现 **连续轨迹优化适配与独立安全验证（Layer 4 + Layer 5）** —— 将 M4 输出的 `DecisionResult` 转化为连续轨迹走廊/速度/跟驰/让行/汇入约束，定义通用车辆动力学与几何 footprint 接口、轨迹优化失败回退及独立安全校验器（动态距离、TTC、多目标预测占用冲突、可停车性与道路边界检查）。
