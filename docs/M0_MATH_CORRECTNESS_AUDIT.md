# M0 数学正确性审查报告

> 仓库：`MPC_CPOMDP`（分支：`feat/multi-agent-belief-aware-mpc`）  
> 基线提交：`e54c7f4`（原始求解器代码继承自 `master` `2e0c6c4`）  
> 审查目标：冻结并验证原始单 Agent C-POMDP 求解器（NLOPT 与 IPOPT）的数学正确性、内存安全与失败处理，作为后续 Multi-Agent Belief-Aware MPC 扩展的可靠基线。

---

## 1. 审查结论总览

逐项审查了开发方案中的 `BASE-01` 至 `BASE-09` 及全部 M0 目标项（1–10）。在修改代码前，所有发现的缺陷均在 Docker 容器（`mpc-cpomdp-dev:ubuntu24.04`，GCC 13.3.0 / NLOPT 2.7.1 / IPOPT 3.11.9 / Eigen 3.4.0）中针对**未修改的原始代码**复现并留存完整原始失败日志；修复后全部通过解析测试、独立轨迹树穷举 Oracle 对照、Release / Debug / ASan+UBSan 全量 CTest 验收。

| 审查项 | 原始代码状态 | 确认语义 / 修复方案 | 失败复现日志 | 自动化验证用例 |
|---|---|---|---|---|
| **BASE-01 / BASE-02** 目标函数方向 | 代码最小化 `R`，注释与 `.POMDP` 文件头写 `values: rewards`，但 6 个原始 `.POMDP` 文件实测均为 **Cost**（越小越靠近终止态 `E`） | 经确认引入显式 `ObjectiveSense`（`MinimizeCost` / `MaximizeReward`），默认 `MinimizeCost` 兼容全部 6 个历史示例；同时验证两个方向与 Oracle 一致 | 静态与 MATLAB 历史源码（`9fb6601~1`）核验 | `test_m0_oracle_and_objective` Test 1 & Test 2 |
| **折扣因子 `discount`** | `Model` / `SparseModel` / `CassandraParser` 均解析并保存了 `discount`，但 NLOPT / IPOPT 目标函数均忽略它 | 引入 $\sum_{t=0}^{H-1} \beta^t b_t^\top R \gamma_t$；$\beta=1.0$ 时与全部 6 个原始示例完全等价 | 源码静态核验 | `test_m0_oracle_and_objective` Test 2（$\beta=1.0$ vs $\beta=0.3$） |
| **BASE-06** 动作概率归一化约束 | `SolverNLOPT.hpp` 中 `eq_con_vec` / `ineq_con_vec` / `ineq_con_vec_2` 将列范围错写为 `i*h`（应为 `i*A`）；`POMDP_NLP` 初值错写为 `1/n`（应为 `1/A`） | 修复 Jacobian 列索引为 `i*A`，NLOPT 改用 `add_equality_mconstraint` + 解析梯度；IPOPT 初值改为 `1/A` | [03_original_math_bugs_repro.log](m0_logs/03_original_math_bugs_repro.log)、[04_original_perf_baseline.log](m0_logs/04_original_perf_baseline.log)（`CDC19_overtake` 归一化残差 `0.515`） | `test_m0_oracle_and_objective` Test 2（$A=2,H=3$ 与 $A=4,H=2$） |
| **BASE-05** 累计违规概率与 Chance Constraint | 仅统计 $t=1\dots H$ 首次命中去重概率，但用 `checkDifferentSmall(p, 0.0)` 过滤了所有 $\le 10^{-6}$ 概率；`SparseModel` 构造时也用 `checkDifferentSmall` 丢弃 $\le 10^{-6}$ 转移；IPOPT 设 `g_l[0]=0.0` 造成内点法下界障碍 | 确认时间窗口为 $t=1\dots H$；移除所有 `1e-6` 截断（精确非零判断）；IPOPT 设 `g_l[0]=-2e19` 并控制 `bound_relax_factor`；用伴随法计算精确解析梯度 | [03_original_math_bugs_repro.log](m0_logs/03_original_math_bugs_repro.log)（`10×5e-7=5e-6` 漏计为 `0`） | `test_m0_oracle_and_objective` Test 3 & Test 4 |
| **BASE-08** Belief 更新 | `updateBelief` 零似然时直接 `br /= 0.0` 输出 `-nan`；`SparseBelief::pruned()` 丢弃返回值且 `0.001` 剪枝破坏概率守恒；`Probability.hpp` 稀疏采样循环缺少迭代器终止条件 | 新增 `tryUpdateBelief` 返回显式 `BeliefUpdateStatus`（别名安全、不污染输出）；原 `updateBelief` 零似然抛 `std::runtime_error`；修复稀疏采样边界与 `prune(0,0)` | [03_original_math_bugs_repro.log](m0_logs/03_original_math_bugs_repro.log)（输出 `-nan`） | `test_m0_belief_update`（全部 3 组） |
| **BASE-03** IPOPT 梯度内存 UB | `POMDP_NLP::eval_grad_f`（1 处）与 `eval_jac_g`（3 处）用 `new Number[]` 分配却用标量 `delete` 释放 | 改为精确解析伴随梯度，彻底消除全部 4 处裸 `new[]`/`delete` 堆分配 | [02_original_asan_memory_ub.log](m0_logs/02_original_asan_memory_ub.log)（ASan `alloc-dealloc-mismatch`） | ASan+UBSan 全量 `ctest` 0 错误 |
| **BASE-04** Hessian 回调维度 | `get_nlp_info` 设 `nnz_h_lag = n*n`，`eval_h` 残留 HS071 硬编码 `assert(n == 4); assert(m == 2);` 且返回 `false` | `limited-memory` 模式报告 `nnz_h_lag = 0` 且 `eval_h` 校验一般维度后干净返回 `false`；同时实现一般维度 $(H, A)$ 精确 Lagrangian Hessian（`nnz = A^2 H(H-1)/2`） | [03_original_math_bugs_repro.log](m0_logs/03_original_math_bugs_repro.log)（`Assertion 'n == 4' failed`, exit 134） | `test_m0_derivatives_hessian_and_failures` Test 2 |
| **BASE-07** 求解失败处理与状态区分 | `SolverNLOPT` / `SolverIPOPT` 失败后静默使用默认均匀或未收敛解继续采样；IPOPT 硬编码 `ma27` 并通过全局文件 `results.ipopt` 传解；NLOPT `max_eval_=0` 在严格不可行退化问题上死循环；两求解器 `getEpsilon()` 未定义 | 引入 `SolveResult` 与 `SolverStatus`（区分 `Success` / `FeasibleNotConverged` / `Infeasible` / `Timeout` / `NumericalError` / `InvalidInput` / `Failed`）；独立复验约束残差；失败清空 `gamma`；IPOPT 改为内存回传、默认 `mumps` 且校验 `SetStringValue` 返回值；NLOPT 默认 `max_eval_=2000` | [03_original_math_bugs_repro.log](m0_logs/03_original_math_bugs_repro.log)（`ma27` 报错 `-12` 仍静默继续） | `test_m0_derivatives_hessian_and_failures` Test 3 |
| **BASE-09** 构建与 CTest | `CMakeLists.txt` 缺失 `${IPOPT_DEFINITIONS}`（触发 `#error "don't have header file for stddef"`），硬编码错误链接标志 `-lIpopt` 与无条件 `-O3`，未注册 CTest | 修复 CMake 依赖传递与 Release/Debug/Sanitizer 配置，启用 `CTest`（每测试 30s 超时） | [01_original_build_failure.log](m0_logs/01_original_build_failure.log) | Release / Debug / ASan 均 3/3 `ctest` 通过 |

---

## 2. 详细数学语义与推导核验

### 2.1 目标函数方向与历史 `.POMDP` 语义证据

检查 git 历史 `9fb6601~1` 中原作者（N. Li / K. Liu, Univ. of Michigan）的 MATLAB 代码 `MATLAB/overtake/Overtake_case1.m` 与 `GenModel.m`，并统计全部 6 个 `input/*.POMDP` 文件按到终止态集合 `E` 的 BFS 最短步数分组的 `R(s, a)` 均值：

| 场景文件 | 声明文件头 | 远离 `E` 状态 `R` | 终止态集合 `E` 上 `R` | 实际数学语义 |
|---|---|---|---|---|
| `overtake.POMDP` | `values: rewards` | `dist=8` 均值 `+40.28`（最大 `+51.0`） | 均值 `-44.21`（最小 `-50.0`） | **Cost（最小化）** |
| `CDC19_overtake.POMDP` | `values: rewards` | `dist=5` 均值 `+65.25`（最大 `+66.5`） | 均值 `-54.59`（最小 `-64.0`） | **Cost（最小化）** |
| `CDC19_intersection.POMDP` | `values: rewards` | `dist=6` 均值 `+18.83`（最大 `+20.0`） | `0.0` | **Cost（最小化）** |
| `CDC19_merge.POMDP` / `Force_merge*.POMDP` | `values: rewards` | 初始态 `1295.0` | 最低 `200.0` | **Cost（最小化）** |

结论：原论文问题为有限时域期望代价最小化（`fmincon(@Cost, ...)`），生成脚本在写入 Cassandra 文件时误将文件头固定为 `values: rewards`，而 `CassandraParser` 忽略了该行。为此，本轮在不修改 6 个原始 `.POMDP` 文件的前提下，在 `SolverTypes.hpp`、NLOPT 与 IPOPT 求解器中显式引入 `ObjectiveSense`：
- 定义原始模型期望折扣目标：
  $$J(\gamma) = \sum_{t=0}^{H-1} \beta^t \, b_t^\top R \gamma_t, \qquad b_0 = b_{\text{init}}, \quad b_{t+1} = \sum_{a=0}^{A-1} \gamma_{t,a} T_a^\top b_t$$
- `ObjectiveSense::MinimizeCost`（默认，兼容全部原始示例）：内部最小化 $+J(\gamma)$；
- `ObjectiveSense::MaximizeReward`：内部最小化 $-J(\gamma)$（等价最大化 $+J(\gamma)$）；
- `SolveResult::objective_value` 始终返回模型原生符号下的 $J(\gamma)$。

### 2.2 精确解析伴随梯度与 Lagrangian Hessian

原始代码在 NLOPT 与 IPOPT 中均采用大步长有限差分（`max(0.05*x, 0.01)`）计算目标与约束梯度，每次梯度评估需执行 $2HA$ 次前向传播，既慢又受边界裁剪和 `1e-6` 阈值不连续性影响。

在 `include/CPOMDPObjective.hpp` 中实现了精确的反向模式伴随（adjoint）微分与精确 Hessian：

1. **目标函数伴随梯度**（定义 $\lambda_t = \partial J / \partial b_t$）：
   $$\lambda_{H-1} = \beta^{H-1} R \gamma_{H-1}, \qquad \frac{\partial J}{\partial \gamma_{H-1, a}} = \beta^{H-1} (R^\top b_{H-1})_a$$
   $$\frac{\partial J}{\partial \gamma_{t, a}} = \beta^t (R^\top b_t)_a + b_t^\top (T_a \lambda_{t+1}), \qquad \lambda_t = \beta^t R \gamma_t + \sum_a \gamma_{t,a} T_a \lambda_{t+1} \quad (t = H-2 \dots 0)$$
2. **累计首次命中违规概率及其伴随梯度**（记 $m_s = \mathbf{1}[s \in V]$，$P_{\text{safe}} = \mathrm{diag}(1-m)$）：
   - 前向：$\tilde{b}_0 = b_{\text{init}}$；对 $t = 0 \dots H-1$，计算 $u_{t+1} = \sum_a \gamma_{t,a} T_a^\top \tilde{b}_t$，$V \mathrel{+}= m^\top u_{t+1}$，$\tilde{b}_{t+1} = P_{\text{safe}} u_{t+1}$。该递推精确等于：
     $$V(\gamma) = \mathbb{P}\!\left(\bigcup_{t=1}^{H} \{s_t \in V\}\right) = \sum_{t=1}^{H} \mathbb{P}(s_1 \notin V, \dots, s_{t-1} \notin V, s_t \in V)$$
   - 反向：$\mu_H = m$；对 $t = H-1 \dots 0$，计算 $\frac{\partial V}{\partial \gamma_{t,a}} = \tilde{b}_t^\top (T_a \mu_{t+1})$，且当 $t > 0$ 时 $\mu_t = m + P_{\text{safe}} \sum_a \gamma_{t,a} T_a \mu_{t+1}$。
3. **一般维度精确 Lagrangian Hessian**：
   - 由于 $J(\gamma)$ 和 $V(\gamma)$ 关于每个时间步 $\gamma_t$ 均为多线性（各步内线性），同时间块 $t_1 = t_2$ 的二阶偏导恒为 $0$，且等式约束 $\sum_a \gamma_{t,a} = 1$ 为线性无 Hessian 贡献。
   - 下三角结构非零元个数为 $\mathrm{nnz} = \frac{1}{2} A^2 H (H-1)$；对任意 $t_1 < t_2$，通过前向切向量 $\delta b_{t_2} = \partial b_{t_2} / \partial \gamma_{t_1, a_1}$ 与 $\delta \tilde{b}_{t_2} = \partial \tilde{b}_{t_2} / \partial \gamma_{t_1, a_1}$ 与对偶敏感度向量点积得到精确二阶导。
   - 所有解析一阶梯度与二阶 Hessian 均在 `test_m0_derivatives_hessian_and_failures` 中与中心有限差分逐元素校验通过（误差 $< 10^{-7}$ / $< 10^{-6}$）。

### 2.3 原始 `CDC19_overtake` 归一化 Bug 实证

在原始代码中，`SolverNLOPT.hpp` 的 `eq_con_vec` / `ineq_con_vec` / `ineq_con_vec_2` 将约束梯度矩阵第 $i$ 行的非零列错写为 `[i*h, (i+1)*h)` 而非 `[i*A, (i+1)*A)`：
- `overtake.POMDP`（$A=5, H=5$）与 `CDC19_intersection.POMDP`（$A=3, H=3$）因 $A=H$ 巧合掩盖了该错误；
- `CDC19_overtake.POMDP`（$A=9, H=3$）中，原始 NLOPT 求解器返回了**归一化残差 `0.515`**、**违规概率超预算 `+0.1108`**（真实违规 `16.1%` vs 预算 `5%`）的非法解；
- 修复后，NLOPT 在 `CDC19_overtake` 上归一化残差降至 **`8.41e-10`**，违规概率 **`0.000000 <= 0.05`**，且全部 20/20 次 `Success`。

### 2.4 非凸多局部最优现象说明（高维 $H \ge 2$ 场景）

对于 $H=1$，问题是单纯形上的单约束线性规划（全局凸），NLOPT、IPOPT 与闭式 LP Oracle 唯一收敛至同一全局最优（包含紧约束混合策略 $\gamma^* = [0.25, 0.75]$）。  
对于 $H \ge 2$，由于状态分布传播 $b_{t+1} = \sum_a \gamma_{t,a} T_a^\top b_t$ 包含跨步双/多线性项 $\gamma_{0,a_0}\gamma_{1,a_1}\cdots$，该 NLP 为**非凸优化问题**：
- 在可手算小模型（$H=3, A=2$）上，NLOPT、IPOPT-LM、IPOPT-Exact 与全轨迹树穷举 Oracle 完全一致；
- 在大规模原始示例（`CDC19_overtake`、`CDC19_intersection`、`Force_merge`）上，SLSQP（积极集 SQP）与 IPOPT（内点法）均能严格满足全部约束（归一化残差 $< 10^{-7}$、风险 $\le \epsilon$），但可能收敛到不同的 KKT 局部极小值（例如 `CDC19_intersection` 上 NLOPT 找到更优局部解 `49.88` vs IPOPT `51.79`；`CDC19_overtake` 与 `Force_merge` 上 IPOPT 找到更优局部解 `4.12` vs `16.61`、`2621.92` vs `2975.96`）。
- 此外，在 `overtake.POMDP` 上，IPOPT-Exact（精确 Hessian）17 次迭代即精确收敛（`20/20 Success`，65.7 ms），而 IPOPT-LM（L-BFGS 近似）在末步存在平坦等价动作方向时于 38 步停在 `Solved_To_Acceptable_Level`（目标值 `192.625506` 与精确最优仅差 `6e-6`，状态如实报告为 `FeasibleNotConverged`）。

这一实测结论为后续 M4（Warm Start、多起点策略与精确 Hessian 选项）提供了直接数据依据。

---

## 3. 归档原始日志清单

全部复现与验证日志保存在 `docs/m0_logs/`：
- [00_environment.log](m0_logs/00_environment.log)：硬件、编译器与依赖版本
- [01_original_build_failure.log](m0_logs/01_original_build_failure.log)：原始仓库未修改编译失败完整日志
- [02_original_asan_memory_ub.log](m0_logs/02_original_asan_memory_ub.log)：原始 `POMDP_NLP::eval_grad_f` ASan `alloc-dealloc-mismatch` 完整崩溃日志
- [03_original_math_bugs_repro.log](m0_logs/03_original_math_bugs_repro.log)：原始 `eval_h` 断言崩溃、NLOPT `A!=H` 异常、`1e-6` 截断、零似然 `NaN`、`ma27` 静默失败完整日志
- [04_original_perf_baseline.log](m0_logs/04_original_perf_baseline.log)：修复前原始求解器性能基线完整日志
- [05_m0_build_and_ctest.log](m0_logs/05_m0_build_and_ctest.log)：修复后 Release / Debug / ASan+UBSan 全套构建与 CTest 完整日志
- [06_m0_post_fix_benchmark.log](m0_logs/06_m0_post_fix_benchmark.log)：修复后 5 个原始场景性能基准与 `run_overtake` 回合 smoke 完整日志
