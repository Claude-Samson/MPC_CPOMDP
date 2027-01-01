# M0 阶段进度报告（M0_PROGRESS_REPORT）

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（未改动 `master`）  
> 阶段目标：建立原始单 Agent C-POMDP 求解器的数学正确性基线、自动化测试体系与性能基线，为 M1–M6 多 Agent 扩展提供可验证基础。

---

## 1. M0 全部 10 项任务完成状态

| 编号 | 任务内容 | 状态 | 关键证据 / 产出 |
|---:|---|---|---|
| 1 | 审查 NLOPT 与 IPOPT 目标函数方向 | **已完成** | 发现 6 个原始 `.POMDP` 文件头写 `values: rewards` 但实为 Cost；经 PM 确认引入显式 `ObjectiveSense`（默认 `MinimizeCost`，同步支持 `MaximizeReward`）及 $\beta^t$ 折扣加权，详见 [M0_MATH_CORRECTNESS_AUDIT.md](docs/M0_MATH_CORRECTNESS_AUDIT.md) |
| 2 | 建立可手算的最小 POMDP 测试模型 | **已完成** | [test_m0_oracle_and_objective.cpp](tests/unit/test_m0_oracle_and_objective.cpp) 覆盖 2 动作 3 状态 $H=1$、$A \ne H$ 多步折扣模型（$A=2,H=3$ 与 $A=4,H=2$）、紧约束混合策略解析 LP 模型及 12 状态 sub-$10^{-6}$ 模型 |
| 3 | 使用穷举作为独立 Oracle | **已完成** | 在 `test_m0_oracle_and_objective.cpp` 中从零编写不共享求解器代码的完整轨迹树穷举 Oracle（$S \times A$ 全路径展开 + $A^H$ 纯策略枚举 + $H=1$ 单纯形精确 LP 解析解），与 NLOPT、IPOPT-LM、IPOPT-Exact 三方对照通过 |
| 4 | 验证动作概率归一化约束 | **已完成** | 复现并修复 `SolverNLOPT.hpp` 归一化约束 Jacobian 列索引错用 `h` 代替 `A` 的严重 Bug（`CDC19_overtake` 归一化残差由 `0.515` 降至 `8.41e-10`），修复 `POMDP_NLP` 初值 `1/n` → `1/A` |
| 5 | 验证 Belief 更新 | **已完成** | 新增 `tryUpdateBelief`（别名安全、不输出 `NaN`、返回 `BeliefUpdateStatus`），原 `updateBelief` 零似然抛 `std::runtime_error`；修复 `SparseBelief` 无效 `pruned()` 与 `Probability.hpp` 稀疏采样越界循环；[test_m0_belief_update.cpp](tests/unit/test_m0_belief_update.cpp) 手算分数对照误差 $< 10^{-12}$ |
| 6 | 验证累计违规概率与 Chance Constraint | **已完成** | 确认 $t=1\dots H$ 首次命中去重语义；修复 `SolverNLOPT`、`POMDP_NLP` 与 `SparseModel` 中 `checkDifferentSmall(p, 0.0)` 漏计 $\le 10^{-6}$ 概率的 Bug；修复 IPOPT `g_l[0]=0.0` 下界障碍与 `bound_relax_factor`；伴随梯度与有限差分一致 |
| 7 | 修复 IPOPT 梯度内存问题 | **已完成** | ASan 实测复现原始 `POMDP_NLP::eval_grad_f` `alloc-dealloc-mismatch`（[02_original_asan_memory_ub.log](docs/m0_logs/02_original_asan_memory_ub.log)）；改为解析伴随梯度消除全部 4 处 `new[]`/`delete` UB；ASan+UBSan 全套 `ctest` 0 错误 |
| 8 | 检查 Hessian 回调维度和求解失败处理 | **已完成** | 移除 `eval_h` 中 `assert(n == 4); assert(m == 2)`，规范 `limited-memory`（`nnz_h_lag = 0`）并新增一般维度精确 Lagrangian Hessian；新增 `SolveResult` / `SolverStatus` 区分成功、可行未收敛、不可行、超时、数值错误、非法输入与失败；IPOPT 改为内存传解与可配置 `linear_solver`（默认 `mumps`）；NLOPT 设置 `max_eval_=2000` 防止退化不可行死循环 |
| 9 | 建立 CTest 自动化测试 | **已完成** | 修复 [CMakeLists.txt](CMakeLists.txt)（补齐 `IPOPT_DEFINITIONS`、移除错误 `-lIpopt`、支持 Release/Debug/Sanitizer），注册 3 个 CTest 套件（每测试 30s 超时），Release / Debug / ASan+UBSan 均 **3/3 100% 通过** |
| 10 | 记录原始示例的性能基线 | **已完成** | 完成修复前/修复后 5 个原始示例（`overtake`、`CDC19_overtake`、`CDC19_intersection`、`CDC19_merge`、`Force_merge`）及 Dense/Sparse 对照实测，详见 [M0_PERFORMANCE_BASELINE.md](docs/M0_PERFORMANCE_BASELINE.md) |

---

## 2. 源码与测试变更清单

- **新增头文件与实现**：
  - `include/SolverTypes.hpp`：`ObjectiveSense`、`SolverStatus`、`SolveResult`
  - `include/CPOMDPObjective.hpp`：共享精确目标/累计违规概率评估、反向伴随解析梯度、一般维度精确 Lagrangian Hessian 与独立残差核验
  - `src/SolverIPOPT.cpp`：将 `POMDPSolver_IPOPT` 实现移出头文件（消除 ODR 多重定义），实现 `solveStep()` 与完整状态映射
- **核心修复文件**：
  - `include/POMDP_NLP.hpp`、`src/POMDP_NLP.cpp`
  - `include/SolverIPOPT.hpp`、`include/SolverNLOPT.hpp`、`src/SolverNLOPT.cpp`
  - `include/utilities/Utils.hpp`、`include/utilities/Probability.hpp`
  - `include/SparseModel.hpp`、`src/SparseModel.cpp`、`src/Model.cpp`、`src/CassandraParser.cpp`
  - `CMakeLists.txt`
- **新增 CTest 单元测试与基准程序**（保留全部原始 `tests/run_*.cpp` 与 `input/*.POMDP` 未删）：
  - `tests/unit/test_m0_oracle_and_objective.cpp`
  - `tests/unit/test_m0_belief_update.cpp`
  - `tests/unit/test_m0_derivatives_hessian_and_failures.cpp`
  - `tests/bench_m0_baseline.cpp`
- **文档与完整原始日志**：
  - `M0_PROGRESS_REPORT.md`
  - `docs/M0_MATH_CORRECTNESS_AUDIT.md`
  - `docs/M0_PERFORMANCE_BASELINE.md`
  - `docs/m0_logs/00_environment.log` ~ `06_m0_post_fix_benchmark.log`

---

## 3. 自动化验证摘要

全部验证均在容器 `mpc-cpomdp-dev:ubuntu24.04` 中实跑（完整日志见 [05_m0_build_and_ctest.log](docs/m0_logs/05_m0_build_and_ctest.log) 与 [06_m0_post_fix_benchmark.log](docs/m0_logs/06_m0_post_fix_benchmark.log)）：

| 验证阶段 | 构建退出码 | CTest 结果 | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **3/3 Passed (100%)** | 0.06 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **3/3 Passed (100%)** | 0.07 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **3/3 Passed (100%, 0 sanitizer errors)** | 0.34 s |
| `bench_m0_baseline`（5 个原始场景全量基准） | 0 | 全部场景约束残差 `< 1e-7`，退出码 `0` | — |
| `run_overtake` 原始示例完整回合 Smoke | 0 | 9 步全部 `Success`，正常到达终止态，退出码 `0` | — |

---

## 4. 约束核对与 M1 就绪状态

- [x] 未修改 `master` 分支（仍指向基线提交 `2e0c6c4`）
- [x] 未开始任何 Multi-Agent 功能开发
- [x] 未删除或破坏任何原始 `.POMDP` 示例及 `tests/run_*.cpp`
- [x] 每项数学修复均附带手算解析测试，并与独立穷举 Oracle 完成 NLOPT / IPOPT 三方对照
- [x] 完整保留修改前编译失败、ASan 内存崩溃、数学缺陷复现与性能基线原始日志
- [x] M0 全部退出条件满足，可正式进入 **M1（Interaction Scene 与单 Agent Bayesian Intent Estimator）**
