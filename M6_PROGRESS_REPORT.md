# M6 阶段进度报告（M6_PROGRESS_REPORT）与 M0–M6 全里程碑收口总结

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（`master` 全程锁定 `2e0c6c4` 未改动）  
> 阶段目标：构建可重放、固定种子的 7 类首期场景闭环基准与 4 项系统消融实验，输出包含 P50/P95/P99 尾延迟、风险残差、求解失败率与多基线对照的完整可复现评估报告。

---

## 1. M6 完成项清单

| 工作项 | 模块路径 | 核心内容 |
|---|---|---|
| 7 类场景闭环仿真与三规划器评测框架 | `include/benchmarks/M6ScenarioSuite.hpp` | 版本化场景集 `m6-v1.0`（`LeadBraking / CutIn / LaneMerge / UnprotectedLeftTurn / IntersectionCrossing / Overtaking / DenseTraffic`），统一对比 `RuleBased`、`IndependentMPC` 与 `BeliefAwareMPC`，收集安全/净距/进度/切换/风险残差/P50-P95-P99/失败日志 |
| CTest 场景基准与消融自动化回归测试 | `tests/unit/test_m6_scenario_benchmarks.cpp` | 纳入 CTest，在 Release / Debug / ASan+UBSan 三套配置下全量验证 7 场景 × 3 规划器、Top-$K$（1..5）、Horizon（1..4）、因子推断模式、$\epsilon$ 敏感性及固定种子比特级可复现性 |
| Release 全量 P50/P95/P99 评测程序 | `tests/bench_m6_full_evaluation.cpp` | 每种规划器执行 **700 步** 真实 Layer 1–5 闭环 + 4 项消融与 NLOPT/IPOPT 后端对照，归档原始数据至 [docs/m6_logs/02_m6_release_full_benchmark.log](docs/m6_logs/02_m6_release_full_benchmark.log) |
| 完整基准与消融评估文档 | [docs/experiments/M6_BENCHMARK_EVALUATION.md](docs/experiments/M6_BENCHMARK_EVALUATION.md) | 汇总硬件/工具链/SHA/场景版本、全部 5 张定量对照表、尾延迟与失败率及工程边界声明 |

---

## 2. M6 核心实测亮点（Release，`m6-v1.0`）

- **全场景稳定性与实时性（700 步闭环）**：`BeliefAwareMPC` 实现 **0 碰撞、0 风险违规、0 决策/轨迹回退**，全链路 Layer 1–5 延迟 **P50 = `0.329 ms`**、**P95 = `1.065 ms`**、**P99 = `1.145 ms`**、**Max = `1.180 ms`**。
- **扩展性与消融**：
  - 6 车 `DenseTraffic` 从 $K=1$ 扩至 $K=5$，因子内存保持 $\le 2.5\text{ KB}$，P99 从 `0.697 ms` 平滑增至 `1.049 ms`；
  - `IntersectionCrossing`（$K=3$）$H=1\dots 4$ 累计风险线性单调递增（`0.0037 → 0.0147`），$H=4$ P99 仅 `0.606 ms`；
  - `LaneMerge` $\epsilon \in [0.005, 0.20]$ 呈现单调安全-效率权衡（进度 `20.18 m → 42.57 m`，残差始终 $\le 0.0000$）；
  - NLOPT 与 IPOPT 在 $K=3$ 闭环中轨迹与风险 4 位小数一致，NLOPT P99 速度快 **56×**（`0.264 ms` vs `15.180 ms`）。

### 全量回归结果（M0 + M0.5 + M1 + M2 + M3 + M4 + M5 + M6）

完整三配置日志归档于 [docs/m6_logs/01_m6_build_and_ctest.log](docs/m6_logs/01_m6_build_and_ctest.log)：

| 构建配置 | 构建退出码 | CTest 结果 | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **14/14 Passed (100%)** | 0.68 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **14/14 Passed (100%)** | 2.44 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **14/14 Passed (100%，0 sanitizer errors)** | 7.77 s |

---

## 3. M0–M6 全里程碑路线图完成总览

| 里程碑 | 核心交付 | Commit SHA | 状态 |
|---|---|---|---|
| **M0** | 原始 C-POMDP 求解器数学审查、目标方向/梯度内存/归一化/首次违规修复、Oracle 对照与基线 | `cd4e4c7`, `051f22f` | 完成 |
| **M0.5** | 预分配 `ObjectiveWorkspace`、滚动 Warm-Start 与确定性多起点优化 | `cb30a9c` | 完成 |
| **M1** | `InteractionScene` SI 契约、Top-K 关键 Agent 选择与单 Agent `BayesianIntentEstimator` | `e1053a1` | 完成 |
| **M2** | 自车行为条件化 `ResponseTransitionModel`、滞回滤波与 4 场景基线对照 | `9cadd07` | 完成 |
| **M3** | 多 Agent 因子化联合信念（稀疏成对交互因子、阻尼 BP、顺序 CAVI Mean-Field 与小规模精确枚举 Oracle） | `5ee41c0` | 完成 |
| **M4** | 线性规模 $S=7K$ 多 Agent C-POMDP 决策 MPC、Boole 风险预算、动作屏蔽、Risk-Safe 提取与 NLOPT/IPOPT 一致性 | `2bac542` | 完成 |
| **M5** | Layer 4 行为-轨迹约束适配、乘用车与牵引车-半挂车双刚体包络、MRM 回退与 Layer 5 独立安全校验 | `042724a` | 完成 |
| **M6** | 7 类首期场景闭环基准、3 规划器对照、4 项系统消融、P50/P95/P99 尾延迟与完整评估报告 | 本次提交 | 完成 |
