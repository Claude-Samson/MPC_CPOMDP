# M5 阶段进度报告（M5_PROGRESS_REPORT）

> 仓库：`MPC_CPOMDP`  
> 分支：`feat/multi-agent-belief-aware-mpc`（未改动 `master`）  
> 前置基线：M0（`051f22f`）+ M0.5（`cb30a9c`）+ M1（`e1053a1`）+ M2（`9cadd07`）+ M3（`5ee41c0`）+ M4（`2bac542`）  
> 阶段目标：完成 **Layer 4（连续轨迹优化适配）** 与 **Layer 5（独立安全验证）**，实现行为到连续轨迹约束转换、多目标预测占用（含非关键背景车）、通用车辆动力学与完整几何包络（乘用车 + 牵引车-半挂车单铰接模型）、轨迹优化失败/不安全回退及全链路端到端验证。

---

## 1. M5 完成项清单

| 工作项 | 模块路径 | 核心实现与契约 |
|---|---|---|
| 通用车型动力学、完整包络与 Layer 5 独立安全校验器 | `include/adapters/SafetyVerifierAdapter.hpp`、`src/adapters/SafetyVerifierAdapter.cpp` | 1. **通用车辆模型与完整包络**：支持 `VehicleType::PassengerCar`（单刚体 OBB）与 `VehicleType::TractorSemitrailer`（牵引车 + 鞍座铰接半挂车双 OBB 及防折头铰接角约束 $|\psi_1 - \psi_2| \le \theta_{\max}$），不向 Belief 层写入任何特定车型假设<br>2. **精确几何检验**：基于分离轴定理（SAT）与凸多边形边-顶点精确欧氏距离 `obbMinDistance`，杜绝近似圆包络漏检<br>3. **全场景预测占用构建**：`buildSceneOccupancies` 同时为关键交互车（Belief 加权轨迹预测）与**全部非关键背景车**（恒速预测）生成时空占用框，确保非关键车绝不脱离 Layer 5 安全校验<br>4. **独立安全校验维度**：时序单调性、状态连续性、限速、加减速/加加速度/曲率/曲率变化率/铰接角、全车角点道路边界、多车预测占用最小净距、动态 TTC 与让行停止线可停车性 |
| Layer 4 行为-轨迹约束适配器、可插拔优化接口与 MRM 回退 | `include/adapters/TrajectoryPlannerAdapter.hpp`、`src/adapters/TrajectoryPlannerAdapter.cpp` | 1. **行为到连续约束转换**：`translateDecision` 将 7 类 `EgoBehavior`（`Keep / Follow / Yield / Proceed / Merge / Overtake / Abort`）转译为车道走廊、目标车速、跟驰时距、冲突区让行停止线或应急制动约束（绝不把动作概率直接当作控制量）<br>2. **可插拔优化后端**：抽象接口 `ITrajectoryOptimizer` + 内置确定性 `KinematicTrajectoryOptimizer`（含加加速度限幅、过阻尼横向换道追踪与单铰接半挂车扫掠运动学）<br>3. **安全回退铁律**：主轨迹优化失败或被 Layer 5 拒绝时，**绝不放宽 C-POMDP 风险阈值 $\epsilon$**，立即切换至确定性最小风险机动（MRM）安全停车轨迹并再次接受 Layer 5 独立校验 |
| M5 单元测试与 Layer 1–5 闭环集成测试 | `tests/unit/test_m5_trajectory_adapter_and_safety.cpp`、`tests/unit/test_m5_closed_loop_decision_to_safety.cpp` | 1. SAT 几何与双刚体半挂车包络验证、Layer 5 全部 9 类负向故障注入测试（含非关键背景车碰撞拦截）<br>2. 模拟优化器发散失败与鲁莽不安全轨迹的 MRM 安全回退验证、乘用车与半挂车同场景无缝切换验证<br>3. Layer 1–5 全链路（3 关键车 + 1 非关键背景车）8 步闭环确定性与端到端时延基准 |

---

## 2. 定量验证结果与性能实测

完整三配置构建与实测日志归档于 [docs/m5_logs/01_m5_build_and_ctest.log](docs/m5_logs/01_m5_build_and_ctest.log)（容器 `mpc-cpomdp-dev:ubuntu24.04`，`g++ 13.3.0`，`CMake 3.28.3`）：

### 2.1 Layer 5 独立校验与 MRM 回退验证（`test_m5_trajectory_adapter_and_safety`）
- **全部 9 类负向故障注入 100% 检出**：`NonMonotonicTime`、`StateDiscontinuity`、`SpeedLimitExceeded`、`DynamicsLimitExceeded`（曲率/加加速度）、`ArticulationLimitExceeded`（半挂车折头角 `0.95 rad > 0.65 rad`）、`RoadBoundaryExceeded`、针对**非关键背景车**的 `OccupancyCollisionOrClearance`、`LowTTC` 以及 `UnstoppableBeforeStopLine`。
- **失败与拒绝回退验证**：
  - 正常让行：`Normal = Success`（停止线可停车裕度 **`5.851 m`**）；
  - 模拟主优化器失败：`FailOpt = OptimizerFailedFallbackUsed`（MRM 回退通过 Layer 5 校验）；
  - 模拟鲁莽不安全主轨迹：`UnsafeOpt = SafetyRejectedFallbackUsed`（主轨迹被 Layer 5 拒绝，自动切换 MRM 回退并通过 Layer 5 校验）。
- **多车型无痛切换（同汇入决策，Release）**：

| 车型模型 | 包络体数 | 3.0s 末横向位移 `end_y` | 最大曲率 `max_kappa` | 最大铰接角 `max_artic` | 道路越界量 | Layer 5 结果 |
|---|---:|---:|---:|---:|---:|---|
| `PassengerCar` | 1 OBB | 3.1894 m | 0.0630 1/m | 0.0000 rad | **0.0000 m** | **Safe** |
| `TractorSemitrailer` | 2 OBB（牵引车+半挂车） | 3.0805 m | 0.0540 1/m | 0.1756 rad ($\le 0.65$) | **0.0000 m** | **Safe** |

### 2.2 Layer 1–5 全链路闭环实测（`test_m5_closed_loop_decision_to_safety`，Release）

| 车型 | 场景规模（Top-K + 背景车） | 安全通过步数 | Layer 5 校验目标数 | 最小 OBB 净距 | 端到端 P50 (ms) | 端到端 P95 (ms) | 确定性复现 |
|---|---|---:|---:|---:|---:|---:|---|
| **`PassengerCar`** | 3 关键车 + 1 非关键背景车 | **8/8** | **4/4** | **1.409 m** | **0.307** | **0.330** | 100% 比特级一致 |
| **`TractorSemitrailer`** | 3 关键车 + 1 非关键背景车 | **8/8** | **4/4** | **1.109 m** | **0.294** | **0.302** | 100% 确定性 |

### 2.3 全量回归结果（M0 + M0.5 + M1 + M2 + M3 + M4 + M5）

| 构建配置 | 构建退出码 | CTest 结果 | 耗时 |
|---|---:|---|---:|
| Release (`-DCMAKE_BUILD_TYPE=Release`) | 0 | **13/13 Passed (100%)** | 0.56 s |
| Debug (`-DCMAKE_BUILD_TYPE=Debug`) | 0 | **13/13 Passed (100%)** | 1.15 s |
| Debug + ASan/UBSan (`-DENABLE_SANITIZERS=ON`) | 0 | **13/13 Passed (100%，0 sanitizer errors)** | 3.46 s |

---

## 3. M5 退出条件核对与 M6 衔接

- [x] 行为决策到连续轨迹约束转换可重复且语义显式
- [x] 预测占用与冲突区接口同时覆盖关键交互车与非关键背景车
- [x] 支持乘用车与牵引车-半挂车单铰接完整几何包络及动力学限幅
- [x] 主轨迹优化失败与安全校验拒绝均触发确定性 MRM 安全回退（不放宽 $\epsilon$）
- [x] Layer 5 独立安全校验覆盖 9 类安全违规并有完整负向测试与全链路闭环验证
- **下一步（M6）**：推进 **全场景基准与性能评估（Scenario Benchmarks & Ablation Suite）** —— 覆盖单车/双车/三车/密集车流 7 类首期场景，横向对比规则基线、独立预测 MPC 与 Belief-Aware 交互 MPC，完成 $K$/Horizon/因子边数消融、$\epsilon$ 敏感性分析与 P50/P95/P99 尾延迟及失败率归档。
