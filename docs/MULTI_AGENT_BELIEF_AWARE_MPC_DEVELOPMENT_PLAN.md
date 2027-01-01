# Multi-Agent Belief-Aware MPC 开发方案

> 状态：Development Plan / v0.1  
> 目标仓库：`Claude-Samson/MPC_CPOMDP`  
> 开发分支：`feat/multi-agent-belief-aware-mpc`  
> 基线分支：`master`  
> 基线提交：`2e0c6c4023e5cc5229d6053cecbbc016e2ac0e71`  
> 语言与工具链：C++17、CMake、Eigen、NLOPT、IPOPT  
> 文档性质：开发路线与接口契约；本提交不修改原求解器实现。

---

## 1. 项目目标

将现有 MPC-C-POMDP 求解器扩展为一个面向自动驾驶动态交通交互的 **Multi-Agent Belief-Aware MPC** 原型。核心研究问题不是简单地把更多障碍物加入状态向量，而是：

1. 对关键交通参与者的隐含驾驶意图和行为模式进行概率估计；
2. 根据自车候选行为，建模其他车辆可能产生的响应；
3. 在有限预测时域内进行带风险约束的行为级滚动决策；
4. 将行为决策交给连续轨迹优化器生成可执行轨迹；
5. 由独立安全验证模块检查最终轨迹，不把 C-POMDP 的概率约束当作绝对安全证明。

**目标定位：** C-POMDP 是交互决策层，不替代感知、运动预测、连续轨迹优化和独立安全验证。首期以可复现的仿真研究原型为目标，不能将本仓库直接视为 L4 实车可部署系统。

### 1.1 首期目标

- 支持自车与多个关键动态交通参与者的交互建模；
- 对每个关键参与者维护可更新的行为意图 Belief；
- 建立受自车行为影响的其他车辆响应模型；
- 支持跟车、让行、通行、汇入、超车、取消操作等行为级动作；
- 支持有限时域累计风险约束；
- 支持滚动时域求解、Warm Start、求解失败检测和安全回退；
- 提供单车、双车和三车交互场景的可重复测试；
- 保留原有 POMDP / SparseModel API，采用适配层渐进扩展。

### 1.2 非目标与边界

首期明确不做：

- 不枚举所有交通参与者的完整联合笛卡尔积状态空间；
- 不把场景中的每个静态/动态障碍物都建成 POMDP Agent；
- 不将高维连续转向、加速度控制直接离散成大型 POMDP 动作空间；
- 不让 C-POMDP 代替连续动力学可行性检查；
- 不把行为模型的概率输出解释为真实世界的安全保证；
- 不在缺少基准测试前宣称达到 10 Hz、L4 或量产级实时性。

---

## 2. 现有代码基线

### 2.1 代码结构与已有能力

当前 `master` 的核心结构：

| 模块 | 路径 | 当前职责 |
|---|---|---|
| 通用模型 | `include/Model.hpp` | Dense POMDP 状态、动作、观测、转移与奖励 |
| 稀疏模型 | `include/SparseModel.hpp`、`src/SparseModel.cpp` | 稀疏转移矩阵与稀疏 Belief 支持 |
| NLOPT 求解器 | `include/SolverNLOPT.hpp`、`src/SolverNLOPT.cpp` | SLSQP 滚动优化 |
| IPOPT 求解器 | `include/SolverIPOPT.hpp` | 基于 IPOPT 的非线性优化 |
| IPOPT NLP | `include/POMDP_NLP.hpp`、`src/POMDP_NLP.cpp` | 目标函数、风险约束与导数回调 |
| Cassandra 解析 | `include/utilities/CassandraParser.hpp`、`src/CassandraParser.cpp` | 读取 Cassandra POMDP 文件 |
| 示例 | `input/*.POMDP` | 超车、汇入、交叉口等离散模型 |
| 运行入口 | `tests/run_*.cpp` | 示例场景执行程序 |

现有 `SparseModel` 以单一状态索引表示世界状态，并按自车动作存储状态转移矩阵。它适合读取已经离散化的 POMDP 模型，但若将 N 个交通参与者的所有位置、速度、车道和意图组合成一个完整联合状态，状态规模会随 Agent 数量快速膨胀。

现有示例中，`input/overtake.POMDP` 声明 2,091 个状态和 5 个动作；`tests/run_overtake.cpp` 使用单一初始状态构造 one-hot Belief。该示例能验证离散模型求解流程，但不能单独证明具备在线多车意图估计能力。

### 2.2 开始扩展前必须完成的正确性审查

以下事项作为 M0 阻断项。先通过最小单元测试和解析算例确认，再重构；不要在多 Agent 新功能中掩盖旧问题。

| ID | 文件 / 函数 | 需要核验或修复的事项 | 验收要求 |
|---|---|---|---|
| BASE-01 | `include/SolverNLOPT.hpp`：`cost()` 与 `set_min_objective()` | 回调累加的是 Belief 下的期望 Reward，但 NLOPT 接口执行最小化。需统一 Reward/Cost 符号约定 | 构造两个动作的解析小模型，证明求解器选择高 Reward 动作；NLOPT 与独立穷举结果一致 |
| BASE-02 | `src/POMDP_NLP.cpp`：`eval_f()` | IPOPT 默认求解最小化问题，当前回调计算期望 Reward；需与 BASE-01 使用同一目标定义 | 同一解析小模型下 IPOPT、NLOPT 和穷举的最优动作一致 |
| BASE-03 | `src/POMDP_NLP.cpp`：`eval_grad_f()` | 使用 `new Number[]` 分配临时数组，当前释放语句为标量 `delete` | 改为 RAII 容器或正确的数组释放；ASan/UBSan 无内存错误 |
| BASE-04 | `src/POMDP_NLP.cpp`：`eval_h()` | 回调中存在固定维度断言（`n == 4`、`m == 2`），与一般 Horizon / Action 维度不一致 | 明确使用 Limited-memory Hessian 时的回调契约；若支持精确 Hessian，则实现一般维度结构和值 |
| BASE-05 | `POMDP_NLP::eval_g()`、NLOPT 风险约束回调 | 核验累计违规概率的传播、去重、时间范围和约束方向 | 与小型可枚举模型的精确风险概率逐项一致 |
| BASE-06 | NLOPT 的动作概率约束 | 核验每个时刻动作概率非负、上界和归一化约束；检查当前向量不等式约束的符号与容差 | 每个时刻概率和为 1，约束残差有自动化测试 |
| BASE-07 | 求解器失败路径与动作提取 | 当前滚动执行包含从优化分布采样动作的路径；需明确失败、超时、非有限结果和不可行解的处理 | 不允许使用未初始化或上一轮残留解；输出状态明确区分成功、可行但未收敛、不可行、超时 |
| BASE-08 | Belief 更新 | 核验观测似然、转移、归一化、零概率观测和稀疏剪枝的行为 | Belief 非负、总和为 1；零似然和数值下溢有确定处理 |
| BASE-09 | 测试与构建 | 当前 CMake 将 `tests/*.cpp` 构建为可执行文件；需检查是否注册 CTest 和自动断言 | `ctest` 能运行核心回归；失败返回非零退出码 |

**重要代码事实：** `POMDP_NLP` 当前以 `const Belief&` 保存传入 Belief 的引用，而不是构造时复制。因此，若调用方在对象生命周期内原地更新同一个 Belief 对象，NLP 回调可以观察到更新后的内容。后续重构必须显式定义对象所有权和生命周期，避免悬空引用；不要把“引用会自动同步”误解为线程安全。

### 2.3 基线性能测量

在修改算法前，先记录原始仓库的：

- 编译器、优化选项、Eigen / NLOPT / IPOPT 版本；
- 各示例的状态数、动作数、非零转移数、Horizon；
- 单次求解耗时 P50 / P95 / P99、最大耗时；
- 优化器迭代数、目标函数评估次数、约束残差；
- 求解成功率、不可行率、超时率；
- Dense Belief 与 Sparse Belief 的耗时和数值差异。

所有性能数据必须注明 CPU、线程数、编译模式和输入场景。不得用不同硬件或不同 Horizon 的数字直接宣称加速。

---

## 3. 目标系统架构

建议采用五层结构：

```text
Perception / Prediction Inputs
          |
          v
[1] Interaction Scene & Agent Selection
          |
          v
[2] Bayesian Intent Belief Estimator
          |
          v
[3] Multi-Agent C-POMDP Decision MPC
          |
          v
[4] Continuous Trajectory Optimizer
          |
          v
[5] Independent Safety Verification
          |
          v
      Executable Plan
```

### Layer 1：Interaction Scene 与关键 Agent 选择

输入可以包含所有感知目标，但只有与自车决策存在实质影响的关键 Agent 才进入交互模型。

关键 Agent 选择依据：

1. 自车与目标的时空冲突区是否重叠；
2. 目标是否可能进入自车未来可达走廊；
3. 目标是否影响汇入、交叉、超车或让行决策；
4. 目标是否可能对自车动作产生行为响应；
5. TTC、最小预测间距、相对速度和预测占用概率。

首期采用 Top-K 关键 Agent，K 必须是可配置参数。建议先以 K=1 建立回归基线，再验证 K=2、K=3；不要一开始就追求无上限 Agent 数量。

非关键动态目标仍应进入连续规划器和独立安全检查，不因未进入 C-POMDP 而被忽略。

### Layer 2：Bayesian Intent Belief Estimator

将可观测物理状态与隐藏行为状态分离。

自车状态：

[
x^E_t=(p_x,p_y,v,psi,a,kappa)
]

第 i 个交通参与者的可观测状态：

[
x^i_t=(p^i_x,p^i_y,v^i,psi^i,	ext{lane}^i,mathcal{F}^i)
]

其中 `F` 表示几何包络或 footprint。

隐藏行为模式（首期示例）：

[
z_iin{
	ext{KeepLane},
	ext{Yield},
	ext{Accelerate},
	ext{Brake},
	ext{Merge},
	ext{Turn}
}
]

Belief：

[
b^i_t(z)=P(z_i=zmid o_{0:t},a^E_{0:t-1})
]

Bayesian 更新：

[
b^i_{t+1}(z')
=eta;P(o_{t+1}mid z',x^i_{t+1})
sum_z P(z'mid z,a^E_t,c_t)b^i_t(z)
]

其中：

- (o_{t+1})：新观测与运动残差；
- (a^E_t)：自车行为；
- (c_t)：道路结构、优先权、相对位置和交互上下文；
- (eta)：归一化因子。

必须让转移模型显式依赖自车行为，否则它只是行为分类器，不是交互响应模型。

首期不应把“激进/保守”标签直接当作真实驾驶者身份。可将驾驶风格作为可选的慢变量或先验参数，行为意图作为快速变化变量，两者分开维护。

### Layer 3：Multi-Agent C-POMDP Decision MPC

#### 3.1 自车行为动作

首期使用有限、可解释的行为动作集合：

[
A_E=
{
	ext{Keep},
	ext{Follow},
	ext{Yield},
	ext{Proceed},
	ext{Merge},
	ext{Overtake},
	ext{Abort}
}
]

具体动作集合由场景配置决定；不适用的动作必须屏蔽。

优化变量可以继续沿用每个预测步的动作概率分布 (gamma_t(a))，但必须明确概率分布的语义、归一化约束和最终动作提取策略。不能把动作概率直接当作车辆控制量。

#### 3.2 多 Agent 交互转移

对关键 Agent 建立响应模型：

[
P(z'_{1:K}mid z_{1:K},a^E,c)
]

完整联合分布在 Agent 数量增加时会快速膨胀。首期建议采用 **因子化 Belief + 稀疏 Pairwise Interaction Factors**：

[
b(z_{1:K})
approx
rac{1}{Z}
prod_i phi_i(z_i)
prod_{(i,j)inmathcal E}psi_{ij}(z_i,z_j,c_{ij})
]

- (phi_i)：单车行为证据；
- (psi_{ij})：车辆之间的冲突、跟驰、让行或协同关系；
- (mathcal E)：由交互关系筛选出的稀疏因子边；
- (Z)：归一化常数。

当 (mathcal E) 为空时，退化为独立 Agent 近似。必须在文档、配置和日志中明确当前使用的是独立近似还是带 Pairwise 因子的模型，不能将因子化近似描述为精确联合推断。

#### 3.3 目标函数

可采用如下结构，权重必须通过实验确定：

[
J =
w_pJ_{mathrm{progress}}
+w_rJ_{mathrm{rule}}
+w_cJ_{mathrm{comfort}}
+w_iJ_{mathrm{interaction}}
+w_uJ_{mathrm{uncertainty}}
]

其中：

- Progress：道路进度和任务完成；
- Rule：交通规则、车道和优先权；
- Comfort：加速度、加加速度、曲率变化；
- Interaction：对其他 Agent 响应的合理性；
- Uncertainty：不确定性和过度冒险惩罚。

统一接口应明确是最大化 Reward 还是最小化 Cost。内部建议统一使用“最小化 Cost”，并在适配层将原始 Reward 转成负号，避免 NLOPT / IPOPT 的符号语义不一致。

#### 3.4 概率风险约束

定义关键 Agent i 在预测时域内发生冲突/违规事件为 (C_i)。可以使用保守风险分配：

[
Pleft(igcup_{i=1}^{K}C_iight)
leq sum_{i=1}^{K}P(C_i)
leq epsilon_{mathrm{total}}
]

即分配 (epsilon_i)，满足：

[
sum_iepsilon_ileqepsilon_{mathrm{total}}
]

该 Union Bound 不要求事件独立，但可能保守。风险分配需要考虑 Agent 的冲突相关性和严重程度，且必须对整个预测时域定义清楚，避免把逐步概率约束误写成累计概率保证。

C-POMDP 概率约束只在模型和概率校准成立时有意义。它不是对模型外行为、感知漏检、分布漂移或数值求解失败的安全证明。

### Layer 4：Continuous Trajectory Optimizer

C-POMDP 输出行为意图或行为约束，例如：

- Yield：在冲突区前保持可停车状态；
- Proceed：仅在风险和通行条件满足时通过；
- Merge：指定目标车道与可接受间隙；
- Follow：给出前车约束和期望时距；
- Overtake：给出超车走廊、目标车辆和退出条件；
- Abort：取消当前操作并回到可行安全走廊。

连续轨迹优化器负责：

- 车辆动力学；
- 速度、加速度、转向和曲率约束；
- 动态障碍物几何约束；
- 车辆包络与道路边界；
- 轨迹平滑和可执行性。

C-POMDP 不负责替代上述约束。接口应允许接入不同车辆模型和 footprint；后续可接入乘用车模型或牵引车-半挂车单铰接模型，不将特定车型假设写入通用 Belief 层。

### Layer 5：Independent Safety Verification

对最终候选轨迹进行独立检查，至少包括：

- 动态安全距离与 TTC；
- 多目标预测占用冲突；
- 车辆完整几何包络；
- 可停车性 / 制动可行性；
- 道路边界和交通规则；
- 轨迹时序、状态连续性和动力学可行性。

验证失败时应触发明确的回退策略，而不是放宽 C-POMDP 风险阈值直到“求解成功”。

---

## 4. 核心数据结构与接口建议

首期接口应简单、稳定、可测试。以下为语义草案，不是要求一次性按此命名实现。

```cpp
struct AgentKinematicState {
    int64_t id;
    double timestamp;
    double x;
    double y;
    double vx;
    double vy;
    double yaw;
    double length;
    double width;
};

enum class ManeuverMode {
    KeepLane,
    Yield,
    Accelerate,
    Brake,
    Merge,
    Turn
};

struct AgentIntentBelief {
    int64_t agent_id;
    std::vector<double> mode_probabilities;
    double timestamp;
    bool valid;
};

enum class EgoBehavior {
    Keep,
    Follow,
    Yield,
    Proceed,
    Merge,
    Overtake,
    Abort
};

struct InteractionScene {
    double timestamp;
    AgentKinematicState ego;
    std::vector<AgentKinematicState> agents;
    // Lane / conflict-zone / priority / prediction context
};

struct InteractionDecision {
    EgoBehavior behavior;
    double expected_cost;
    double estimated_risk;
    bool feasible;
    bool solver_converged;
};
```

实现要求：

- 所有输入必须带时间戳和单位约定；
- Agent ID 在一个规划周期内稳定；
- 缺失观测、过期观测和低置信度观测有显式状态；
- 概率向量必须校验非负、有限值和归一化；
- 不允许用默认零值悄悄替代缺失的速度、航向或尺寸；
- 对外接口不暴露 Eigen 内部对象作为长期 ABI；
- 日志记录输入快照、Belief、风险预算、求解状态和最终行为。

---

## 5. 开发阶段与交付门禁

### M0 — 原始求解器正确性与基线冻结

**目标：** 在原始单 Agent 模型上确认目标函数、Belief 更新和概率约束正确。

工作项：

1. 构建干净的 C++17 Release / Debug；
2. 建立 2–5 状态的解析 POMDP 单元测试；
3. 修复 Reward/Cost 符号一致性；
4. 检查动作概率约束与风险约束；
5. 修复 IPOPT 梯度内存释放问题；
6. 梳理 Hessian 回调与 Limited-memory 配置；
7. 建立 Belief 更新与风险计算的穷举 oracle；
8. 记录原始场景性能基线。

**退出条件：**

- NLOPT、IPOPT 与小模型穷举结果一致；
- Belief 更新和风险概率与解析结果一致；
- ASan/UBSan 无已知内存错误；
- 所有失败状态可检测；
- 原有示例可复现，性能基线归档。

### M1 — Interaction Scene 与单 Agent Bayesian Baseline

**目标：** 先建立真实交通语义输入，不直接把 Cassandra 文件作为新模块的唯一接口。

工作项：

1. 定义 `InteractionScene` 和 Agent 状态契约；
2. 实现 Top-K 关键 Agent 选择；
3. 实现单 Agent 多意图 Belief；
4. 用观测残差更新 Belief；
5. 提供确定性回放接口。

**测试场景：** 前车制动、相邻车辆切入、交叉口来车让行。

**退出条件：** 每帧 Belief 可复现；概率归一化；缺失和延迟观测处理有测试。

### M2 — 双 Agent 交互响应模型

**目标：** 让其他车辆的行为概率受自车动作影响。

工作项：

1. 实现 (P(z'_imid z_i,a_E,c))；
2. 将自车行为与他车响应建立条件转移；
3. 区分“独立预测”与“响应式预测”；
4. 加入行为模式切换和滞回，避免概率抖动；
5. 与恒定速度、独立多模态预测基线比较。

**测试场景：** 双车汇入、无保护左转、对向车抢行、跟车与急刹。

**退出条件：** 相同观测下，不同自车行为能产生有解释性的不同响应分布；所有转移概率合法。

### M3 — Multi-Agent Factorized Belief

**目标：** 支持 K=2、3 个关键 Agent，不构造无约束的全局联合状态表。

工作项：

1. 单 Agent 因子；
2. Pairwise Interaction Factor；
3. 稀疏交互图构建；
4. Belief 近似推断；
5. K 与因子边数的复杂度统计；
6. 与小规模精确联合枚举进行误差对照。

**退出条件：** 对可精确枚举的小模型，近似 Belief 的误差有量化报告；Agent 数增加时内存与耗时可解释。

### M4 — Multi-Agent C-POMDP Decision MPC

**目标：** 将多 Agent Belief 接入滚动行为决策。

工作项：

1. 行为级动作集和场景动作屏蔽；
2. 多 Agent 响应转移；
3. 时域累计风险预算；
4. Warm Start；
5. 确定性行为提取与可选随机策略；
6. 求解超时、不可行和数值异常回退；
7. NLOPT / IPOPT 求解结果一致性检查。

**退出条件：** 多场景风险约束与独立 oracle 对照通过；没有不可检测的求解失败；滚动更新 Belief 正确。

### M5 — 连续轨迹优化适配

**目标：** 将行为级决策转成连续可执行轨迹约束。

工作项：

1. 行为到轨迹约束的适配器；
2. 预测占用与冲突区接口；
3. 车辆动力学和几何 footprint 接口；
4. 轨迹优化失败回退；
5. 独立安全验证接口。

**退出条件：** 行为决策与轨迹优化接口可重复；轨迹约束满足性有独立检查；失败回退可测。

### M6 — 场景基准与性能评估

**目标：** 评估交互合理性、风险约束、实时性和扩展性。

必须提供：

- 单车、双车、三车场景；
- 规则基线、独立预测 MPC、Belief-aware 决策 MPC 对照；
- 固定随机种子和可重放输入；
- K、Horizon、意图模式数、因子边数的消融；
- 风险阈值 (epsilon) 的敏感性；
- P50 / P95 / P99 延迟和求解失败率；
- 所有结果对应的配置、代码 SHA 和场景版本。

---

## 6. 场景集与评价指标

### 6.1 首期场景

| 场景 | 关键交互 | 核心验证点 |
|---|---|---|
| Lead Vehicle Braking | 前车急减速 | 跟车 / 制动响应与风险约束 |
| Cut-in | 邻车切入本车道 | 切入意图 Belief 和让行决策 |
| Lane Merge | 两车争抢汇入间隙 | 自车动作对他车响应的影响 |
| Unprotected Left Turn | 对向车辆与横向交通 | 多车冲突关系和通行时机 |
| Intersection Crossing | 多方向来车 | 多 Agent 风险预算 |
| Overtaking | 前车、对向车、后车 | 多车联合交互与超车取消 |
| Dense Traffic | 多个潜在冲突目标 | Top-K 选择和复杂度控制 |

### 6.2 指标

**交互建模：**

- Intent NLL / Brier Score；
- Expected Calibration Error；
- 行为模式切换延迟；
- 响应式预测相对独立预测的增益；
- 多 Agent 近似 Belief 相对精确枚举的误差。

**规划质量：**

- 碰撞与最小间距；
- 冲突区占用冲突；
- 通行效率与任务完成率；
- 急减速、加速度和 jerk；
- 不必要停车与决策反复；
- 让行 / 汇入 / 超车行为合理性。

**约束与工程：**

- 经验风险违规率；
- 风险约束残差；
- 求解成功率、超时率和不可行率；
- P50 / P95 / P99 求解延迟；
- K、Horizon、Agent 模式数变化时的时间与内存复杂度。

不能只报告平均成功率；必须报告尾部风险和失败案例。

---

## 7. 建议目录结构

在不破坏原有代码的前提下，逐步增加：

```text
include/
  interaction/
    AgentState.hpp
    InteractionScene.hpp
    AgentSelection.hpp
    IntentBelief.hpp
    BayesianIntentEstimator.hpp
    InteractionFactor.hpp
  decision/
    BehaviorAction.hpp
    MultiAgentCPOMDP.hpp
    RiskBudget.hpp
    DecisionResult.hpp
  adapters/
    TrajectoryPlannerAdapter.hpp
    SafetyVerifierAdapter.hpp

src/
  interaction/
  decision/
  adapters/

tests/
  unit/
  interaction/
  decision/
  regression/

scenarios/
  single_agent/
  two_agent/
  multi_agent/

docs/
  MULTI_AGENT_BELIEF_AWARE_MPC_DEVELOPMENT_PLAN.md
  architecture/
  experiments/
```

实际落地时按阶段增量创建，不要求 M0 一次性建空目录。

---

## 8. 本地开发启动

### 8.1 已有本地仓库

```bash
git fetch origin
git switch --track origin/feat/multi-agent-belief-aware-mpc
git status --short --branch
git rev-parse HEAD
```

如果本地还没有该仓库：

```bash
git clone https://github.com/Claude-Samson/MPC_CPOMDP.git
cd MPC_CPOMDP
git fetch origin
git switch --track origin/feat/multi-agent-belief-aware-mpc
```

### 8.2 依赖与初始构建

当前 README 声明的主要依赖为：

- C++17 编译器；
- CMake >= 3.9；
- Boost；
- Eigen 3；
- NLOPT；
- IPOPT；
- BLAS。

先按仓库原有构建方式验证环境：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

随后运行已有示例，并保存完整日志。若当前环境无法找到 IPOPT / NLOPT，应先解决依赖发现和链接问题，不要同时改算法代码。

### 8.3 开发纪律

- 所有开发只在 `feat/multi-agent-belief-aware-mpc` 分支进行；
- 不直接修改 `master`；
- 每个阶段先冻结接口和验收契约，再实现；
- 算法变更必须附带解析小模型或可复现反例；
- 任何性能结论都必须注明硬件、编译选项和配置；
- 不允许以“求解器返回成功”代替约束残差和轨迹安全检查；
- 不在同一提交中混合数学修复、大规模重构和新功能。

---

## 9. 首个本地开发任务

建议从以下顺序开始，不要先写 Multi-Agent 联合状态枚举：

1. **M0.1：** 建立最小 POMDP 解析测试（2 个动作、少量状态、可手算期望回报）。
2. **M0.2：** 修复并验证 NLOPT / IPOPT 目标函数方向。
3. **M0.3：** 修复 IPOPT 梯度内存问题，检查 Hessian 与约束回调。
4. **M0.4：** 建立 Belief 更新和累计风险概率的 oracle 测试。
5. **M0.5：** 冻结旧版求解器基线和性能报告。
6. **M1.1：** 新增交通场景输入结构与单 Agent Bayesian Intent Estimator。

完成 M0 后再进入多 Agent 扩展。若 M0 发现的数学或数值问题无法在原始小模型上解释清楚，不得继续叠加新功能。

---

## 10. 最终技术原则

本项目的核心不是“把多个障碍物塞进 POMDP”，而是：

**以关键交互 Agent 为对象，利用 Bayesian Belief 表达行为意图不确定性，以自车行为条件化他车响应模型，再通过带风险预算的滚动决策生成行为约束，最后由连续轨迹优化和独立安全验证完成可执行规划。**

该分层方式保留 C-POMDP 对隐藏意图和部分可观测性的表达能力，同时避免完整联合状态空间随交通参与者数量指数膨胀。

在获得可复现实验、概率校准、约束验证和实时性证据之前，本项目仅作为研究与规划原型，不构成实车安全认证。
