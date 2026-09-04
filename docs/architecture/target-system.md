# FPE 目标系统技术方案

- 文档状态：目标架构
- 当前实现：0.1.0 `STRATEGY_BUDGET`
- 目标主线：状态感知的 `STOCK_TARGET`
- 决策边界：[ADR-0001](../decisions/0001-portfolio-decision-ownership.md)
- 演进决策：[ADR-0002](../decisions/0002-state-aware-stock-decision-control-plane.md)
- 实施拆解：[实施工作大全与技术方案](implementation-plan.md)

## 1. 定位与原则

FPE 是面向中低频系统化投资的组合决策控制面。它消费 SAA 或其他治理系统已经批准的策略版本，以及
截至 `known_at_cutoff` 的持仓、市场、Alpha、风险、成本和限制快照，输出一份具有明确有效期、可独立
审计和确定性回放的 Portfolio Release 候选。

系统遵循以下原则：

1. 一个运行只有一个权威决策层和一份最终目标；
2. 历史证据决定长期可信度，当前状态只决定批准范围内的使用强度；
3. 股票层统一处理策略重合、风险、成本、流动性和当前持仓；
4. 模型负责预测分布和优化，硬风险与执行安全由独立规则保证；
5. 不确定时允许减少风险、保持持仓或不交易；
6. 离线验证模型变化，近线生成组合决策，在线系统可靠执行；
7. 所有输入、派生物、求解结果和审计产物版本化、不可变并可追溯。

## 2. 系统边界与所有权

| 能力 | FPE | SAA/治理系统 | 数据或执行基础设施 |
|---|---|---|---|
| 策略实现、Strategy Card | 读取冻结版本 | 拥有 | 不拥有 |
| 逻辑与经验准入 | 校验批准证据 | 拥有 | 提供验证数据 |
| 当前适用性与 Alpha 合成 | 拥有 | 独立复核 | 提供快照 |
| 策略预算优化 | 拥有 | 禁止重新优化 | 不拥有 |
| 股票目标优化 | 拥有 | 禁止重新优化 | 不拥有 |
| 主风险和成本估计 | 拥有或消费版本化模型 | 独立复核 | 提供数据 |
| 最新执行可行性 | 提供决策时输入 | 拥有投影规则 | 提供交易状态 |
| 订单、成交、账户事实 | 不拥有 | 拥有 | 券商/交易所事实源 |
| 发布批准 | 生成候选，不自批 | 治理流程拥有 | 不拥有 |

FPE 不建设通用行情仓库、通用回测 IDE、券商网关、OMS/EMS 或毫秒级行情状态机。需要这些能力时通过
版本化快照和事件契约接入。

## 3. 目标运行架构

```text
离线研究与准入
  Strategy Card / Walk-forward / 成本容量 / 参数稳定性 / 版本批准
                              |
                              v
数据快照层
  StrategyRelease / AlphaSnapshot / PortfolioState / MarketState
  RiskModelSnapshot / CostModelSnapshot / TradingRestrictions
                              |
                              v
FPE 近线决策
  时间与完整性校验
       -> 当前状态与策略适用性
       -> Alpha 校准与合成
       -> STOCK_TARGET 优化
       -> 独立硬约束审计
       -> 解释、归因和原子发布
                              |
                              v
SAA 在线执行
  最新可交易性投影 -> 下单/撤单 -> 部分成交/拒单 -> 真实持仓
                              |
                              v
独立反馈
  ExecutionBundle -> 成本校准 / Alpha 兑现 / 风险偏差 / 模型漂移
```

这里的离线、近线和在线是运行责任边界，不是三个互相竞争的经济目标。FPE 的股票级目标仍然统一最大化
扣除风险、成本和不确定性后的账户效用。

## 4. 领域模型

### 4.1 策略生命周期

建议由 SAA/治理系统维护：

```text
DRAFT -> RESEARCH_VALIDATED -> SHADOW -> PAPER -> ACTIVE
                                             \-> SUSPENDED -> RETIRED
```

FPE 只消费允许状态和版本。运行时适用性下降可以使策略降权或不使用，但不能自动把未批准策略变成
`ACTIVE`，也不能改变策略模型结构和核心参数。

### 4.2 Alpha Provider

策略内部实现可以保持黑盒，但外部经济语义必须透明。每个批准策略按标准接口输出：

- 股票标识与可用股票池；
- 多个预测期限；
- 已校准预期收益；
- 预测标准差或分位数；
- 置信度与样本支持；
- Alpha 衰减或半衰期；
- 容量、单票上限和 ADV 上限；
- `as_of`、`known_at`、`valid_until`；
- 策略、模型和数据版本。

持有周期不是组合优化器外部的固定资金仓。组合决策比较继续持有的剩余 Alpha、退出成本、风险和机会
成本，决定实际持有时长。策略声明的期限和衰减是预测属性，而不是绝对执行命令。

### 4.3 当前市场状态

第一版仅使用少量连续维度：

- 趋势强度；
- 波动率；
- 流动性；
- 股票相关性和风险集中度；
- 市场广度；
- 策略或交易拥挤度。

可以附带三到五个用于解释的状态概率，但不得让大量人工 regime 成为关键业务分支。市场状态输出必须
包含不确定性；无法识别主要驱动时，正确动作是收缩预测或减少风险，而不是强制选择一个状态。

### 4.4 策略当前适用性

策略长期证据与短期适用性分开：

```text
applicability = f(
  approved_out_of_sample_evidence,
  current_market_match,
  recent_live_calibration,
  degradation,
  crowding_and_capacity,
  model_uncertainty
)
```

输出至少包含 `FULL`、`REDUCED`、`ZERO`、`INSUFFICIENT_EVIDENCE`，以及稳定 reason code。适用性只在
批准的上下限内调节 Alpha 或风险容量。

## 5. 数据契约

所有输入契约必须包含：

```text
schema_version, source_id, source_version,
as_of, known_at, valid_until, sha256
```

`as_of` 表示数据所描述的市场时间，`known_at` 表示系统实际获得该信息的时间。任何 `known_at` 晚于运行
`known_at_cutoff` 的记录必须失败关闭。

### 5.1 StrategyRelease

保存批准状态、策略版本、模型哈希、可用期限、容量、允许参数范围、适用条件、退化条件和 kill 条件。
该产物由 SAA/治理系统签发，FPE 只校验和消费。

### 5.2 AlphaSnapshot

建议采用长表 Parquet：

| 字段 | 含义 |
|---|---|
| `strategy_id`, `strategy_version` | 来源和版本 |
| `symbol` | 证券标识 |
| `horizon` | 1D、5D、20D 等预测期限 |
| `expected_return` | 统一单位的预期收益 |
| `forecast_std` | 预测不确定性 |
| `confidence` | 已校准置信度 |
| `decay_half_life` | Alpha 衰减 |
| `max_position`, `max_adv_fraction` | 容量限制 |
| `as_of`, `known_at`, `valid_until` | 时间语义 |

未经校准、单位不明的原始模型分数不能直接跨策略相加。原始分数可作为审计字段保存，但组合优化使用的
必须是统一期限和单位的收益预测或明确的代理效用。

### 5.3 PortfolioState

保存账户 NAV、现金、真实持仓、可卖数量、成本基础和未成交订单。未成交订单必须进入状态，否则可能在
订单尚未成交时重复产生交易。

### 5.4 RiskModelSnapshot

至少包含股票因子暴露、因子协方差、特异风险、行业分类、Beta、缺失值处理和有效期。第一版采用
`B F B' + D` 风险结构，缺失或过期风险模型不得静默退化为零风险。

### 5.5 CostModelSnapshot

至少包含佣金、税费、买卖价差、ADV、波动率、冲击参数、融券成本和可交易性。第一版使用可解释的线性或
分段线性/二次成本，真实成交数据充分后再校准非线性模型。

### 5.6 TradingRestrictions

包含禁买禁卖、停牌、涨跌停、T+1、融券数量、个股和行业限额、账户杠杆、现金、换手及审批限制。

### 5.7 PortfolioRelease 与 ExecutionBundle

Portfolio Release 保存权威目标、建议交易、预期收益风险成本、有效期、归因和审计结果。Execution Bundle
保存 submitted/accepted/rejected/partially-filled/filled/cancelled/expired 事件，并引用原始
`portfolio_release_id`。反馈不得修改或覆盖原始 Run Bundle。

## 6. 决策模型

### 6.1 STRATEGY_BUDGET

当前模型继续负责策略族版本选择和策略预算，在策略收益空间中优化稳健收益、协方差、CVaR、权重变化、
角色限制和家族互斥。其长期用途是兼容、基准、治理和降级，不再被定义为股票模式的硬前置阶段。

### 6.2 STOCK_TARGET

第一版决策变量：

- `x[i]`：股票最终目标权重；
- `u[i] = x[i] - current[i]`：建议交易权重。

多个策略的预测先经离线校准和当前适用性缩放：

```text
composite_alpha[i] = sum(
  applicability[k]
  * confidence[k, i]
  * calibrated_alpha[k, i]
)
```

股票优化目标：

```text
maximize
  expected_alpha(x)
  - risk_aversion * portfolio_risk(x)
  - transaction_cost(x - current)
  - uncertainty_penalty(x)
  - turnover_penalty(x - current)
```

第一版硬约束：

- Gross、Net、杠杆和现金；
- 个股多空上限；
- 行业、Beta 和批准的风格暴露；
- 总换手和单票交易量；
- ADV 参与率；
- 禁买禁卖、T+1、停牌和涨跌停；
- 融券可用量；
- 最小交易金额和手数在执行投影阶段处理。

策略预算如被使用，只能表现为 Alpha 缩放先验、策略风险贡献上限、容量边界或软惩罚。同一 Release 不得
同时要求精确策略资金份额和发布另一套股票权威目标。

### 6.3 求解器策略

第一版保持凸问题：

- 使用 CVXPY 作为模型表达层；
- OSQP 处理 QP；
- Clarabel 处理 SOCP；
- HiGHS 作为 LP/QP 备选；
- 当前 SciPy SLSQP 保留给 `STRATEGY_BUDGET` 和兼容测试。

求解结果必须由不依赖求解器内部状态的独立审计器重算硬约束。求解器成功但审计失败时状态为
`AUDIT_FAILED`，不得发布可执行目标。

### 6.4 多周期演进

取得可靠 Paper 和成交数据后，可扩展为滚动时域控制：预测未来多期收益、风险、流动性和成交场景，优化
动作序列但只执行最近一步，再根据真实反馈重新规划。MPC、成交概率模型或受约束强化学习属于后续可选
能力，不是股票 MVP 的前置条件。

## 7. 运行流程和状态

一次运行按以下顺序执行：

1. 解析并归一化 RunSpec；
2. 固定 `decision_at` 和 `known_at_cutoff`；
3. 校验所有输入哈希、schema、时间和有效期；
4. 校验策略版本、批准状态和运行边界；
5. 加载当前持仓、未成交订单和限制；
6. 计算市场状态和策略当前适用性；
7. 校准、缩放并合成股票 Alpha；
8. 加载风险和成本模型；
9. 求解股票目标；
10. 独立重算全部硬约束；
11. 生成解释、归因、诊断和有效期；
12. 原子发布不可变 Run Bundle；
13. 等待治理批准；
14. SAA 消费批准 Release 并发布 Execution Bundle；
15. FPE 在后续独立运行中分析反馈。

继续沿用现有稳定状态，并按需增加 `STALE_INPUT`、`APPROVAL_REQUIRED` 和 `EXECUTION_DIVERGED` 诊断码。
诊断码与运行状态分离，避免为每种原因膨胀顶层状态枚举。

失败降级顺序必须由 Policy 明确指定，例如：

```text
正常 STOCK_TARGET
  -> 收紧风险和换手后重求解
  -> 保持当前持仓
  -> 只允许批准的减风险交易
  -> 现金或最近合法安全组合
```

禁止求解失败后临时更换未经批准的目标函数。

## 8. Run Bundle

目标结构：

```text
runs/<run_id>/
  manifest.json
  request/{run_spec.yaml,resolved_run_spec.yaml,compiled_policy.json}
  input/{strategy_releases/,alpha_snapshots/,portfolio_state.parquet,
         market_state.json,risk_model/,cost_model.parquet,restrictions.yaml}
  derived/{strategy_applicability.parquet,calibrated_alpha.parquet,
           composite_alpha.parquet}
  solver/{problem_summary.json,solver_metadata.json,sensitivity.json}
  audit/{temporal_audit.json,data_quality.json,constraint_audit.json,
         decision_explanation.json}
  output/{portfolio_release.json,stock_targets.parquet,suggested_trades.parquet}
```

现有原子发布、全产物 SHA-256 和基于快照的 replay 保留。实时执行反馈通过另一个不可变 Bundle 引用原
Release，不写回其目录。

## 9. 代码目标结构

```text
src/fpe/
  kernel/
    contracts/{common,strategy,alpha,portfolio,risk,execution}.py
    decision_spi.py
    registry.py
    artifacts.py
    temporal.py
    diagnostics.py
  application/
    orchestrator.py
    run_spec.py
    replay.py
    compare.py
  providers/{alpha,risk,cost,portfolio,market_state}/
  packs/
    strategy_budget_v1/
    stock_target_v1/
    market_context_v1/
  adapters/{short_alpha,execution,storage}/
  audit/{temporal,constraints,attribution,data_quality}.py
```

统一 SPI：

```python
class DecisionModel(Protocol):
    manifest: CapabilityManifest

    def validate_inputs(self, context, inputs, policy) -> ValidationResult: ...
    def optimize(self, context, inputs, policy) -> DecisionSolution: ...
    def audit(self, solution, inputs, policy) -> AuditResult: ...
```

Registry 根据 `decision_level + plugin_id + plugin_version` 分派。应用层不得直接导入某个 Business Pack
的数据类型或 adapter。`run_spec/1.0` 继续只读兼容，通用具名输入和 schema pinning 进入
`run_spec/2.0`。

## 10. 部署和存储

第一阶段采用模块化单体，不拆微服务：

- Python 3.11+；
- Parquet 保存矩阵和长表，JSON/YAML 保存小型契约；
- 本地开发继续使用文件 RunStore；
- 生产产物使用 S3/MinIO 类对象存储；
- PostgreSQL 只保存运行索引、审批状态和 Bundle 引用；
- 无状态 Worker 在固定镜像中执行单个 Run；
- 调度器按日、小时或事件触发；
- secrets 不进入 Run Bundle，运行只记录凭据版本或连接标识。

没有经过业务期限证明，不引入 Kafka、Flink、分布式在线特征库或大量常驻微服务。分钟级 Alpha 出现并
通过 Paper 证明价值后，再为该路径增加事件流和在线状态存储。

## 11. 验证、测试和监控

### 11.1 契约和时间测试

- schema 兼容、版本 pinning 和必填字段；
- 时区、`as_of`、`known_at` 和 `valid_until`；
- 未来数据、修订数据和历史股票池；
- 输入哈希和 Bundle 篡改；
- 同一输入的确定性哈希和回放。

### 11.2 优化器属性测试

- 所有硬约束独立复算；
- 无 NaN、Inf 和未声明单位；
- Alpha 归零时不产生无因大交易；
- 成本提高时对应交易不应无解释增加；
- 不确定性提高时风险不得无解释增加；
- 输入顺序变化不改变经济结果；
- 不可行问题按 Policy 降级而不是静默放宽。

### 11.3 模型验证

- walk-forward 和严格样本外；
- 参数扰动和模型版本比较；
- 市场状态分层；
- 成本、容量和延迟压力测试；
- 策略重合和 Alpha 冲突；
- 风险模型错误、数据缺失和极端波动；
- Shadow/Paper 与基准的增量价值。

### 11.4 生产监控

重点指标：

- Alpha 校准和扣成本兑现率；
- 预测风险与实际风险偏差；
- 预测成本与真实滑点偏差；
- 策略边际贡献和重合；
- Gross、Net、Beta、行业和风格暴露；
- 换手、ADV 使用和容量；
- 数据新鲜度、求解成功率、审计失败率和回放失败率；
- target/feasible/filled/actual 的偏差及原因；
- 拒单、部分成交和过期目标数量。

## 12. 建设阶段与验收门槛

### P0：通用内核重构

- 引入通用 DecisionModel SPI 和按决策层分派的 Policy compiler；
- RunSpec 与 short-alpha 专用输入解耦；
- 保持 0.1.0 行为、CLI 和 replay 兼容；
- 验收：原测试全部通过，相同演示输入的经济结果不变。

### P1：策略发布与 Alpha 契约

- 定义 StrategyRelease、AlphaSnapshot 和多期限预测；
- 完成单位、时间、有效期、容量和版本审计；
- 验收：任意批准策略可通过统一接口供给预测，未来或过期数据失败关闭。

### P2：简化市场状态与适用性

- 实现六个以内连续状态指标；
- 实现批准边界内的 `FULL/REDUCED/ZERO/INSUFFICIENT_EVIDENCE`；
- 验收：每次调整都有证据和 reason code，不确定时能够降低风险。

### P3：STOCK_TARGET MVP

- 接入持仓、风险、成本和限制快照；
- 实现凸股票优化和独立约束审计；
- 发布股票目标、建议交易、归因和有效期；
- 验收：确定性 replay、全部硬约束通过，并与等权、当前持仓和策略预算基线比较。

### P4：Shadow/Paper 闭环

- 接入 SAA 可行性投影和 Paper 执行；
- 发布 Execution Bundle；
- 对账四层持仓并校准成本；
- 验收：连续运行无重复下单或状态漂移，任意差异可回溯。

### P5：受控反馈

- 监控 Alpha 兑现、成本偏差、策略退化和模型漂移；
- 只在批准范围内自动降权，模型核心参数仍通过离线新版本发布；
- 验收：动态行为可关闭、可比较、可回放，异常自动收缩风险。

### P6：按证据增加多周期或在线能力

- 在 Paper 数据证明单期近线决策不足后，再引入 MPC、成交概率、盘中重规划或受约束强化学习；
- 验收：相对 P5 在严格样本外和真实成本下有稳定增量价值，且不破坏审批、失败关闭和审计边界。

## 13. 暂不建设

为控制复杂度，在 P0-P4 不建设：

- 运行时自动搜索策略核心超参数；
- 同一样本联合选择策略模型和股票仓位；
- 大量人工 market regime 分支；
- 端到端无模型强化学习；
- 毫秒级实时组合重优化；
- 为组织边界而拆分的大量微服务；
- FPE 内部券商连接和账户记账。

这些能力只有在明确解决已观测瓶颈、通过 Shadow/Paper 验证并拥有可靠回退方案时才进入路线图。

## 14. 当前文档定位升级

原有文档中继续有效的部分：

- FPE 是跨策略数值组合优化的唯一所有者；
- SAA 拥有策略实现、准入、批准、执行和账户事实；
- 同一 Release 只能有一个权威 `decision_level`；
- 优化器不能批准自己的结果；
- target/feasible/filled/actual 四层证据不得互相覆盖；
- 当前只实现 `STRATEGY_BUDGET`，`STOCK_TARGET` 必须 fail-closed。

需要升级或澄清的部分：

| 原表述或隐含理解 | 升级后定位 |
|---|---|
| FPE 只是 SAA 的策略预算工具 | FPE 是通用组合决策控制面，SAA 是首个策略与执行适配方 |
| 两种模式是长期对等主线 | 两者仍是互斥发布模式，但 `STOCK_TARGET` 是目标主线 |
| 先预算再股票是默认生产链路 | 策略预算不再是股票模式的硬前置，只能作为先验或边界 |
| 策略只提供历史 PnL | 股票模式要求多期限、带不确定性和有效期的股票 Alpha |
| 当前状态判断可能等于重新准入 | 准入仍由 SAA 拥有，FPE 只在批准范围内调节使用强度 |
| FPE 可能演变为完整线上交易系统 | FPE 保持离线/近线，SAA 保持在线执行和账户事实 |
| 端到端意味着在线自调所有参数 | 统一经济目标，但慢参数离线发布、快状态近线更新、执行在线反馈 |

升级后的架构保持 ADR-0001 的所有权边界，同时消除静态硬两阶段容易产生的局部最优和责任混淆。
