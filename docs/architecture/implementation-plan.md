# FPE 实施工作大全与技术方案

- 文档状态：实施计划
- 上游依据：[目标系统技术方案](target-system.md)、[ADR-0001](../decisions/0001-portfolio-decision-ownership.md)、[ADR-0002](../decisions/0002-state-aware-stock-decision-control-plane.md)
- 当前基线：0.1.0，`STRATEGY_BUDGET` 可运行，`STOCK_TARGET` fail-closed
- 本文定位：把目标架构拆成可排期、可验收的工作项，并给出每项的技术方案

## 0. 约定

**编号**：`W-<族>-<序号>`。族含义：

| 族 | 含义 |
|---|---|
| `X` | 横切基础设施，被多个阶段依赖，不属于任何单一阶段 |
| `P0`–`P6` | 目标文档 §12 的建设阶段 |
| `T` | 测试体系 |
| `O` | 工程、部署与运维 |

**规模**：`S` ≈ 1–2 人日，`M` ≈ 3–5 人日，`L` ≈ 6–10 人日，`XL` ≈ 10 人日以上。估算是相对刻度，不是承诺。

**状态**：本文所有工作项初始状态均为未开始，除非在"现状"中注明已有可复用实现。

## 1. 工作项索引

### 1.1 横切基础设施（X）

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-X-1 | 时点内核 `kernel/temporal.py` 与通用契约头 | M | — |
| W-X-2 | 诊断码注册表与状态/诊断分离 | S | — |
| W-X-3 | Policy 驱动的降级阶梯执行器 | M | W-X-2 |
| W-X-4 | 独立硬约束审计器 `audit/` | L | W-X-2 |
| W-X-5 | Run Bundle 2.0 布局（`derived/`、`audit/`） | M | W-X-4 |
| W-X-6 | 决策确定性与哈希规范（浮点/求解器可复现性） | L | — |
| W-X-7 | 数据质量审计器 `audit/data_quality.py` | M | W-X-1 |
| W-X-8 | 解释与归因产物 `audit/attribution.py` | L | W-X-5 |

### 1.2 P0 通用内核重构

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P0-1 | `kernel/contracts.py` 拆包，剥离策略预算专有类型 | M | — |
| W-P0-2 | `DecisionModel` SPI（validate_inputs/optimize/audit） | M | W-P0-1 |
| W-P0-3 | Registry 按 `decision_level + plugin_id + version` 分派 | S | W-P0-2 |
| W-P0-4 | Policy compiler 注册表与 `CompiledPolicy` 基类 | M | W-P0-1 |
| W-P0-5 | `run_spec/2.0` 通用具名输入 + 1.0 只读兼容 | L | W-P0-4 |
| W-P0-6 | `application/` 拆分为 orchestrator/run_spec/replay/compare | M | W-P0-5 |
| W-P0-7 | `providers/` 输入提供者抽象 | M | W-P0-5 |
| W-P0-8 | `adapters/` 重组为 short_alpha/execution/storage | S | W-P0-7 |
| W-P0-9 | 迁移与兼容验收（0.1.0 行为不变） | M | W-P0-1..8 |

### 1.3 P1 策略发布与 Alpha 契约

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P1-1 | `StrategyRelease` 契约与校验 | M | W-X-1, W-P0-1 |
| W-P1-2 | `AlphaSnapshot` 契约与 Parquet 长表 schema | M | W-X-1 |
| W-P1-3 | Alpha Provider SPI 与参考实现 | M | W-P1-2, W-P0-7 |
| W-P1-4 | 多期限归一与 Alpha 衰减模型 | L | W-P1-2 |
| W-P1-5 | 离线 Alpha 校准与校准产物版本化 | L | W-P1-2 |
| W-P1-6 | 容量与 ADV 上限契约字段贯通 | S | W-P1-2 |
| W-P1-7 | `role_evidence` → `StrategyRelease` 迁移适配 | M | W-P1-1 |

### 1.4 P2 市场状态与适用性

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P2-1 | `MarketStateSnapshot` 契约与六项连续指标 | M | W-X-1 |
| W-P2-2 | `market_context_v1` Pack：状态指标计算 | L | W-P2-1 |
| W-P2-3 | 策略适用性模型与 `FULL/REDUCED/ZERO/INSUFFICIENT_EVIDENCE` | L | W-P2-2, W-P1-1 |
| W-P2-4 | 适用性 reason code 与证据引用 | S | W-P2-3, W-X-2 |
| W-P2-5 | 批准边界钳制（适用性不得越界） | M | W-P2-3, W-P1-1 |

### 1.5 P3 STOCK_TARGET MVP

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P3-1 | `PortfolioState` 契约（含未成交订单） | M | W-X-1 |
| W-P3-2 | `RiskModelSnapshot` 契约与 `B F B' + D` 结构 | L | W-X-1 |
| W-P3-3 | `CostModelSnapshot` 契约与成本函数 | L | W-X-1 |
| W-P3-4 | `TradingRestrictions` 契约 | M | W-X-1 |
| W-P3-5 | 复合 Alpha 合成器 | L | W-P1-4, W-P2-3 |
| W-P3-6 | CVXPY 建模层与求解器栈接入 | L | W-X-6 |
| W-P3-7 | `stock_target_v1` Pack：目标函数与约束构建 | XL | W-P3-1..6 |
| W-P3-8 | 股票模式独立约束审计器 | L | W-X-4, W-P3-7 |
| W-P3-9 | `stock_targets.parquet` / `suggested_trades.parquet` 输出契约 | M | W-P3-7 |
| W-P3-10 | 未成交订单净额与撤单建议 | M | W-P3-1, W-P3-7 |
| W-P3-11 | 股票模式降级阶梯策略 | M | W-X-3, W-P3-7 |
| W-P3-12 | 风险/成本/换手归因分解 | L | W-X-8, W-P3-7 |
| W-P3-13 | 基线比较器（等权/当前持仓/策略预算） | M | W-P0-6 |
| W-P3-14 | `STOCK_TARGET` Policy schema 与编译器 | M | W-P0-4 |

### 1.6 P4 Shadow/Paper 闭环

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P4-1 | `ExecutionBundle` 契约与不可变发布 | L | W-X-5 |
| W-P4-2 | 执行事件模型（submitted…expired） | M | W-P4-1 |
| W-P4-3 | 四层持仓对账器与 reason code | L | W-P4-2, W-X-2 |
| W-P4-4 | SAA 可行性投影接口契约 | M | W-P4-1 |
| W-P4-5 | 重复下单与状态漂移防护 | M | W-P3-10, W-P4-3 |
| W-P4-6 | 实测滑点采集与成本模型校准输入 | M | W-P4-2 |

### 1.7 P5 受控反馈

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P5-1 | Alpha 兑现率与校准漂移监控 | M | W-P4-6 |
| W-P5-2 | 预测风险 vs 实际风险偏差监控 | M | W-P4-3 |
| W-P5-3 | 策略退化检测与自动降权 | L | W-P5-1, W-P2-3 |
| W-P5-4 | 动态行为开关、对比与回放 | M | W-P5-3 |
| W-P5-5 | 异常自动收缩风险的触发与审计 | M | W-P5-3, W-X-3 |

### 1.8 P6 多周期与在线能力（按证据启动）

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-P6-1 | 滚动时域（MPC）决策 Pack | XL | P5 完成且有证据 |
| W-P6-2 | 成交概率模型 | XL | W-P4-2 数据充分 |
| W-P6-3 | 盘中重规划触发与在线状态接入 | XL | W-P6-1 |

### 1.9 测试体系（T）

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-T-1 | 契约与 schema 兼容测试套件 | M | W-P0-1 |
| W-T-2 | 时点与未来数据测试套件 | M | W-X-1 |
| W-T-3 | 优化器属性测试（Hypothesis） | L | W-P3-7 |
| W-T-4 | 确定性与回放测试（跨平台） | M | W-X-6 |
| W-T-5 | 模型验证框架（walk-forward、分层、压力） | XL | W-P3-13 |
| W-T-6 | 篡改、降级与失败关闭测试 | M | W-X-3 |

### 1.10 工程与部署（O）

| ID | 工作项 | 规模 | 依赖 |
|---|---|---|---|
| W-O-1 | CI 流水线（ruff/pyright/pytest/determinism） | S | — |
| W-O-2 | 依赖锁定与运行时组件锁强化 | S | W-X-6 |
| W-O-3 | `RunStore` 协议化与对象存储实现 | M | W-P0-6 |
| W-O-4 | PostgreSQL 运行索引与审批状态 | M | W-O-3 |
| W-O-5 | 无状态 Worker 镜像与单 Run 执行入口 | M | W-O-3 |
| W-O-6 | 调度器与触发契约 | M | W-O-5 |
| W-O-7 | 生产监控指标与告警 | L | W-P4-3 |

## 2. 横切基础设施技术方案

### W-X-1 时点内核与通用契约头

**现状**：时点校验分散在 `RunContext.__post_init__`（仅校验 `known_at_cutoff <= decision_at`）和 `adapters/short_alpha.py`（role evidence 的 `known_at`、PnL 的 `trade_date`/`known_at`）。`valid_until`、`source_id`、`source_version` 完全不存在。

**技术方案**：新增 `src/fpe/kernel/temporal.py`，定义所有输入快照的统一头：

```python
@dataclass(frozen=True)
class SnapshotHeader:
    schema_version: str  # "alpha_snapshot/1.0"
    source_id: str  # 逻辑数据源标识
    source_version: str  # 该数据源的版本或模型版本
    as_of: datetime  # 数据描述的市场时间
    known_at: datetime  # 系统实际获得该信息的时间
    valid_until: datetime | None
    sha256: str  # 内容哈希，与文件哈希交叉校验
```

统一校验入口：

```python
def assert_admissible(header: SnapshotHeader, context: RunContext) -> tuple[Diagnostic, ...]:
    # 1. tzinfo 必须存在，否则 TemporalError
    # 2. known_at > context.known_at_cutoff       -> DataBlocked（硬失败）
    # 3. as_of  > context.decision_at             -> DataBlocked（硬失败）
    # 4. valid_until < context.decision_at        -> STALE_INPUT 诊断
    #    是否升级为 BLOCK 由 policy.staleness_policy 决定
    # 5. sha256 与实际文件哈希不一致              -> ContractError
```

未来数据一律硬失败，过期数据默认 `BLOCK` 但允许 Policy 声明宽限窗口。宽限必须写入 `audit/temporal_audit.json`，不允许静默通过。

`as_of` 与 `known_at` 的区分必须落到每一行数据而非仅文件级：长表契约要求携带行级 `known_at`，文件级头只作为上界声明，加载时校验 `max(row.known_at) <= header.known_at`。

**验收**：任意一类快照，构造 `known_at` 晚于 cutoff、`as_of` 晚于 decision_at、`valid_until` 早于 decision_at 三种输入，分别得到 DATA_BLOCKED、DATA_BLOCKED 和 STALE_INPUT，且都出现在时点审计产物中。

### W-X-2 诊断码注册表与状态/诊断分离

**现状**：`RunStatus` 有 12 个成员，全代码只有 `packs/strategy_budget_v1/model.py:317` 产生过 `OPTIMAL`。`Diagnostic` 结构已存在但只在求解器候选失败时产生一条。

**技术方案**：新增 `src/fpe/kernel/diagnostics.py`，把"发生了什么"从"运行处于什么状态"里彻底分离。

- `RunStatus` 冻结为小集合，只描述运行的终态与可用性；新增原因一律走诊断码，不再扩张状态枚举。
- 诊断码集中注册，每条包含 `code`、默认 `severity`、`category`、`remediation` 模板。禁止在业务代码里裸写字符串码。

```python
class DiagnosticCode(StrEnum):
    STALE_INPUT = "STALE_INPUT"
    APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
    EXECUTION_DIVERGED = "EXECUTION_DIVERGED"
    FUTURE_DATA_REJECTED = "FUTURE_DATA_REJECTED"
    APPLICABILITY_REDUCED = "APPLICABILITY_REDUCED"
    APPLICABILITY_ZERO = "APPLICABILITY_ZERO"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONSTRAINT_BINDING = "CONSTRAINT_BINDING"
    FALLBACK_STAGE_ENTERED = "FALLBACK_STAGE_ENTERED"
    COST_MODEL_EXTRAPOLATED = "COST_MODEL_EXTRAPOLATED"
    RISK_MODEL_COVERAGE_LOW = "RISK_MODEL_COVERAGE_LOW"
    # ...
```

严重级别由 Policy 可上调不可下调：Policy 可以把 `STALE_INPUT` 从 `WARNING` 提到 `BLOCK`，不能把 `FUTURE_DATA_REJECTED` 降到 `INFO`。这条规则本身要有测试。

**验收**：新增运行原因不需要修改 `RunStatus`；诊断码全集有单元测试保证唯一、稳定、有 remediation 文案。

### W-X-3 Policy 驱动的降级阶梯执行器

**现状**：完全缺失。`SolverFailure` 和 `AuditFailure` 直接抛异常终止运行，`SOFT_RELAXED`/`ANCHOR_FALLBACK`/`CASH_FALLBACK`/`INFEASIBLE` 是死枚举。

**技术方案**：Policy 显式声明有序降级阶梯，执行器按序尝试，第一个"求解成功且独立审计通过"的阶段胜出。

```yaml
fallback_ladder:
  - stage: PRIMARY
    status_on_success: OPTIMAL
  - stage: TIGHTEN
    status_on_success: SOFT_RELAXED
    overrides:
      risk_aversion_multiplier: 2.0
      max_turnover_multiplier: 0.5
  - stage: HOLD_CURRENT
    status_on_success: ANCHOR_FALLBACK
    objective: MINIMIZE_DEVIATION_FROM_CURRENT
  - stage: DERISK_ONLY
    status_on_success: ANCHOR_FALLBACK
    trade_direction: RISK_REDUCING_ONLY
  - stage: CASH
    status_on_success: CASH_FALLBACK
```

关键约束，必须在代码和测试里同时固化：

1. **禁止临时更换未经批准的目标函数**。阶梯里的 `objective` 只能取自一个封闭枚举，每个都是 Policy 编译期已校验的形式，不允许运行时构造。
2. **只能收紧，不能放宽**。`overrides` 只接受使可行域变小或惩罚变大的方向；编译期校验乘数方向，违反直接 `PolicyError`。这一条防止"降级"变成"偷偷放宽硬约束"。
3. 每进入一个阶段产生 `FALLBACK_STAGE_ENTERED` 诊断，记录进入原因（求解失败/审计失败/不可行）与上一阶段的失败证据。
4. 所有阶段都失败 → `NO_DECISION`，不发布可执行目标，保留最近合法 Release 引用。

执行器位置：`src/fpe/application/orchestrator.py`，而不是 Pack 内部——降级是编排层职责，Pack 只负责"给定一组参数求一次解"。

**验收**：构造不可行输入（如角色下限超过总容量），验证按声明顺序逐级降级、状态正确、每级都有诊断、且最终解通过独立审计。构造一个试图放宽硬约束的 Policy，编译期被拒。

### W-X-4 独立硬约束审计器

**现状**：`_audit()` 在 `packs/strategy_budget_v1/model.py` 内，与求解器同模块、共享同一份 `weights` 与同一份从 `dataset.metadata` 读出的约束参数。硬约束确实重算了，但审计器和被审计者共享输入解析路径，不满足"独立"的实质要求。

**技术方案**：新建 `src/fpe/audit/constraints.py`，作为独立组件，输入只有三样东西：

1. 决策输出（`stock_targets.parquet` 或 allocation 表），即已经落盘的、与求解器内部状态无关的数值；
2. **原始输入快照**（`input/` 目录下的文件），审计器自己重新解析，不复用 Pack 的加载结果；
3. 编译后的 Policy。

审计器不接受求解器对象、不接受 Pack 构造的矩阵、不接受 Pack 的 `dataset` 对象。这是"独立"的定义。

```python
class ConstraintAuditor(Protocol):
    def audit(
        self,
        decision: DecisionArtifacts,  # 从落盘产物读回
        raw_inputs: RawInputSnapshots,  # 审计器自行解析
        policy: CompiledPolicy,
    ) -> AuditResult: ...
```

`AuditResult` 包含每条约束的 `name`、`limit`、`actual`、`slack`、`binding`、`violated`，全量写入 `audit/constraint_audit.json`。容差从 Policy 读取（`audit_tolerance`），不允许硬编码——当前代码里散落着 `1e-7`、`1e-9`、`1e-12` 三种容差，需要统一收口。

求解成功但审计失败 → 状态 `AUDIT_FAILED`，进入降级阶梯，绝不发布。

**验收**：注入一个绕过求解器直接篡改输出权重的测试用例，审计器必须捕获。审计器代码路径不 import 任何 `fpe.packs.*`，由与 `test_kernel_has_no_adapter_or_pack_imports` 同类的静态测试守护。

### W-X-5 Run Bundle 2.0 布局

**现状**：`request/`、`input/`、`output/`、`solver/`、`adapters/`。目标要求的 `derived/` 与 `audit/` 完全没有；审计只有一个 `solver/post_solve_audit.json`。

**技术方案**：扩展为目标文档 §8 的布局，`manifest.json` 增加 `bundle_layout_version`，replay 按版本选择校验路径，旧 Bundle 保持可回放。

```text
runs/<run_id>/
  manifest.json                     # +bundle_layout_version, +component_lock, +artifacts
  request/{run_spec.yaml,resolved_run_spec.yaml,compiled_policy.json}
  input/                            # 全部输入快照原样快照
  derived/{strategy_applicability.parquet,calibrated_alpha.parquet,composite_alpha.parquet}
  solver/{problem_summary.json,solver_metadata.json,sensitivity.json}
  audit/{temporal_audit.json,data_quality.json,constraint_audit.json,decision_explanation.json}
  output/{portfolio_release.json,stock_targets.parquet,suggested_trades.parquet}
```

`derived/` 是"可由 input 重算出来"的中间物，落盘是为了审计与归因，replay 时必须重算并比对，不得直接采信。这一点要写进 replay 实现：replay 重算 `derived/` 并逐个比对哈希，是比只比对最终决策哈希更强的回归检测。

现有 `RunWriter` 的原子发布（staging + `os.replace`）与全产物哈希机制不变，直接复用。

**验收**：新布局下 replay 通过；篡改 `derived/` 中任一文件，replay 失败并指出具体文件。

### W-X-6 决策确定性与哈希规范

**现状**：SLSQP 单一求解器，`decision_sha256` 直接对完整 `decision_core` 做 JSON 哈希，其中包含 `objective_value`、`expected_daily_return` 等原始浮点数。当前能通过是因为同机同版本；引入 CVXPY/OSQP 后跨平台跨版本必然出现末位差异。

**这是 P3 之前必须解决的问题，否则 replay 会在生产环境大面积假失败。**

**技术方案**：

1. **决策精度声明**。Policy 增加 `decision_precision`（如权重 `1e-8`、金额 `1e-6`）。所有进入决策哈希的数值先按声明精度量化，再规范化序列化。量化是决策的一部分，不是展示层处理——发布出去的目标就是量化后的值。
2. **哈希分层**：
   - `decision_sha256`：只覆盖**权威目标本身**（量化后的目标权重、建议交易、decision_level、有效期）。这是 SAA 消费和审批的对象。
   - `diagnostic_sha256`：覆盖求解器元数据、迭代次数、残差、目标函数值等非权威信息。这些**不进入** `decision_sha256`。
   
   当前实现把 `solver_metadata`（含 `iterations`、`function_evaluations`）放进了决策哈希，这在换求解器版本时必然破坏 replay，需要在本项中剥离。
3. **求解器确定性配置**：固定随机种子；OSQP 关闭 `adaptive_rho`；固定 `max_iter`、`eps_abs`、`eps_rel`；禁用多线程或固定线程数（BLAS 线程数影响浮点归约顺序，通过环境变量在 Worker 镜像中固定）。这些配置写入 `component_lock`。
4. **replay 双重判定**：`decision_sha256` 严格相等为主判据；不等时，额外输出数值差异报告（最大权重偏差、目标函数偏差），区分"真实回归"与"数值噪声"，但**状态一律判失败**，报告只用于诊断。不允许引入容差通过。
5. **输入顺序不变性**：所有长表在加载后按声明主键排序，矩阵按排序后的标的顺序构造。这既是确定性要求，也是 §11.2 的属性测试项。

**验收**：同一输入在两种 CPU 架构、两个 numpy/scipy 补丁版本下产生相同 `decision_sha256`；求解器迭代次数变化不影响 `decision_sha256`。

### W-X-7 数据质量审计器

**现状**：质量校验散落在 `load_strategy_dataset` 中（缺列、NaN、重复行、日历不完整），以异常形式抛出，不产生结构化产物。

**技术方案**：抽出 `src/fpe/audit/data_quality.py`，对每类输入快照执行统一检查，产出 `audit/data_quality.json`：覆盖度（标的/日期）、缺失率、重复键、异常值（收益绝对值超阈、方差为零、常数列）、单位合理性、风险模型覆盖率、成本模型外推比例。

每项检查有 Policy 可配的阈值与严重级别；`BLOCK` 级失败进入降级阶梯而不是直接抛异常终止。这是从"异常驱动"转向"诊断驱动"的关键一步——当前 `DataBlocked` 一抛，运行直接死掉，没有机会走"保持当前持仓"这类合理降级。

**验收**：构造缺失率超阈的 Alpha 快照，运行不崩溃，产生 `BLOCK` 诊断并按阶梯降级到 `HOLD_CURRENT`。

### W-X-8 解释与归因产物

**现状**：完全缺失。`portfolio_release.json` 只有权重和几个汇总数字，无法回答"为什么这只票是这个权重"。

**技术方案**：`src/fpe/audit/attribution.py` 产出 `audit/decision_explanation.json`，至少包含：

- **目标函数分解**：`expected_alpha`、`risk_penalty`、`transaction_cost`、`uncertainty_penalty`、`turnover_penalty` 各自的贡献值与占比；
- **约束绑定报告**：哪些约束在最优点绑定（`slack < tol`），及其对偶变量（影子价格）。CVXPY 可直接取 `constraint.dual_value`，这是解释"是什么限制了仓位"的最有力证据；
- **Alpha 归因**：每只股票的复合 Alpha 拆回各策略贡献 `applicability[k] * confidence[k,i] * calibrated_alpha[k,i]`；
- **相对基线的差异**：相对当前持仓、等权、策略预算基线的权重差与预期效用差；
- **Top-N 变动解释**：交易额最大的 N 只股票，每只给出主导因素（Alpha 上升 / 风险下降 / 约束放开 / 持仓漂移修正）。

对偶变量只在凸问题下有意义，因此本项依赖 W-P3-6 的 CVXPY 接入；`STRATEGY_BUDGET` 的 SLSQP 路径先只做目标函数分解与绑定报告。

**验收**：任取一次运行，能从 `decision_explanation.json` 单独回答"为什么某只股票权重为 0"，答案落在"Alpha 不足 / 风险惩罚 / 成本 / 约束绑定"之一并附数值。

## 3. P0 通用内核重构技术方案

P0 是唯一的返工性工作。当前内核与 `STRATEGY_BUDGET`/SAA 硬绑定，P1–P3 每加一个契约都会加重耦合，因此 P0 必须先做完。P0 的全局验收标准是**行为零变化**：现有 8 个测试不修改即通过，演示输入的 `decision_sha256` 保持不变。

### W-P0-1 契约拆包

**现状**：`src/fpe/kernel/contracts.py` 一个文件 178 行，同时装着通用类型（`RunContext`、`Diagnostic`、`RunStatus`、`FileReference`）和策略预算专有类型（`StrategyDataset`、`StrategyBudgetSolution`、`AllocationRow`、`StrategyMetadata`、`RoleEvidence`）。内核携带了某个 Pack 的数据形状。

**技术方案**：按目标文档 §9 拆为包，并把专有类型下沉到 Pack。

```text
kernel/contracts/
  common.py      RunContext, DecisionLevel, RunStatus, Severity, Diagnostic,
                 FileReference, SnapshotHeader, DecisionSolution(ABC),
                 ValidationResult, AuditResult
  strategy.py    StrategyRelease, StrategyVersionRef, ApprovedBounds
  alpha.py       AlphaSnapshotRef, AlphaRow, Horizon, CalibrationRef
  portfolio.py   PortfolioState, Holding, PendingOrder, StockTarget, SuggestedTrade
  risk.py        RiskModelSnapshot, FactorExposure, FactorCovariance, SpecificRisk
  execution.py   ExecutionEvent, ExecutionBundleRef, ReconciliationRow

packs/strategy_budget_v1/types.py
                 StrategyDataset, StrategyBudgetSolution, AllocationRow,
                 StrategyMetadata
```

`DecisionSolution` 作为抽象基类，只要求两件事：

```python
class DecisionSolution(ABC):
    status: RunStatus
    diagnostics: tuple[Diagnostic, ...]

    @abstractmethod
    def authoritative_payload(self) -> dict[str, Any]:
        """进入 decision_sha256 的权威目标，量化后、模式无关。"""

    @abstractmethod
    def diagnostic_payload(self) -> dict[str, Any]:
        """求解器元数据等非权威信息，不进入 decision_sha256。"""
```

这一拆分同时解决了 W-X-6 中"求解器元数据混入决策哈希"的问题。

`RoleEvidence` 是 SAA 特有的准入证据结构，P1 会被 `StrategyRelease` 取代。过渡期放在 `adapters/short_alpha/` 下，不进内核。

**兼容处理**：`kernel/contracts.py` 保留为转发模块（`from .contracts.common import *`）一个版本周期，避免大规模改动导入路径；同时新增静态测试禁止新代码从转发模块导入。

**验收**：`test_kernel_has_no_adapter_or_pack_imports` 扩展为同时断言内核不含任何模式专有类型名；8 个测试不改即通过。

### W-P0-2 DecisionModel SPI

**现状**：`StrategyBudgetModel` 只有 `optimize(dataset, policy)`，签名直接吃 Pack 专有的 `StrategyDataset`。校验逻辑在 `facade._prepare` 里，审计逻辑在 Pack 内部私有函数里。

**技术方案**：定义统一 SPI，三个阶段职责分离。

```python
class DecisionModel(Protocol):
    manifest: CapabilityManifest

    def validate_inputs(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> ValidationResult: ...

    def optimize(
        self, context: RunContext, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> DecisionSolution: ...

    def audit(
        self, solution: DecisionSolution, inputs: DecisionInputs, policy: CompiledPolicy
    ) -> AuditResult: ...
```

`DecisionInputs` 是具名输入的只读映射，键由 RunSpec 声明，值由 Provider 产出：

```python
class DecisionInputs(Mapping[str, Any]):
    def require(self, name: str, kind: type[T]) -> T: ...
    def optional(self, name: str, kind: type[T]) -> T | None: ...
    def headers(self) -> Mapping[str, SnapshotHeader]: ...
```

内核因此永远不需要知道 `short_alpha_run_bundle` 这类名字。Pack 通过 `inputs.require("strategy_returns", StrategyDataset)` 取自己需要的东西，取不到就是 `ValidationResult` 失败，而不是 `AttributeError`。

注意 Pack 的 `audit()` 与 W-X-4 的独立审计器**不是同一件事**，两者都要有：Pack 自审是模型内部一致性检查（快速失败），独立审计器是发布前的最终闸门（从落盘产物和原始输入重算）。只有后者的结果决定是否发布。

**验收**：`StrategyBudgetModel` 完整实现三个方法；`facade._prepare` 中的模式相关校验迁移进 `validate_inputs`。

### W-P0-3 Registry 按决策层分派

**现状**：`CapabilityRegistry.resolve(plugin_id, plugin_version)`，键里没有 `decision_level`；`facade._registry()` 每次调用重建并 freeze 一个新注册表。

**技术方案**：

```python
def resolve(
    self, decision_level: DecisionLevel, plugin_id: str, plugin_version: str
) -> tuple[CapabilityManifest, DecisionModel]: ...
```

`CapabilityManifest` 增加 `decision_level` 字段，注册时校验 Pack 声明的决策层与 manifest 一致。解析时若 `plugin_id@version` 存在但决策层不匹配，报 `MODEL_BLOCKED` 并明确指出"该组件不服务此决策层"，而不是笼统的"未注册"。

注册表改为模块级单例，在 `packs/__init__.py` 中通过显式注册（不使用 entry-point 自动发现，避免环境差异破坏确定性），启动后 freeze。`component_lock` 记录全部已注册组件而不只是被选中的那个，便于回放时判断环境是否一致。

**验收**：以 `STOCK_TARGET` 请求 `strategy_budget` 组件，得到明确的决策层不匹配错误。

### W-P0-4 Policy compiler 注册表

**现状**：只有 `compile_strategy_budget_policy`，函数开头就 `if decision_level is not STRATEGY_BUDGET: raise PolicyError`。策略预算的字段（`risk_aversion`、`role_min_allocations`、`max_versions_per_family`…）直接构成 `StrategyBudgetPolicy` 这一具体类型，被 facade 的类型签名引用。

**技术方案**：引入 `CompiledPolicy` 基类与按决策层分派的编译器注册表。

```python
@dataclass(frozen=True)
class CompiledPolicy:
    schema_version: str
    decision_level: DecisionLevel
    raw: Mapping[str, Any]  # 归一化后的完整策略
    sha256: str
    fallback_ladder: tuple[FallbackStage, ...]
    staleness: StalenessPolicy
    audit_tolerance: AuditTolerance
    decision_precision: DecisionPrecision
    diagnostic_severity_overrides: Mapping[str, Severity]
```

公共段（降级阶梯、时效、容差、精度、诊断级别）由内核统一编译，模式专有段由注册的编译器处理并作为子对象挂载。`StrategyBudgetPolicy` 变成 `CompiledPolicy` 的一个字段而非替代品。

编译器保持现有的三条重要性质：归一化后再哈希（保证语义等价的不同写法产生相同哈希）、全字段范围校验、拒绝未知求解器。新增校验：降级阶梯只能收紧（见 W-X-3）、诊断级别只能上调。

**验收**：同一份策略的字段顺序、缩进、等价数值写法（`0.10` vs `0.1`）产生相同 `policy_sha256`；`STOCK_TARGET` 策略可编译。

### W-P0-5 run_spec/2.0 通用具名输入

**现状**：`RunSpec` 的字段就是 SAA 的输入清单（`spec.py:27-29` 的 `short_alpha_run_bundle`、`role_evidence`、`base_profile`），`facade.py:14` 直接 `from fpe.adapters.short_alpha import ...`。这违反目标文档 §9"应用层不得直接导入某个 Business Pack 的数据类型或 adapter"。**这是 P0 的核心工作项。**

**技术方案**：`run_spec/2.0` 用具名输入列表取代固定字段。

```yaml
schema_version: run_spec/2.0
context:
  run_id: demo_stock_target
  decision_at: 2026-09-03T15:00:00+08:00
  known_at_cutoff: 2026-09-03T09:30:00+08:00
  decision_level: STOCK_TARGET
  seed: 20260903
valid_from: 2026-09-04
policy:
  path: policy.yaml
  sha256: "..."
decision_component:
  plugin_id: fpe.decision.stock_target
  plugin_version: 1.0.0
inputs:
  - name: alpha
    kind: ALPHA_SNAPSHOT
    provider: fpe.providers.alpha.parquet_long
    path: input/alpha_snapshots/
    sha256: "..."
  - name: portfolio_state
    kind: PORTFOLIO_STATE
    provider: fpe.providers.portfolio.parquet
    path: input/portfolio_state.parquet
    sha256: "..."
  # risk_model / cost_model / restrictions / strategy_releases / market_state
```

要点：

- `kind` 是内核已知的输入种类枚举，`provider` 是可插拔的解析实现，`path` + `sha256` 是钉死的内容。内核校验 `kind`，Provider 负责解析，Pack 通过 `name` 取用。三者解耦。
- **`run_spec/1.0` 保持只读兼容**：加载器识别 1.0 后，在内存中翻译成 2.0 的具名输入形状（`short_alpha_run_bundle` → `{name: strategy_returns, kind: STRATEGY_RETURNS, provider: fpe.providers.strategy.short_alpha_bundle}` 等），后续流程只有 2.0 一条路径。翻译层是纯函数，单独测试。
- `resolved_run_spec.yaml` 一律以 2.0 写出，因此 replay 只需支持 2.0。旧 Bundle 的 `resolved_run_spec.yaml` 是 1.0，由 `bundle_layout_version` 区分处理。

**风险**：这是唯一会触及现有 replay 语义的改动。缓解手段是 `resolved_run_spec` 的写出格式变更会改变 `request/` 下的文件哈希，但**不改变 `decision_sha256`**（决策哈希只覆盖权威目标，见 W-X-6）。需要一个显式的迁移测试：用 0.1.0 产生的 Bundle，在新代码下 replay 通过。

**验收**：1.0 与翻译后的 2.0 产生相同 `decision_sha256`；现有 8 个测试不修改即通过；应用层不再 import 任何 `fpe.adapters.*`，由静态测试守护。

### W-P0-6 应用层拆分

**现状**：`application/facade.py` 316 行，一个类里装着 validate、optimize、replay、输入准备、发布、候选构造。

**技术方案**：

```text
application/
  orchestrator.py   运行编排：校验 -> 求解 -> 降级阶梯 -> 独立审计 -> 归因 -> 发布
  run_spec.py       RunSpec 加载、1.0 翻译、解析与归一化
  replay.py         Bundle 完整性校验、derived 重算比对、决策哈希比对
  compare.py        多个 Release 或基线之间的比较（W-P3-13 的载体）
  facade.py         对外稳定 API，只做参数适配与错误映射，不含业务逻辑
```

`PortfolioEngine` 保持为对外唯一入口，方法签名不变，内部委托给 orchestrator。`RunResult` 保持不变。

发布逻辑从 facade 的静态方法中抽出，`_publish` 里那段"按名字逐个复制 SAA bundle 文件"的代码由 Provider 声明的 `snapshot_files()` 取代——每个 Provider 自己声明需要快照哪些文件，编排层不认识具体文件名。

**验收**：`facade.py` 不含任何 `sha256`、`write_yaml`、`Path` 拼接逻辑；orchestrator 有独立单元测试。

### W-P0-7 Provider 抽象

**技术方案**：`src/fpe/providers/` 下按输入种类分子包，统一协议：

```python
class InputProvider(Protocol):
    provider_id: str
    provider_version: str
    kind: InputKind

    def header(self, ref: InputRef) -> SnapshotHeader: ...
    def load(self, ref: InputRef, context: RunContext) -> Any: ...
    def snapshot_files(self, ref: InputRef) -> tuple[Path, ...]: ...
```

`header()` 与 `load()` 分离，使编排层可以先做全部时点与哈希校验（W-X-1），全部通过后再加载重数据。当前实现是边加载边校验，一旦有多个大快照，失败成本高且诊断不完整。

Provider 版本进入 `component_lock`，Provider 变更即视为组件变更。

**验收**：新增一个输入种类不需要修改 orchestrator。

### W-P0-8 adapters 重组

**技术方案**：`adapters/` 收敛为对外系统的边界，不再承担输入解析：

```text
adapters/
  short_alpha/{profile_writer.py,run_bundle_reader.py,role_evidence.py}
  execution/     (P4) SAA 可行性投影与 ExecutionBundle 读写
  storage/       (O 系列) 本地/对象存储 RunStore 实现
```

`build_short_alpha_profile` 属于输出适配，保留；`load_strategy_dataset` 的解析部分迁往 `providers/strategy/`，SAA 特有的目录约定留在 `adapters/short_alpha/run_bundle_reader.py`。

### W-P0-9 迁移与兼容验收

**技术方案**：一个专门的迁移测试模块 `tests/test_migration_0_1_0.py`：

1. 将 0.1.0 产生的完整 Bundle 作为二进制 fixture 提交入库（体积小，可接受）；
2. 断言新代码 replay 该 Bundle 通过；
3. 断言用 1.0 RunSpec 重新 optimize 得到与 fixture 相同的 `decision_sha256`；
4. 断言 SAA profile 输出逐字段相同。

这个测试是 P0 的护栏，在 P0 全部工作项完成前不允许修改其断言。

## 4. P1 策略发布与 Alpha 契约技术方案

P1 把"策略"从"一列历史 PnL"升级为"带批准边界的、能产出多期限股票预测的版本化组件"。这是 P3 的前置。

### W-P1-1 StrategyRelease 契约

**现状**：`role_evidence.yaml` 承担了部分职责（`eligibility_state`、`logic_status`、`empirical_status`、`qualified_functions`、`implementation_form`、`limits.max_role_budget`），但没有模型哈希、允许参数范围、退化条件和 kill 条件。

**技术方案**：`StrategyRelease` 由 SAA/治理系统签发，FPE 只校验消费。

```yaml
schema_version: strategy_release/1.0
source_id: saa.governance
source_version: "2026.09.1"
as_of: 2026-09-03T00:00:00+08:00
known_at: 2026-09-03T02:00:00+08:00
valid_until: 2026-10-03T00:00:00+08:00
releases:
  - strategy_id: alpha_a
    strategy_version: v3
    model_sha256: "..."               # 冻结的模型/参数哈希
    approval_state: ACTIVE            # DRAFT/RESEARCH_VALIDATED/SHADOW/PAPER/ACTIVE/SUSPENDED/RETIRED
    approved_at: 2026-08-20T00:00:00+08:00
    approved_horizons: [1D, 5D, 20D]
    qualified_functions: [RETURN]
    implementation_form: STANDALONE
    approved_bounds:                  # FPE 只能在此范围内调节
      max_portfolio_weight: 0.10
      max_gross_capacity_cny: 50000000
      max_adv_fraction: 0.05
      min_applicability: 0.0
      max_applicability: 1.0
    degradation_conditions:           # 触发后强制降权
      - metric: rolling_60d_ir
        operator: lt
        threshold: 0.0
        action: REDUCE
    kill_conditions:                  # 触发后强制归零
      - metric: rolling_20d_drawdown
        operator: lt
        threshold: -0.15
        action: ZERO
    evidence_refs: [evidence_id_1, ...]
```

FPE 的校验职责：`approval_state` 必须在 Policy 允许集合内；`known_at` 与 `valid_until` 按 W-X-1 判定；`model_sha256` 与 Alpha 快照声明的模型版本必须一致（防止用旧批准跑新模型）；`approved_bounds` 是硬上界，任何适用性计算结果都要钳制在内。

**关键规则**（ADR-0002 §4）：`degradation_conditions` 与 `kill_conditions` 由 FPE 在运行时评估并**降低**使用强度，但 FPE 永远不能**提升** `approval_state`，也不能把 `ZERO` 的策略恢复为可用。恢复只能由 SAA 重新签发 Release。这条要有专门测试。

**验收**：`approval_state: SUSPENDED` 的策略在任何情况下权重为 0；FPE 输出的任何策略强度不超过 `approved_bounds`。

### W-P1-2 AlphaSnapshot 契约

**技术方案**：Parquet 长表，一行一个 (策略, 股票, 期限)。

| 字段 | 类型 | 说明 |
|---|---|---|
| `strategy_id`, `strategy_version` | str | 与 StrategyRelease 对应 |
| `model_sha256` | str | 与 Release 交叉校验 |
| `symbol` | str | 统一证券标识 |
| `horizon` | str | `1D`/`5D`/`20D`，枚举 |
| `expected_return` | float64 | **该期限内的累计预期收益**，非年化，单位为小数 |
| `forecast_std` | float64 | 同期限的预测标准差 |
| `confidence` | float64 | [0,1] 已校准置信度 |
| `decay_half_life_days` | float64 | Alpha 半衰期 |
| `max_position_weight` | float64 | 该策略对该股票的仓位上限 |
| `max_adv_fraction` | float64 | ADV 参与率上限 |
| `as_of`, `known_at` | timestamp[tz] | 行级时点 |
| `valid_until` | timestamp[tz] | 行级有效期 |
| `raw_score` | float64 | 可选，原始模型分数，仅审计用 |

**单位纪律**是本项最重要的部分。`expected_return` 必须是"该 horizon 内的累计收益"这一个约定，加载器强制校验：数量级检查（`|expected_return|` 超过 Policy 阈值报 `BLOCK`）、单位声明字段必须存在且匹配。`raw_score` 明确标注为不可用于优化，任何 Pack 读取 `raw_score` 参与目标函数构建，由静态测试禁止。

**验收**：把 `expected_return` 误填为百分数（放大 100 倍）的快照被数量级检查拦截。

### W-P1-3 Alpha Provider SPI 与参考实现

**技术方案**：`providers/alpha/` 下实现 `parquet_long` 参考 Provider，负责：读取分区 Parquet、行级时点过滤、股票池对齐、与 `StrategyRelease` 交叉校验、缺失处理。

股票池对齐是易错点：不同策略覆盖的股票集合不同，缺失不等于预测为零。方案是显式三态——`预测存在`、`预测缺失（该策略不覆盖）`、`预测被屏蔽（不可交易）`，缺失的策略在合成时**不参与该股票的权重归一**，而不是按 0 计入分母拉低复合 Alpha。

**验收**：策略 A 覆盖 500 只、策略 B 覆盖 300 只时，仅 B 覆盖的股票其复合 Alpha 等于 B 的贡献，不被 A 的缺失稀释。

### W-P1-4 多期限归一与衰减

**技术方案**：优化在单一决策期限 `H`（Policy 声明，如 5 个交易日）上进行，各期限预测按衰减模型折算到 `H`。

设半衰期 `h`，衰减率 `λ = ln2 / h`。期限 `T` 的累计预期收益 `a_T` 对应的瞬时率近似为：

```
r = a_T * λ / (1 - exp(-λ * T))
a_H = r * (1 - exp(-λ * H)) / λ = a_T * (1 - exp(-λ*H)) / (1 - exp(-λ*T))
```

多期限同时存在时按精度加权合并（逆方差加权）：

```
a_H[k,i] = Σ_T w[T] * a_H[k,i,T] / Σ_T w[T],   w[T] = 1 / forecast_var_H[k,i,T]
```

方差同样折算：`var_H = var_T * ((1 - exp(-λH)) / (1 - exp(-λT)))^2`。

**明确的近似假设**（必须写入文档与产物）：该折算假设 Alpha 在期限内按指数衰减且各期限预测同源。如果策略的不同期限预测来自不同模型，逆方差加权会低估相关性，此时 Policy 应声明 `horizon_merge: SELECT_NEAREST` 只取最接近 `H` 的期限。默认采用保守的 `SELECT_NEAREST`，逆方差加权需显式开启。

**验收**：单期限输入时归一化为恒等变换；`H = T` 时 `a_H = a_T`。

### W-P1-5 离线 Alpha 校准

**技术方案**：校准是离线产物，不在运行时拟合。产出 `CalibrationSnapshot`：

```
calibrated_alpha = a + b * raw_alpha    (按策略、按期限、可按状态分层)
```

用历史预测与实现收益做等张回归或分段线性回归，产出 `a`、`b`、拟合区间与外推标志。运行时只做查表与线性变换，超出拟合区间的输入打 `COST_MODEL_EXTRAPOLATED` 同类的 `ALPHA_EXTRAPOLATED` 诊断并按 Policy 收缩。

置信度 `confidence` 同样离线校准：用预测分位数覆盖率检验（PIT）确认 `forecast_std` 是否可信，不可信时对 `forecast_std` 施加膨胀因子。

**验收**：校准产物版本化并进入 `component_lock`；未校准的原始分数无法进入优化路径。

### W-P1-6 容量与 ADV 贯通 / W-P1-7 role_evidence 迁移

W-P1-6：`max_position_weight`、`max_adv_fraction`、`max_gross_capacity_cny` 从 Alpha 与 Release 两处汇入，取**最小值**作为生效上限，来源写入约束审计产物（哪一条限制生效、来自谁）。

W-P1-7：写一个一次性适配器，把现有 `role_evidence.yaml` 提升为最小可用的 `StrategyRelease`（`approval_state` 由 `eligibility_state` + 双证据状态映射，`approved_bounds.max_portfolio_weight` 取自 `limits.max_role_budget`），使 `STRATEGY_BUDGET` 路径可以先切到新契约，避免长期双轨。

## 5. P2 市场状态与适用性技术方案

### W-P2-1 / W-P2-2 市场状态契约与计算

**技术方案**：严格限制为六个连续指标（ADR-0002 §4 明确禁止大量人工 regime 分支）：

| 指标 | 计算口径 | 归一化 |
|---|---|---|
| `trend_strength` | 指数超额动量 / 波动 | 滚动 z-score，clip 到 [-3, 3] |
| `volatility` | 已实现波动率（EWMA） | 相对滚动分位数 |
| `liquidity` | 全市场成交额 / ADV 中位数 | 相对滚动分位数 |
| `correlation` | 成分股平均两两相关或首特征值占比 | [0, 1] |
| `breadth` | 上涨家数占比 / 新高新低差 | [0, 1] |
| `crowding` | 策略持仓重合度、拥挤因子暴露 | 相对滚动分位数 |

每个指标必须输出**不确定性**（估计标准误或有效样本数）。目标文档 §4.3：无法识别主要驱动时，正确动作是收缩预测或减少风险，而不是强制选择一个状态。因此契约里没有"当前 regime = X"这样的硬字段，只有连续值 + 不确定性；可选的 3–5 个状态概率仅用于解释，禁止作为业务分支条件（由代码评审与静态检查约束）。

所有指标严格按 `known_at_cutoff` 之前的数据计算，计算窗口写入产物。

**验收**：指标计算是纯函数且有黄金值测试；任何一个指标缺失或不确定性超阈，运行进入"收缩风险"而不是使用默认值。

### W-P2-3 策略适用性模型

**技术方案**：适用性输出一个 [0,1] 连续标量 + 一个离散标签，标量用于缩放，标签用于解释与审计。

```
applicability[k] = clip(
    base_evidence[k]                    # 来自 StrategyRelease 的批准证据强度
    * regime_match[k]                   # 当前状态与该策略历史有效区间的匹配度
    * live_calibration[k]               # 近期实盘/Paper 校准比
    * (1 - degradation[k])              # 退化程度
    * capacity_factor[k]                # 拥挤与容量折减
    * (1 - model_uncertainty[k]),
    release.approved_bounds.min_applicability,
    release.approved_bounds.max_applicability,
)
```

标签映射：`>= full_threshold` → `FULL`；`> 0` → `REDUCED`；`== 0` → `ZERO`；任一输入因子的证据样本量低于阈值 → `INSUFFICIENT_EVIDENCE`（此时标量取 Policy 声明的保守值，通常显著小于 1，而不是取 1）。

**关键设计约束**：乘积形式保证任一因子恶化都能单独把强度拉下来，且天然落在 [0,1]，不会出现某个因子"补偿"另一个因子的情况。`regime_match` 的计算必须来自 StrategyRelease 声明的适用条件，不是 FPE 自己拟合出来的——FPE 不做策略再准入（ADR-0002 §4）。

**验收**：`INSUFFICIENT_EVIDENCE` 时组合风险不高于全 `FULL` 时；任何输入因子恶化都不会使适用性上升（单调性属性测试）。

### W-P2-4 / W-P2-5 reason code 与边界钳制

W-P2-4：每次强度调整产生带证据引用的诊断，`derived/strategy_applicability.parquet` 逐策略记录六个因子的取值、标签、生效钳制与 reason code。要求：读该文件能完整复现最终标量。

W-P2-5：钳制在 `approved_bounds` 内，且**钳制方向单向**——FPE 可以把 1.0 降到 0.3，不能把 Release 声明的 `max_applicability: 0.5` 提到 0.8。越界尝试记为 `BLOCK` 级诊断，视为实现缺陷而非正常降级。

## 6. P3 STOCK_TARGET MVP 技术方案

P3 是目标主线。本节给出的是第一版凸问题，不含多周期与成交概率。

### W-P3-1 PortfolioState 契约

**技术方案**：

```
account: {nav, cash, currency, as_of, known_at}
holdings:  symbol, quantity, sellable_quantity, avg_cost, last_price, market_value, weight
pending:   order_id, symbol, side, quantity, filled_quantity, remaining_quantity,
           order_type, submitted_at, status
```

**未成交订单必须进入状态**（目标文档 §5.3），否则会在订单尚未成交时重复产生同向交易。定义有效持仓：

```
effective_weight[i] = (holding_qty[i] + pending_net_qty[i]) * px[i] / NAV
pending_net_qty[i]  = Σ(买单剩余) - Σ(卖单剩余)
```

优化中的 `current` 一律使用 `effective_weight`。同时保留 `actual_weight` 用于四层对账（P4）。

`sellable_quantity` 与 `quantity` 的差额即 T+1 冻结部分，直接进入卖出方向约束。

**验收**：存在未成交买单时，优化不产生同向增量交易（专项测试）。

### W-P3-2 RiskModelSnapshot 与因子风险结构

**技术方案**：`Σ = B F Bᵀ + D`。B 为 n×m 暴露矩阵，F 为 m×m 因子协方差，D 为特异方差对角阵。

存储：`risk_model/{exposures.parquet, factor_cov.parquet, specific_risk.parquet, meta.json}`。

**建模时不显式构造 n×n 的 Σ**（n 可达数千，稠密矩阵既慢又数值不稳）。CVXPY 中用因子形式：

```python
f = B.T @ x  # m 维因子暴露
risk = cp.quad_form(f, F_psd) + cp.sum(cp.multiply(d, cp.square(x)))
```

`F` 在加载时做最近 PSD 投影（复用现有 `_nearest_psd` 的特征值裁剪思路），投影前后的最小特征值与 Frobenius 偏差写入数据质量审计。

**缺失处理**：目标文档 §5.4 明确"缺失或过期风险模型不得静默退化为零风险"。方案是三档：覆盖率 ≥ 高阈值 → 正常；中间 → 未覆盖股票赋予**保守**特异风险（同行业分位数上界）并打 `RISK_MODEL_COVERAGE_LOW` 诊断；低于低阈值 → `BLOCK`，进入降级阶梯。绝不允许未覆盖股票的风险按 0 处理。

**验收**：删除风险模型中部分股票，未覆盖股票的权重不高于覆盖时；风险模型整体过期时运行降级而非按零风险求解。

### W-P3-3 CostModelSnapshot 与成本函数

**技术方案**：第一版可解释成本，分三段：

```
cost(u) = Σ_i [ (commission + spread_i/2) * |u_i| * NAV        # 线性：佣金与价差
              + tax_i * max(-u_i, 0) * NAV                      # 单边税费（卖出印花税）
              + η_i * σ_i * (|u_i| * NAV / ADV_i)^p * |u_i| * NAV ]  # 冲击
```

`p = 1`（二次冲击，纯 QP）为默认；`p = 0.5`（3/2 次幂律冲击）作为 Policy 可选项，`cp.power(cp.abs(u), 1.5)` 在 CVXPY 中仍是凸的，但需要 SOCP 求解器。

买卖不对称（卖出有税、融券有成本）必须通过拆分变量表达：`u = u⁺ - u⁻`，`u⁺, u⁻ ≥ 0`。注意在凸问题中 `u⁺` 与 `u⁻` 不会同时为正（因为都带正成本），无需整数约束。

**外推保护**：`ADV_i` 极小或缺失的股票，成本函数会给出无意义的巨大或极小值。方案是 ADV 下限截断 + 参与率硬约束双保险，并对被截断的股票打 `COST_MODEL_EXTRAPOLATED` 诊断。

**验收**：成本参数整体上调，总换手不增加（属性测试 W-T-3）；买卖不对称在结果中可观测。

### W-P3-4 TradingRestrictions 契约

**技术方案**：

```
per_symbol:  symbol, no_buy, no_sell, halted, limit_up, limit_down,
             borrow_available_qty, max_position_weight
per_sector:  sector, min_weight, max_weight
account:     max_gross, max_net, max_leverage, min_cash, max_turnover,
             max_beta_deviation, style_bounds
approval:    max_total_active_allocation, requires_human_approval
```

映射到约束（`c` 为有效持仓）：

| 限制 | 约束 |
|---|---|
| 停牌 / 涨跌停无法成交 | `u_i = 0` |
| 禁买 | `u_i ≤ 0` |
| 禁卖 / T+1 冻结 | `u_i ≥ -(sellable_qty_i * px_i / NAV)` |
| 涨停（只能卖） | `u_i ≤ 0` |
| 跌停（只能买） | `u_i ≥ 0` |
| 融券可用 | `x_i ≥ -borrow_available_i * px_i / NAV` |

最小交易金额与手数**不在此处处理**——它们是非凸的整数约束，按 ADR-0001 §2 属于 SAA 的确定性可行性投影阶段。FPE 只在成本模型中体现其影响，并在建议交易中标注低于最小单位的项。

**验收**：停牌股票的建议交易恒为 0；涨停股票不出现买入建议。

### W-P3-5 复合 Alpha 合成器

**技术方案**：

```
composite_alpha[i] = Σ_k applicability[k] * confidence[k,i] * calibrated_alpha_H[k,i]
```

配套的复合不确定性（供 uncertainty penalty 使用）：

```
composite_var[i] = Σ_k (applicability[k] * confidence[k,i])² * forecast_var_H[k,i]
                 + 2 Σ_{k<l} ρ_kl * (...) * (...)      # ρ_kl 可选，默认 0
```

默认假设策略间预测误差独立（`ρ_kl = 0`）。这是乐观假设，会低估不确定性，因此默认对 `composite_var` 施加 Policy 声明的膨胀因子；当策略重合度（来自 W-P2-2 的 `crowding`）高时膨胀因子随之提高。这个近似及其保守化处理必须写入产物说明。

产物：`derived/composite_alpha.parquet`，逐股票逐策略保留分解项，供 W-X-8 归因直接使用。

**验收**：单策略时合成为恒等；某策略适用性归零时其贡献完全消失且不影响其他策略的相对权重。

### W-P3-6 CVXPY 建模层与求解器栈

**技术方案**：新增依赖 `cvxpy`、`osqp`、`clarabel`、`highspy`。SciPy SLSQP 保留给 `STRATEGY_BUDGET`。

```
QP（二次冲击 + 二次风险 + 二次不确定性惩罚）      -> OSQP
SOCP（3/2 次幂冲击或 sqrt 形式不确定性惩罚）      -> Clarabel
LP/QP 备选与交叉验证                              -> HiGHS
```

**求解器抽象**：`packs/stock_target_v1/solver.py` 提供 `solve(problem, policy) -> SolveOutcome`，屏蔽后端差异，统一返回状态、目标值、原始/对偶解、残差、迭代数。Policy 声明后端与全部数值参数，参数进入 `component_lock`。

**确定性配置**（承接 W-X-6）：`adaptive_rho=False`、固定 `max_iter`/`eps_abs`/`eps_rel`、固定 BLAS 线程数、`verbose=False`。允许配置交叉验证模式：同一问题用两个后端求解，目标值差异超阈时打诊断——用于上线初期建立信心，稳定后关闭。

**验收**：同一问题在 OSQP 与 Clarabel 下目标值相对差异小于阈值；求解器版本升级时 `component_lock` 变化可被检测。

### W-P3-7 stock_target_v1 Pack

**技术方案**：完整问题（`x` 目标权重，`u = x - c` 交易，`u = u⁺ - u⁻`）：

```
maximize   aᵀx
         - (γ/2) * (fᵀ F f + Σ d_i x_i²)          f = Bᵀx
         - cost(u⁺, u⁻)
         - κ * Σ_i composite_var[i] * x_i²         不确定性惩罚（QP 形式）
         - τ * Σ_i (u⁺_i + u⁻_i)                   换手惩罚

subject to
  Σ x_i + cash = 1,  cash ≥ min_cash
  Σ |x_i| ≤ max_gross
  l_i ≤ x_i ≤ min(u_i, max_position_weight_i, alpha_capacity_i)
  sector_min ≤ S x ≤ sector_max
  |βᵀx - β_target| ≤ β_tol
  |style_j ᵀ x| ≤ style_bound_j
  Σ (u⁺_i + u⁻_i) ≤ max_turnover
  (u⁺_i + u⁻_i) * NAV ≤ participation_rate * ADV_i
  交易方向与可交易性约束（见 W-P3-4）
  u⁺, u⁻ ≥ 0,  x = c + u⁺ - u⁻
```

不确定性惩罚采用 QP 形式（`Σ var_i x_i²`）为默认，可选 SOC 形式（`κ * ||diag(σ) x||₂`）。两者经济含义不同：前者惩罚方差，后者惩罚标准差（更接近稳健优化中的置信区间收缩），Policy 二选一。

**策略预算的位置**（ADR-0002 §3 的关键约束）：若 Policy 启用策略预算作为先验，它只能以三种形式之一出现，且必须显式声明是哪一种：

1. Alpha 缩放先验：`a[i] ← a[i] * Σ_k budget[k] * attribution[k,i]`；
2. 策略风险贡献上限：`风险归因到策略 k 的份额 ≤ budget[k] * slack`（软约束或惩罚项）；
3. 容量边界：`Σ_i |x_i| * attribution[k,i] ≤ budget[k] * capacity_multiplier`。

**绝不允许**表达为"策略 k 的资金份额精确等于 budget[k]"的等式约束——那会构成第二套权威组合，违反 ADR-0001 §1。编译期校验拒绝等式形式。

**验收**：全部硬约束在独立审计器下通过；策略预算以等式形式声明时 Policy 编译失败。

### W-P3-8 股票模式独立约束审计器

**技术方案**：W-X-4 框架的股票模式实现。审计器从 `output/stock_targets.parquet` 与 `input/` 原始快照重新计算每一条约束，包括：权重和、gross/net、单票上下界、行业、Beta、风格、换手、ADV 参与率、可交易性方向、融券可用量、现金下限、策略容量。

审计器**自己重新解析** restrictions.yaml 和 risk model，不复用 Pack 的加载结果。对每条约束输出 `limit / actual / slack / binding / violated`。

数值容差从 Policy 读取，且**审计容差必须严于求解器容差**（否则求解器的收敛误差会被审计当成违规，或反之）。编译期校验 `audit_tolerance > solver.eps_abs` 的关系。

**验收**：篡改 `stock_targets.parquet` 中任一权重使某约束越界，审计器捕获并给出具体约束名与数值。

### W-P3-9 / W-P3-10 输出契约与订单净额

W-P3-9：

```
stock_targets.parquet:    symbol, target_weight, target_quantity, target_value,
                          current_weight, effective_weight, reason_code
suggested_trades.parquet: symbol, side, delta_weight, delta_quantity, delta_value,
                          participation_rate, est_cost_bps, below_min_lot, reason_code
```

`target_quantity` 由目标权重与 NAV、最新价换算，标注为**指示性**——最终手数舍入归 SAA。`below_min_lot` 标志低于最小交易单位的项，供 SAA 投影阶段直接丢弃。

W-P3-10：建议交易必须相对 `effective_weight`（含未成交订单）计算。当已有未成交订单与新目标方向相反时，输出**撤单建议**而非反向新单：

```
if pending_net[i] 与 (target[i] - actual[i]) 反向:
    suggest CANCEL pending orders for i, then trade to target
```

撤单建议作为独立字段输出，SAA 决定是否执行。

**验收**：反向未成交订单场景产生撤单建议而非对冲单。

### W-P3-11 ~ W-P3-14

**W-P3-11 股票模式降级阶梯**：实例化 W-X-3，典型阶梯为 `PRIMARY → TIGHTEN(γ×2, turnover×0.5) → HOLD_CURRENT(minimize ||x - c||²) → DERISK_ONLY(u 只允许降低 gross 与风险暴露) → CASH`。`DERISK_ONLY` 的形式化：`|x_i| ≤ |c_i|` 且 `sign(x_i) = sign(c_i)`，保证只减不增。

**W-P3-12 归因分解**：目标函数逐项分解 + 约束对偶变量 + Alpha 归因到策略（复用 `derived/composite_alpha.parquet`）+ 风险归因到因子（`f_j² * F_jj / total_risk`）+ 换手归因（新 Alpha / 持仓漂移 / 约束变化各自贡献多少交易）。换手归因用反事实法：固定其他输入只变一项，重解，差额即该项贡献。这会带来数倍求解开销，因此默认关闭，按需开启。

**W-P3-13 基线比较器**：`application/compare.py` 在同一输入下额外求解等权、保持当前持仓、策略预算三个基线，输出预期收益、预测风险、成本、换手的对比表。这是 P3 验收的核心证据，也是长期回归监控的基础。基线求解不发布 Release，只写入 `audit/` 供审阅。

**W-P3-14 STOCK_TARGET Policy schema**：`portfolio_policy/2.0`，含决策期限 `H`、`risk_aversion` γ、`uncertainty_penalty` κ、`turnover_penalty` τ、成本模型选择、约束集、降级阶梯、求解器配置、精度与容差。编译器复用 W-P0-4 的公共段处理。

## 7. P4 Shadow/Paper 闭环技术方案

### W-P4-1 / W-P4-2 ExecutionBundle 与事件模型

**技术方案**：独立的不可变 Bundle，引用原 Release，**绝不写回原 Run Bundle 目录**（目标文档 §5.7）。

```text
execution_bundles/<bundle_id>/
  manifest.json
  release_ref.json            # portfolio_release_id, decision_sha256, 审批记录引用
  events.parquet
  positions/{feasible,filled,actual}.parquet
  reconciliation/{target_vs_feasible,feasible_vs_filled,filled_vs_actual}.parquet
```

事件模型为仅追加流：`SUBMITTED / ACCEPTED / REJECTED / PARTIALLY_FILLED / FILLED / CANCELLED / EXPIRED`，字段含 `event_id, order_id, symbol, side, quantity, price, timestamp, reason_code`。状态由事件重放推导，不单独存储可变状态——这样任何时点的持仓都可从事件流重算并校验。

### W-P4-3 四层对账器

**技术方案**：ADR-0001 §5 的 `target / feasible / filled / actual` 四层，逐层差异带稳定 reason code。

| 层间 | 典型 reason code |
|---|---|
| target → feasible | `HALTED`, `LIMIT_LOCKED`, `T1_FROZEN`, `NO_BORROW`, `MIN_LOT_ROUNDED`, `RESTRICTION_ADDED`, `RISK_RECHECK_FAILED` |
| feasible → filled | `PARTIAL_FILL`, `REJECTED`, `CANCELLED`, `EXPIRED`, `PRICE_MOVED` |
| filled → actual | `CORPORATE_ACTION`, `SETTLEMENT_TIMING`, `MANUAL_ADJUSTMENT`, `RECONCILIATION_ERROR` |

**核心不变式**：`feasible` 不得反向覆盖 `target`。对账器只读取四层，产出差异，不修改任何一层。任何一层缺失或无法归因的差异产生 `EXECUTION_DIVERGED` 诊断。

差异汇总（总偏离权重、最大单票偏离、无法归因比例）进入监控指标（W-O-7）。

### W-P4-4 ~ W-P4-6

**W-P4-4 可行性投影接口契约**：定义 FPE 与 SAA 之间的双向契约——FPE 提供 `portfolio_release.json` + `stock_targets.parquet`，SAA 返回 `feasible` 层与 reason code。契约中明确 SAA 的投影目标只能是"最小化对已批准目标的偏离"（ADR-0001 §2），不得包含 Alpha 或预期收益项。这一条以契约字段的形式固化：SAA 返回的投影结果必须附带其目标函数声明，FPE 校验其为允许形式之一。

**W-P4-5 重复下单防护**：三重保护——`effective_weight` 含未成交订单（W-P3-1）、Release 携带 `valid_until` 过期即失效、SAA 侧幂等键 `(portfolio_release_id, symbol, side)`。连续运行测试必须覆盖"上一轮订单未成交时下一轮运行"的场景。

**W-P4-6 滑点采集**：从事件流计算每笔的实现滑点（相对决策时点价格与到达价），按流动性、交易规模、波动率分桶汇总，产出成本模型校准的输入数据集。**只采集不自动更新**——成本模型更新走离线发布（W-P5 与 W-P1-5 同理）。

## 8. P5 受控反馈技术方案

**W-P5-1 Alpha 兑现监控**：滚动比较预测 Alpha 与扣成本实现收益，按策略、按期限、按状态分层，输出兑现率与校准漂移。检验方法：滚动 IC、预测-实现回归斜率、PIT 覆盖率。

**W-P5-2 风险偏差监控**：预测组合波动 vs 实现波动的比值（bias statistic），因子暴露的预测 vs 实现。持续偏离 1 说明风险模型失准，触发诊断。

**W-P5-3 策略退化检测与自动降权**：把 W-P5-1/2 的指标接入 W-P2-3 的 `degradation` 与 `live_calibration` 因子。**边界严格**：自动降权只在 `approved_bounds` 内，且只能降不能升；模型核心参数变更仍走离线新版本发布（ADR-0002 §5）。恢复必须由 SAA 重新签发 StrategyRelease。

**W-P5-4 开关、对比与回放**：所有动态行为由 Policy 开关控制，关闭时系统退回 P3 的静态行为。同一输入在开/关两种模式下都能完整回放，`compare.py` 支持两者对比。这是"动态行为可关闭、可比较、可回放"的验收要求。

**W-P5-5 异常自动收缩**：定义触发条件（数据质量恶化、求解异常率上升、执行偏离超阈、风险偏差超阈），触发后自动进入降级阶梯的 `TIGHTEN` 或 `DERISK_ONLY` 阶段并发出告警。触发本身产生审计记录，事后可复核是否误触发。

## 9. P6 多周期与在线能力

**启动前提**（ADR-0002 §6，不得提前）：P5 完成且有稳定 Paper/真实成交数据，并且有证据表明单期近线决策确实不足。

**W-P6-1 MPC**：预测未来 K 期收益、风险与流动性，优化动作序列 `u_1..u_K`，只执行 `u_1`，下一轮基于真实反馈重新规划。凸形式下仍可用 CVXPY 表达，问题规模乘以 K，需要评估求解时间。

**W-P6-2 成交概率模型**：基于 W-P4-2 的事件流估计给定参与率与价格档位下的成交概率，把"下单量"与"预期成交量"区分开。这会把确定性约束变成机会约束，需要谨慎处理凸性。

**W-P6-3 盘中重规划**：仅在前两项证明价值后考虑，且必须保持版本化、失败关闭、独立审批与可回放四条底线不变。

**明确不做**（目标文档 §13）：运行时搜索策略核心超参数、联合选择策略模型与股票仓位、大量人工 regime 分支、端到端无模型强化学习、毫秒级重优化、为组织边界拆微服务、FPE 内部券商连接。

## 10. 测试体系技术方案

**现状**：8 个测试（`test_kernel_contracts.py` 2 个、`test_engine_end_to_end.py` 6 个），覆盖注册表、内核纯净度、端到端发布与回放、篡改检测、`STOCK_TARGET` fail-closed、CLI、双证据资格、未来证据阻断。质量不错，属于 §11.1 的一个子集。§11.2/11.3/11.4 目前为零。

### W-T-1 契约与 schema 兼容测试

按契约类型建立 fixture 目录，每个契约覆盖：必填字段缺失、类型错误、枚举越界、版本不支持、向后兼容（旧版本仍可读）、未知字段处理策略（严格拒绝 vs 忽略，需明确并测试）。

`schema_version` 的兼容规则要写成表并测试：同 major 版本向后兼容，major 变更必须显式支持或拒绝。

### W-T-2 时点与未来数据测试

对每类输入分别构造：`known_at` 晚于 cutoff、`as_of` 晚于 `decision_at`、`valid_until` 早于 `decision_at`、无时区、行级与文件级时点不一致、历史股票池穿越（用了当时尚未上市或已退市的标的）、数据修订（同一 `as_of` 两个不同 `known_at` 的版本，必须取 cutoff 之前的最新版本）。

数据修订这一条现在完全没有覆盖，而它是回测穿越的高发点。

### W-T-3 优化器属性测试

用 Hypothesis 生成随机但合法的输入，验证目标文档 §11.2 的全部性质：

| 性质 | 断言 |
|---|---|
| 硬约束独立复算 | 独立审计器对任意生成解均通过 |
| 数值健全 | 无 NaN/Inf，权重在界内 |
| Alpha 归零 | `a = 0` 时交易量接近 0（受换手惩罚约束） |
| 成本单调 | 成本参数一致上调，总换手不增加 |
| 不确定性单调 | `forecast_std` 一致上调，预测组合风险不增加 |
| 顺序不变 | 打乱股票与策略顺序，经济结果不变（权重逐股票相等） |
| 适用性单调 | 任一适用性因子下降，该策略贡献不上升 |
| 降级正确 | 不可行输入按声明阶梯降级，绝不静默放宽硬约束 |

其中"顺序不变"需要与 W-X-6 的排序规范配合；"成本单调"与"不确定性单调"在数值上需要合理容差，容差本身要论证而不是凑。

### W-T-4 确定性与回放测试

同一输入连续两次运行哈希一致；跨 Python 补丁版本、跨 BLAS 实现、跨 CPU 架构一致（CI 矩阵）；求解器迭代数变化不影响 `decision_sha256`；Bundle 任一文件篡改被检出；`derived/` 重算比对通过。

### W-T-5 模型验证框架

不是单元测试，是独立的离线验证工具集：walk-forward 分割器、严格样本外评估、参数扰动敏感性、模型版本 A/B、市场状态分层归因、成本与容量压力测试（成本×2、ADV×0.5）、风险模型错误注入、策略重合与 Alpha 冲突构造、Shadow/Paper 增量价值评估。

产出标准化报告，进入 P3/P5 的验收证据。

### W-T-6 篡改、降级与失败关闭测试

每个 `BLOCK` 级诊断都要有一个专门测试证明它确实阻断；每个降级阶段都要有一个专门测试证明它确实被进入且状态正确；`NO_DECISION` 时确认没有任何可执行目标被发布。

## 11. 工程与部署技术方案

**现状**：无 CI（无 `.github/`）、无容器、无对象存储、无运行索引、无调度。`LocalRunStore` 是唯一实现。

### W-O-1 CI 流水线

`.github/workflows/ci.yml`：

```
lint      -> uv run ruff check . && uv run ruff format --check .
typecheck -> uv run pyright
test      -> uv run pytest -q（矩阵：Python 3.11/3.12）
determinism -> 连续两次 optimize，比对 decision_sha256
migration -> 对 0.1.0 fixture Bundle 执行 replay
```

`determinism` 与 `migration` 是本项目区别于普通库的关键 CI 项，应尽早建立（W-O-1 可以在 P0 之前就做，无依赖）。

### W-O-2 依赖锁定与组件锁

`uv.lock` 已存在。补充：`component_lock` 记录 Python、numpy、pandas、scipy、cvxpy 及各求解器的精确版本（当前 `facade.py` 已记录前四项，需扩展）；Worker 镜像固定 BLAS 线程数环境变量；组件锁不一致时 replay 给出明确警告而非静默继续。

### W-O-3 发布规范与产物落地位置（已决策：不做协议化）

**决策（覆盖本节原方案）**：不把 `LocalRunStore` 抽象成 `RunStore` Protocol。原因是这个 Protocol
此前只有一个实现（本地文件系统），却包了一层"可插拔后端"的壳子——那不是抽象，是没有对象换的
超前依赖。业务规范（Run Bundle 里有什么、`manifest.json` 是唯一提交标记）和产物落在哪里（本地哪个
目录）是两件事，之前被耦合进同一个模块，现在拆开：

- **规范（不变，属于业务契约）**：`kernel/artifacts.py` 的 `LocalRunStore`/`RunWriter` 是唯一实现——
  写入 staging 目录，最后 `os.replace()` 原子改名为最终目录；`manifest.json` 存在与否是 Bundle
  完整性的唯一判据。
- **落地位置（是配置，不是代码）**：产物根目录来自 RunSpec 的 `publish_root`，换目录 = 改配置,
  不需要改代码或新增协议层。

真正的对象存储（S3/MinIO）如果未来需要，问题不是"抽象一个 Protocol"，而是对象存储没有原子的
"整个前缀改名"操作，需要一个**不同的**提交策略（先写全部对象，最后写 `manifest.json` 作为提交
标记）——这与本地的 `os.replace()` 策略互不兼容，硬套同一个 Protocol 只会两头不像。因此：只有当
真的要接一个可测试的 S3/MinIO 时，才实现这个不同的策略，并且要对着真实对象存储验证，不再写"本地
文件系统假装对象存储"的参考实现。

### W-O-4 运行索引与审批状态（本地 SQLite，配置驱动）

只存索引与审批状态，产物本身在文件系统（`publish_root`，见上）。**决策**：默认用本地 SQLite 文件
（路径由配置给出），不是"PostgreSQL 的临时替代品"——SQLite 本身就是目标实现，直到并发写入量或
多机部署逼迫换库为止，那时候换的是连接串，不是重新设计。

```sql
runs(run_id PK, decision_level, status, decision_sha256, policy_sha256,
     decision_at, known_at_cutoff, valid_from, bundle_uri, created_at)
releases(portfolio_release_id PK, run_id FK, valid_until, approval_state,
         approved_by, approved_at, superseded_by)
execution_bundles(bundle_id PK, portfolio_release_id FK, bundle_uri, created_at)
```

审批状态机：`PENDING → APPROVED / REJECTED → SUPERSEDED`。FPE 只能写入 `PENDING`，`APPROVED` 只能
由 `approve_release()` 写入——这是 API 级别的隔离，代码里根本没有"Release 自己写自己 APPROVED"的
路径，这是 ADR-0001 §6"优化器不能批准自己的输出"的技术落实。数据库权限层面的隔离（不同角色）是
锦上添花的纵深防御，不是这条规则成立的前提；换成 PostgreSQL 只是为它加一层，不会改变现在已经成立
的保证。

### W-O-5 / W-O-6 Worker 与调度

无状态 Worker 镜像，入口 `fpe run --run-spec <uri>`，一次执行一个 Run，执行完退出。镜像固定，版本进入组件锁。Secrets 通过环境注入，**不进入 Run Bundle**，Bundle 只记录凭据版本标识（目标文档 §10）。

调度器按日/小时/事件触发，触发契约含 `run_spec` 模板与参数（`decision_at`、`known_at_cutoff` 由调度时刻推导）。不引入 Kafka/Flink（§10 明确）。

### W-O-7 生产监控

指标按目标文档 §11.4 落地：Alpha 校准与兑现率、预测/实际风险偏差、预测/实际成本偏差、策略边际贡献与重合、gross/net/beta/行业/风格暴露、换手与 ADV 使用、数据新鲜度、求解成功率、审计失败率、回放失败率、四层偏差及原因分布、拒单/部分成交/过期目标数量。

告警分级：审计失败与回放失败为最高级（意味着系统可信度受损）；数据新鲜度与求解失败为次级（有降级路径）；偏差类指标为观察级。

## 12. 排期与关键路径

### 12.1 依赖关键路径

```
W-O-1 (CI)
  └─> W-P0-1 ─> W-P0-2 ─> W-P0-3
        └─> W-P0-4 ─> W-P0-5 ─> W-P0-6 ─> W-P0-7 ─> W-P0-8 ─> W-P0-9
                                    │
W-X-1 ──────────────────────────────┤
W-X-2 ─> W-X-3 ──────────────────────┤
W-X-4 ─> W-X-5 ──────────────────────┤
W-X-6 ──────────────────────────────┘
                                    ├─> P1 (W-P1-1..7) ─┐
                                    └─> P2 (W-P2-1..5) ─┤
                                                        └─> P3 (W-P3-1..14) ─> P4 ─> P5 ─> P6
```

**W-X-6（确定性与哈希规范）必须在 W-P3-6（CVXPY 接入）之前完成**，否则引入新求解器会立刻破坏 replay，且届时的修复成本远高于现在。这是排期上最容易踩的坑。

**W-X-1、W-X-2 可以与 P0 并行**，两者都是新增模块，不改动现有路径。

### 12.2 建议批次

| 批次 | 内容 | 出口标准 |
|---|---|---|
| 批次 1 | W-O-1, W-X-1, W-X-2, W-X-6 | CI 就绪；时点与诊断内核可用；决策哈希规范落地且 0.1.0 行为不变 |
| 批次 2 | W-P0-1..9 | 内核模式无关；现有 8 个测试 + 迁移测试通过；`decision_sha256` 不变 |
| 批次 3 | W-X-3, W-X-4, W-X-5, W-X-7, W-T-1, W-T-2, W-T-6 | 降级阶梯与独立审计器在 `STRATEGY_BUDGET` 上先跑通并有测试 |
| 批次 4 | W-P1-1..7, W-P2-1..5 | 任意批准策略可经统一接口供给多期限预测；适用性可解释可钳制 |
| 批次 5 | W-P3-1..14, W-X-8, W-T-3, W-T-4 | `STOCK_TARGET` 确定性 replay、全约束审计通过、三基线比较报告 |
| 批次 6 | W-P4-1..6, W-O-3..7, W-T-5 | Paper 连续运行无重复下单与状态漂移，任意差异可回溯 |
| 批次 7 | W-P5-1..5 | 动态行为可关闭、可比较、可回放，异常自动收缩风险 |
| 批次 8 | P6 | 仅在批次 7 数据证明单期决策不足后启动 |

批次 1–3 是"把地基改对"，不产生新的业务能力，但决定后续所有工作的成本。批次 5 是价值拐点。

## 13. 关键风险与待决策点

### 13.1 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| 引入 CVXPY 后跨环境 replay 假失败 | 审计可信度崩塌 | W-X-6 先行；哈希只覆盖量化后的权威目标；CI 跨环境矩阵 |
| P0 重构破坏 0.1.0 行为 | 已交付能力回退 | W-P0-9 迁移 fixture 测试，重构期间断言不可改 |
| 单位错误（Alpha 期限/百分比/年化混用） | 静默产出错误目标 | 契约强制单位声明 + 数量级检查 + 属性测试 |
| 策略间预测误差相关性被忽略 | 系统性低估不确定性 | 默认膨胀因子 + 随拥挤度提高；在产物中显式声明该近似 |
| 风险模型覆盖不足被静默当作零风险 | 未覆盖股票被超配 | 三档覆盖率处理，未覆盖赋保守风险，低覆盖直接 BLOCK |
| 未成交订单未纳入状态 | 重复下单 | `effective_weight` + `valid_until` + SAA 幂等键三重保护 |
| 降级被实现成"偷偷放宽硬约束" | 违反 fail-closed 原则 | 阶梯只能收紧，编译期校验方向；每级独立审计 |
| 策略预算以等式形式进入股票模式 | 违反 ADR-0001 单一权威目标 | 编译期拒绝等式形式，只允许先验/上限/容量三种 |
| 目标结构过度设计导致长期不落地 | 停在文档 | 批次 1–3 严格限定为"不新增业务能力"的地基工作，快速通过 |

### 13.2 待决策点

以下问题需要在对应批次开始前明确，本文给出倾向性建议但不代表已决策：

1. **决策期限 `H` 的取值**。建议 5 个交易日起步，与现有策略的主要预测期限对齐。影响 W-P1-4 与整个 P3。
2. **多期限合并方式**。建议默认 `SELECT_NEAREST`（保守），逆方差加权需显式开启并附相关性论证。
3. **不确定性惩罚形式**。QP 方差形式（快）vs SOC 标准差形式（更贴近稳健优化）。建议先 QP，SOCP 作为对照实验。
4. **冲击成本幂次**。`p=1`（二次）vs `p=0.5`（3/2 次幂律）。建议先二次，待 W-P4-6 有实测滑点后再校准。
5. **`STRATEGY_BUDGET` 的长期去留**。ADR-0002 已定位为治理/基准/降级/兼容。需明确它是否继续接受新特性投入，还是冻结在当前能力。建议冻结功能，只做适配性维护。
6. ~~对象存储与数据库的引入时机~~ **已决策**（见 W-O-3/W-O-4）：不引入对象存储 Protocol；发布规范
   与落地位置解耦，落地位置固定为本地可配置目录；运行索引固定为本地可配置 SQLite。真正的 S3/Postgres
   只有在有真实环境可对照测试时才实现，且到时候是新增一条路径，不是重构现有路径。
7. **归因反事实计算的默认开关**。开启会带来数倍求解开销。建议默认关闭，仅在人工复核时按需开启。
8. **审批流的技术载体**。W-O-4 假设用数据库权限隔离实现"FPE 不能自批"。若治理系统在 SAA 侧，需要明确接口而非在 FPE 内建审批。建议接口化，FPE 只写 `PENDING`。

## 14. 与现有代码的对应关系

便于开工时定位，当前实现中会被本计划触及的位置：

| 现有位置 | 涉及工作项 | 处置 |
|---|---|---|
| `kernel/contracts.py` | W-P0-1 | 拆包，专有类型下沉到 Pack |
| `kernel/policy.py` | W-P0-4 | 保留为 `STRATEGY_BUDGET` 编译器，公共段上移 |
| `kernel/registry.py` | W-P0-3 | 增加 `decision_level` 维度，改模块级单例 |
| `kernel/artifacts.py` | W-X-5, W-O-3 | 保留原子发布机制作为唯一实现；不引入协议抽象，落地位置由配置指定 |
| `kernel/hashing.py` | W-X-6 | 增加量化与规范化序列化 |
| `kernel/errors.py` | W-X-2 | 异常保留，但 `BLOCK` 类失败改为诊断驱动 |
| `application/facade.py` | W-P0-6 | 拆分为 orchestrator/run_spec/replay/compare |
| `application/spec.py` | W-P0-5 | `run_spec/2.0` 具名输入，1.0 翻译层 |
| `adapters/short_alpha.py` | W-P0-7, W-P0-8 | 解析逻辑迁往 `providers/`，输出适配保留 |
| `packs/strategy_budget_v1/model.py` | W-P0-2, W-X-4 | 实现三段 SPI；`_audit` 迁往独立审计器 |
| `packs/strategy_budget_v1/model.py:317` | W-X-3 | 唯一的 `RunStatus.OPTIMAL` 产出点，接入降级阶梯 |
| `tests/` | W-T-1..6 | 现有 8 个测试作为回归基线保留不改 |

## 15. 实施状态（截至批次 8）

批次 1–8 已全部完成并合入 `claude/target-system-architecture-rqgm9b`（8 个提交，193 个测试全部通过，
`ruff` 与 `pyright` 均干净）。逐项状态：

| 批次 | 范围 | 状态 | 备注 |
|---|---|---|---|
| 1 | W-O-1、W-X-1、W-X-2、W-X-6（基础） | 完成 | CI、`SnapshotHeader`/`assert_admissible`、诊断严重度分级、`quantize_float` |
| 2 | W-P0-1..9 | 完成 | 内核与 `STRATEGY_BUDGET`/SAA 解耦；`run_spec/2.0`；迁移测试锚定 0.1.0 冻结产物 |
| 3 | W-X-3、W-X-4、W-X-5（部分）、W-X-7 | 完成 | 降级阶梯执行器、独立审计器、数据质量审计、`audit/` 三件产物 |
| 4 | W-P1-1..7、W-P2-1..5 | 完成 | `StrategyRelease`/`AlphaSnapshot` 契约与参考 Provider；六项市场指标；适用性模型 |
| 5 | W-P3-1..14、W-X-8 | 完成 | `STOCK_TARGET` 端到端可跑（CVXPY/OSQP，long-only MVP）；独立审计器；归因；基线对比 |
| 6 | W-P4-1..6、W-O-2..7 | 完成 | 四层对账、幂等键、滑点；发布规范与落地位置解耦（见 W-O-3/W-O-4），落地位置固定为本地可配置目录/SQLite，本地可完整闭环运行，不依赖 Docker/S3/Postgres |
| 7 | W-P5-1..5 | 完成 | 监控信号为独立可测函数；`dynamic_feedback_enabled` 开关经集成测试证明真实生效 |
| 8 | W-P6-1..3 | 按设计**未激活** | 证据门禁通过测试验证；三个 P6 能力注册但因无真实 Paper 证据而拒绝运行，符合 ADR-0002 §6 |

**本轮未做、需要真实基础设施或真实数据才能继续的部分**（不是遗漏，是本沙箱环境的真实边界；已
按批次 9 的决策把"对象存储/PostgreSQL/Docker"从"必须依赖"降级为"按需才做的可选项"，见下）：

- 真实市场数据源、真实 Paper/生产执行历史、真实 broker 连接——`market_context_v1` 的六个指标、
  `execution/` 的四层对账与滑点计算、P5 的监控信号，全部是在合成/单元测试数据上验证正确的纯函数，
  尚未接入真实数据流；
- P6（多周期/成交概率/盘中重规划）按设计保持未激活，直到有真实 Paper 证据满足 `EvidenceRecord` 门禁；
- 若未来运行量/多机部署确实需要 S3/Postgres/Docker，到时候按 W-O-3/W-O-4 的决策新增一条路径去对着
  真实环境实现和验证——这不再是"当前实现的缺口"，而是一个尚未出现、也不一定会出现的未来需求。

**建议的下一步**（如果继续投入）：
1. 用真实 SAA 集成产出的历史数据替换 `scripts/create_stock_target_demo_inputs.py` 的合成数据，验证
   `STOCK_TARGET` 在真实规模股票池（数百至数千标的）下的求解时间与数值稳定性；
2. 构造大规模、覆盖各种边界/异常情形的合成数据集，在本地跑通并验证问题能被发现（批次 9 起步）；
3. 开始 Shadow/Paper 运行（先用模拟数据验证证据门禁逻辑本身是对的），为 P5 的监控信号积累输入，
   为未来评估 P6 门禁积累证据。

## 16. 批次 9：本地闭环收敛与规模化验证

**背景**：批次 1–8 交付后复盘发现两个问题——(a) `storage/object_store.py` 是一个从未被
`orchestrator`/`engine` 使用、只有自己测试覆盖自己的"可插拔对象存储 Protocol"，实际上是给一个从未
存在过的 S3 环境写的投机代码，且与 `kernel/artifacts.py` 的真实发布路径重复；(b) 工程组件（存储/
索引/容器）与业务规范（发布契约、审批状态机）被混在同一批"W-O"工作项里描述，容易让人误以为业务
规则依赖这些外部基础设施才能成立，实际上业务规则本身与后端选择无关。

**处置**：
- 删除 `storage/object_store.py` 与其测试，`kernel/artifacts.py` 的 `LocalRunStore` 成为唯一、
  已被使用的发布实现；产物落地目录改为纯配置（`publish_root`）。
- `storage/run_index.py` 重新定位为"本地 SQLite 配置项"，不再宣称目标是 PostgreSQL；审批状态机
  （`record_release` 只能写 PENDING、`approve_release` 是唯一到 APPROVED 的路径）本身就是与后端
  无关的业务规则，这条规则现在就成立，不依赖未来换库。
- Docker 保持现状（`Dockerfile` 仍在，未删除），但不作为"能否本地跑通"的前提——README 的本地
  quick-start 从未依赖 Docker，此次复核确认成立。
- 对代码库其余部分做了一次专项扫描（`monitoring/`、`scheduling/`），确认没有第二处"只有一个真实
  实现却包了一层可插拔协议"的模式；`providers/` 的 `InputProvider` 注册表不算同类问题，因为它对应
  的是六种真实不同的数据形状（StrategyRelease/AlphaSnapshot/PortfolioState/RiskModel/CostModel/
  TradingRestrictions），是目标架构明确要求的 Kernel/Pack/Provider 分层（P0），不是给不存在的后端
  留的空协议。

### 16.1 对抗性/规模化数据（对应 W-P3 的"数百至数千标的"目标）

新增 `tests/test_stock_target_adversarial.py`（15 个测试），分两层：

- **纯求解器层**（绕开 provider/parsing 开销，可以把标的数推到 2000）：20/100/500/1000/2000 标的
  的规模测试；近奇异因子协方差；标的被完全锁死（不能买也不能卖）；持仓超过自身上限且不可卖导致的
  真正不可行（断言 fail-closed，不是给错答案）；`participation_cap=0`；极端 Alpha 量级；大规模全零
  Alpha 场景（合法落在 `optimal_inaccurate`，不是 bug）。
- **全引擎层**（真实 RunSpec/`PortfolioEngine`，120 标的）：完整 validate/optimize/audit/replay 链路；
  数值型 PRIMARY 失败（极小 `max_iterations`）经降级阶梯干净地落到 `CASH_FALLBACK`；一个已锁死且
  超过自身上限的持仓在任何降级目标下都无解，无论是否声明降级阶梯都必须 fail-closed（这是数据/策略
  冲突，不是降级阶梯该救的）。

### 16.2 标准参数配置（对应待办第 5 点，仅第一层：固定配置，不做自动重试）

`kernel/solver_tuning.py` 新增 `recommended_max_iterations(num_symbols)`：一张按标的规模分档的
**静态**查表（当前：≤200→20000，≤750→60000，≤2000→150000），供 Policy 编写者在 `policy.yaml` 里
显式写入 `solver.max_iterations`，不是运行时自动决定，更不是失败后重试。`StockTargetSolverPolicy`
的默认值同步从 4000 提高到 20000。

**跑出来的结果，直接回答"合理且固定参数真的不能解决问题"这个问题**：

1. `test_fixed_global_default_is_insufficient_beyond_small_scale` 证实单一全局常量（原 20000）在
   500 标的规模下必然失败（`user_limit`）——这是"要不要分档"这件事本身的证据，不是假设。
2. 按规模分档后，2000 标的以内全部可解（最慢的 2000 标的用例约 24 秒），这部分"固定参数"就够。
3. 但 `tests/test_p6_evidence_simulation.py` 的 65 天模拟运行（见 16.3）中，即使标的数只有 10（远
   在最小档以内），第 60 天仍然在原"≤50→4000"这一档上真实失败——不是规模问题，是特定 Alpha/持仓/
   协方差组合导致的实例级数值难度。这说明**分档表能显著降低失败概率，但不能从结构上保证消除失败**：
   规模只是影响求解难度的一个维度，不是全部。处置方式是把最小档的迭代预算提高到与其他档一致
   （20000），验证后问题消失，并把这次模拟直接留作回归测试，而不是就此改成"失败了就自动加大预算重
   试"——按待办要求，自动化重试留到第一层证明不够用之后再做，目前只做了参数上调这一步,且这一步已经
   解决了目前找到的所有已知失败。

结论：**第一层（固定但按规模分档的标准配置）在目前构造的对抗性场景下是够用的**，包括规模测试和
65 天连续模拟都全部转为 OPTIMAL/OPTIMAL_INACCURATE。是否需要第二层（失败后自动收紧参数重试，仍不
触碰硬约束）留到以后出现"分档表也解决不了"的真实场景再启动,而不是现在预先建。

### 16.3 模拟证据链路（对应待办第 4 点）

新增 `src/fpe/monitoring/evidence_assembly.py`：`assemble_evidence_record()` 从一段真实跑过的
`DailyRunRecord` 序列（而不是手填的数字）推导出 `EvidenceRecord` 的 `evaluation_start`/
`evaluation_end`/`sample_size`，并在交给 P6 门禁之前先做一次数据质量地板检查（`solve_success_rate`
不足、`audit_failure_rate` 超标都直接拒绝组装）——避免"跑够 60 天但大部分是失败"被误当成合格证据。

`tests/test_p6_evidence_simulation.py` 用真实 `PortfolioEngine`（真实 CVXPY 求解、真实审计、真实
replay）跑 60+ 天模拟 Shadow 序列(每天的目标全部按"完全成交"简化为下一天的起始持仓)，证明:

- 10 天历史正确判定证据不足;
- 65 天但每 3 天故意注入失败的历史,在组装阶段就被拒绝(不到门禁那一步),即使天数和样本数都够;
- 65 天全部成功的历史组装出的证据能通过门禁,然后如预期落在 `NotImplementedMode`——通过门禁不等于
  能力已实现。

这验证的是"历史 → 证据 → 门禁"整条链路的逻辑正确性,不是真实证据本身;`EvidenceRecord`/
`single_period_shortfall_summary` 里都显式标注"SIMULATED / not real evidence"。
