# ADR-0003：离线准入裁判（strategy-evaluation）与组合控制面（FPE）边界

- 状态：已接受
- 日期：2026-12-22
- 适用项目：`strategy-evaluation`（SE）、`factor-portfolio-engine`（FPE）、`short-alpha-admission`（SAA）
- 关系：补充 [ADR-0001](0001-portfolio-decision-ownership.md) 与 [ADR-0002](0002-state-aware-stock-decision-control-plane.md)，明确准入职能从 SAA 独立为 `strategy-evaluation` 后的三层唯一权责边界

## 背景

在平台完成四层架构解耦后，离线策略与组合准入职责已从 SAA 独立至 `strategy-evaluation`（含 `check` 与 `portfolio` 两个子命令）。若不对 `strategy-evaluation/portfolio` 与 FPE 的边界做显式约定，容易出现两类失真：

1. 将 FPE 降格为被离线准入脚本内嵌调用的静态数学库，削弱 FPE 的近线状态感知（`StrategyRuntimeContext`）、持仓换手优化（`PortfolioState`）与 `STOCK_TARGET` 主线；
2. `strategy-evaluation portfolio` 产出的 `portfolio_profile_locked.yaml` 与 FPE 产出的 `PortfolioRelease` 并行进入 SAA，破坏 ADR-0001 的“单一权威组合目标”原则。

## 决策

### 1. 三层唯一所有权划分

| 职责 | `strategy-evaluation`（离线准入裁判） | `FPE`（在线/近线权重控制面） | `SAA`（在线执行与事实层） |
| --- | --- | --- | --- |
| 策略因果/过拟合/50w-100w 手数准入 | **拥有**（签发 `StrategyPassport`） | 只读消费（校验哈希与 TTL） | 校验护照状态 |
| 白名单 Preset（≤3）与 `TrialLedger` | **拥有** | 仅允许在白名单内运行 | 仅允许消费已批准档位 |
| 跨策略/个股数值组合优化 | **禁止**（不内置数值优化器） | **唯一拥有**（`STRATEGY_BUDGET` / `STOCK_TARGET`） | 禁止重新优化 |
| 运行时适用性与退化降权 | 不拥有 | **拥有**（单向降权/归零，不得突破准入上限） | 提供 `ExecutionBundle` 反馈 |
| 离线多年度净额组合压力验收 | **拥有**（审计静态配置或 FPE Release） | 提供候选 `PortfolioRelease` | 提供 `live_reference_bundle` |
| 审批、可行性投影、下单与四层对账 | 不拥有 | 禁止自批（`REQUIRES_HUMAN_APPROVAL`） | **拥有** |

### 2. 跨仓零双向导入与单向契约桥接

- `strategy-evaluation` 与 `FPE` 之间严禁互相 `import` 源码，只通过只读契约文件衔接：
  - `strategy-evaluation export-fpe` 将已验签且未过期的 `strategy_passport/1.0` + 缓存 `returns/*.parquet` 编译为 FPE 可消费的 `role_evidence_set/1.0`、`runtime_specs/1.0`、`standalone_strategy_daily_pnl.parquet`（`STRATEGY_BUDGET`）以及 `strategy_release/2.0`（`STOCK_TARGET`）。
  - 导出默认 `approval_state: PAPER`，绝不自动提升为 `ACTIVE`；实盘激活仍归人工治理审批。
- `FPE` 在 `StrategyReleaseEntry` 中支持可选字段 `expires_at`、`approved_presets`、`weights_sha256`：一旦 `expires_at < decision_at`，`StockTargetModel.validate_inputs` 必须 fail-closed（`STALE_INPUT` + `BLOCK`）。

### 3. SAA 单一权威消费规则

- **FPE 动态/定期控制面模式（默认主线）**：SAA 唯一权威输入为经人工审批的 FPE `PortfolioRelease`。若涉及新增策略、切换白名单 Preset 或大改组合结构，可将 FPE 产出的 `portfolio_release.json` 送入 `strategy-eval portfolio --fpe-release` 完成 9 年净额手数复核与 `TrialLedger` 记账，再由人工审批放行。
- **静态基线模式（仅无 FPE 时降级使用）**：SAA 直接消费 `strategy-eval portfolio` 产出的 `portfolio_profile_locked.yaml`。两种模式在单次实盘运行中严格互斥。
