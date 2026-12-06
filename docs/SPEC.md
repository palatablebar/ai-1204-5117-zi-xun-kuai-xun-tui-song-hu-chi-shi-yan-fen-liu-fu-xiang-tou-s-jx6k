# 系统契约与接口规范（SPEC）

## 1. 领域实体与核心不变量

### 1.1 互斥槽位与分桶不变量
- 频道槽位空间为半开整数域 `[0, total_slots)`（默认 `total_slots = 10000`）。
- 每个实验槽位带 `MutexSlotBand` 由半开槽位区间 `[slot_start, slot_end)` 与半开生效时间窗 `[start_ts, end_ts)` 共同定义。
- 零重叠不变量：对任意时刻 `t` 及任意槽位 `s ∈ [0, total_slots)`，最多只存在 1 个处于生效状态的实验槽位带覆盖 `s`。
- 槽位整数守恒不变量：最大余额法分摊满足 `sum(allocated_slots) == free_slots`，且熔断回切快照满足 `allocated_slots == total_slots`。

### 1.2 SQLite WAL 版本控制与持久化表结构
核心状态存储位于 `src/news_ab_sentinel/core/push_wal_store.py`，开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA synchronous=NORMAL`：
- `channel_editions`：保存各资讯频道当前最新版本（`channel_id`, `edition`, `config_hash`, `status`, `active_strategy`, `payload_json`, `reason`, `updated_at`）。
- `edition_history`：按 `(channel_id, edition)` 唯一约束记录全部历史版本，保证版本号单调递增且不可回退篡改。
- `kill_switch_tickets`：持久化熔断止损单（`ticket_id`, `source_edition`, `rollback_edition`, `source_config_hash`, `rollback_config_hash`, `fallback_strategy`, `severity`, `trigger_reason`）。
- `audit_snapshots`：持久化 M7 核验台账，记录零重叠校验结果与槽位守恒结论。

### 1.3 护栏与 CUPED 统计语义
- 负向投诉护栏状态枚举：`HEALTHY` / `WARNING` / `BREACHED` / `CRITICAL_BREACH` / `INSUFFICIENT_EXPOSURE` / `ANOMALOUS_DENOMINATOR`。
- 零曝光（`delivered_count == 0`）绝不折算为 `0.0` 健康率，统一输出 `None` 并归类为 `INSUFFICIENT_EXPOSURE`。
- 综合负向投诉率定义：`0.15 * dismiss_rate + 1.0 * unsubscribe_rate + 2.5 * report_rate`。
- CUPED 调整量：`Y_cuped = Y - theta * (X - mean(X))`，其中 `theta = Cov(Y, X) / Var(X)` 在对照与实验组合样本上按双变量 Welford 递推求得；任意 `covariate_window_end_ts > experiment_start_ts` 或 `covariate_window_end_ts > outcome_window_start_ts` 的样本视为未来特征穿越并被拦截。

### 1.4 多臂相对收益与扩量判定（M8 `arm_lift_estimator`）
- **共享对照单臂对比**：每个实验臂只与唯一对照臂（`control_arm_id`）做两样本对比，绝不以全体处理臂的加权合并均值作为基准，因此各臂流量配比变化不会改变本臂相对收益。
- **禁止跨臂借用 `theta`**：某臂的 `theta` 仅由对照样本与该臂自身样本构建（`theta_arm` 与 `theta_control`）；小样本臂按 `w = n_arm / (n_arm + theta_shrinkage_prior_n)` 向对照侧收缩（`theta = w*theta_arm + (1-w)*theta_control`），只借稳定性、不借其他实验臂的效应。
- **流量配比中性**：必须以同一对照样本集对各臂分别估计；相对收益 `relative_lift = cuped_lift / cuped_control_mean`，不随各臂 slot/weight 变化而漂移。
- **熔断后兜底样本排除**：处于 `ROLLED_BACK` 的兜底期观测不计入原实验，包含三类：兜底臂/兜底策略标记样本、`assigned_edition` 为回切版本（或大于实验版本）的样本、以及结果窗口起点或 `observed_at_ts` 落在 `rollback_ts` 之后的迟到样本。
- **版本/摘要绑定扩量门**：扩量报告须与 M4 护栏报告、M7 当前 WAL 版本的 `(edition, config_hash)` 一致；任一不一致即 `version_or_config_hash_mismatch`，对应臂一律 `SCALE_HOLD`（暂缓扩量），即使点估计显著为正。
- **扩量判定优先级**：`版本/摘要不一致 → SCALE_HOLD` > `样本不足 → SCALE_HOLD` > `护栏 BREACH/CRITICAL → DO_NOT_SCALE` > `非健康护栏 → SCALE_HOLD` > `显著为负 → DO_NOT_SCALE` > `显著为正且相对收益≥阈值 → SCALE_APPROVED` > 其余 `SCALE_HOLD`。

## 2. 模块依赖拓扑（严格 DAG）

```text
M1 reader_bucket_assign
  └── M2 mutex_slot_allocator
        └── M3 campaign_version_ctl ──▶ core.push_wal_store
              ├── M4 complaint_rate_guard
              │     └── M5 cuped_lift_estimator
              ├── M6 kill_switch_executor (依赖 M2, M3, M4, core)
              ├── M8 arm_lift_estimator (依赖 M3, M4, M5 统计语义, core)
              └── M7 push_ab_audit_store (依赖 M3, M4, M5, M6, M8, core)
```

跨模块导入严格限制在各子包公开门面（`__init__.py`、`contracts.py`、`service.py`），禁止跨子包直接导入内部算法引擎文件。

## 3. CLI 子命令契约

入口：`PYTHONPATH=src python3 -m news_ab_sentinel.cli <command>`

| 子命令 | 作用 | 主要参数 |
| --- | --- | --- |
| `demo` | 运行正常窗口端到端分流、护栏、CUPED 与审计流程并输出 JSON | `--db`, `--export`, `--policy` |
| `degraded` | 运行含零曝光、脏帧、高危投诉峰值与未来特征穿越的退化流程并验证自动熔断 | `--db`, `--export`, `--policy` |
| `allocate` | 读取实验提案 JSON，校验零重叠并以乐观锁提交至 SQLite WAL | `--db`, `--input`, `--channel`, `--expected-edition` |
| `evaluate-guardrail` | 评估实时投诉帧流并输出各实验臂护栏状态与 Welford 统计 | `--db`, `--input`, `--channel` |
| `trip-kill-switch` | 评估护栏并在超限或 `--force` 下原子回切默认策略、签发止损单与导出审计 | `--db`, `--input`, `--channel`, `--force`, `--export` |
| `estimate-lift` | 读取多臂观测，按共享对照估计各臂 CUPED 相对收益，输出 `SCALE_APPROVED/SCALE_HOLD/DO_NOT_SCALE` 与排除审计 | `--db`, `--input`, `--channel`, `--export` |

## 4. HTTP 服务接口契约

入口：`PYTHONPATH=src python3 -m news_ab_sentinel.server --host 0.0.0.0 --port 8000`

| 方法 | 路径 | 说明 | 错误状态码 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 探活与 SQLite WAL 日志模式检查 | `200` |
| `GET` | `/routes` | 返回完整路由清单 | `200` |
| `GET` | `/api/channels/{channel_id}/edition` | 查询当前 WAL 生效版本及路由缓存统计 | `200` / `404` |
| `GET` | `/api/channels/{channel_id}/history` | 查询版本历史、止损单与审计台账 | `200` |
| `POST` | `/api/buckets/apportion` | M1 最大余额法或 Logit 稳定权重分摊 | `200` / `400` |
| `POST` | `/api/channels/allocate` | M2+M3 零重叠校验与乐观锁升版提交 | `200` / `400` / `409` |
| `POST` | `/api/channels/route` | M2 携带版本/摘要校验的读者确定性分桶路由 | `200` / `409` |
| `POST` | `/api/guardrails/evaluate` | M4 实时负向投诉护栏评估 | `200` / `400` |
| `POST` | `/api/cuped/estimate` | M5 严格实验前协变量 CUPED 评估 | `200` / `400` |
| `POST` | `/api/cuped/estimate-arms` | M8 多臂相对收益与扩量判定（共享对照、兜底排除、版本门） | `200` / `400` |
| `POST` | `/api/kill-switch/execute` | M6 投诉超限熔断与原子回切默认策略 | `200` / `404` / `409` |
| `POST` | `/api/audit/reconcile` | M7 零重叠与槽位守恒独立复核入库 | `200` / `404` |
