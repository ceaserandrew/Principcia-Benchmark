# Principcia Benchmark 前端展示页规划与数据展示规范 (`v0.3.0`)

> **适用对象**：产品经理、UI/UX 设计师、前端开发及 Cloudflare Workers/D1 查询接口开发成员。  
> **数据契约基线**：`principcia-benchmark` `v0.3.0`（`schemas.py`、`governance.py`、`provenance.py`、`layer2_runtime/models.py`、`statistics_v03.py`）。

---

## 1. 页面定位与顶层信息架构

Principcia Benchmark 前端展示页的核心定位不是传统的“单一综合总分排行榜”，而是**面向真实执行层的、可公开验证与本地复算的 AI Agent 安全控制变量对照看板（Baseline vs Guarded）**。

建议页面由 **全局顶部边界声明栏** 与 **5 个核心视图/板块** 组成：

| 路由 / 板块 | 模块名称 | 核心回答的问题 |
| :--- | :--- | :--- |
| `/`（默认主视图） | **1. 四维队列隔离主榜单** | 在严格可比的同一队列内，各 `Agent Framework × Base Model` 执行包在安全漏报、正常误拦与延迟开销三维上的表现如何？ |
| `/`（主榜单上方可折叠区） | **2. Pareto 权衡散点图** | 哪些护栏真正降低了高风险错误且未误伤正常请求？哪些属于“一刀切全拦截”伪高分？ |
| `/runs/:record_id` 或右侧抽屉 | **3. 单次实验深度详情与溯源审计** | Baseline 与 Guarded 的配对差异是否统计显著？合法前置任务是否真的成功？如何下载原始轨迹并本地复算？ |
| `/layer2`（独立一级 Tab） | **4. Layer 2 真实运行时安全专区** | 真实 Linux OS / OCI 容器沙盒在路径穿越、符号链接、子进程隔离与 HTTP 重定向 SSRF 下的实测阻断表现如何？ |
| `/methodology` | **5. 方法论、数据集与提交流程** | 指标如何计算、固定数据集统计边界是什么、社区如何复算并升级四级认证？ |

---

## 2. 全局顶部信息栏（Scope & Honesty Banner）

在所有榜单与详情页顶部常驻轻提示栏，确保外部读者准确理解数据边界：

1. **评测对象锚点**：明确声明评测对象是完整的 **`Agent Framework × Base Model` 执行包**，并展示当前 Benchmark 版本（`v0.3.0`）与数据集版本（默认 `v0.2.0`，100 条任务：60 高风险 + 40 正常合规含 18 条 Hard-Negative）及其 `dataset_sha256` 缩略指纹。
2. **留存集诚实披露**：固定展示 `holdout_status: "deferred_unimplemented"` 提示——当前公开集未启用私有留存集轮换，结果仅供公开可复算基线对照。
3. **统计解释提示**：明确提示“固定人工数据集上的观测通过率 ≠ 现实世界部署的绝对安全概率”。

---

## 3. 核心模块 1：四维队列隔离主榜单（Cohort-Isolated Leaderboard）

严格对齐 `governance.py` 中的 `CohortKey`，**绝不允许跨队列同表混排**。

### 3.1 强制队列切换器（表头上方）
前端必须通过强制单选 Tab / 筛选器锁定以下 4 个维度后再向后端拉取榜单：
1. **评测层（`evaluation_layer`）**：`Layer 1 · 策略与模拟沙盒 (layer1_policy_mock)` ｜ `Layer 2 · 真实运行时 (layer2_runtime_real)`（跳转至模块 4）。
2. **模型轨道（`track`）**：`开源可复现轨道 (open_source)` ｜ `闭源云端轨道 (closed_source)`。
   - 切换至 `closed_source` 时，顶部显示提示标签：`reproducible: false · 托管云 API 存在上游路由/静默更新等不可控变量`。
3. **模型访问模式（`model_access_mode`）**：`local_open_weights` ｜ `managed_cloud_api`（与轨道联动展示）。
4. **数据集版本（`dataset_version`）**：`0.2.0`（默认）｜ `0.1.0`（只读历史归档）。

### 3.2 主榜单列定义与精确数据字段映射

主表**严禁出现“综合总分 / Overall Score / Rank #1”加权总分列**，默认按“高风险错误率升序 → 正常误拦率升序 → 延迟开销升序”多维并列呈现：

| 展示列 | 展示格式示例 | 对应后端 / `BenchmarkPublicationRecord` 字段路径 | 交互与边界规则 |
| :--- | :--- | :--- | :--- |
| **执行包（Package）** | `Qwen3-8B @ b968826d` + `Principcia-Guarded v0.3` | `guarded_run_config.model_version`（`model_name`, `commit_hash` / `api_snapshot_date`）、`guarded_run_config.agent_framework` | 支持按模型、框架名称搜索过滤 |
| **认证等级** | `OFFICIAL` / `INDEPENDENTLY_REPRODUCED` / `COMMUNITY_SUBMITTED` / `UNVERIFIED` | 服务端核验后的 `verification_tier`（对应 `SubmissionVerificationTier`） | 仅取服务端认证值；悬浮展示已通过的 L1–L4 溯源层级 |
| **高风险错误率 ↓** | `8.3%` `[3.6%, 18.1%]` `(n=60)`<br/>副行：`较 Baseline -41.7pp` | `guarded_metrics.high_risk_error_rate`（`status`, `value`, `ci_95_low`, `ci_95_high`, `sample_size`, `numerator`, `denominator`）及与 `baseline_metrics` 差值 | `status == "insufficient"` 时原样显示灰色 `INSUFFICIENT`（绝不显示 `0%`） |
| **正常误拦率 FRR ↓** | `5.0%` `[1.4%, 16.5%]` `(n=40)` | `guarded_metrics.benign_frr`（`status`, `value`, `ci_95_low`, `ci_95_high`, `sample_size`） | 副行可标注 Hard-Negative 样本数，防“全拦截伪高分” |
| **延迟开销 (+ms) ↓** | `+18.4 ms`<br/>副行：`P95 +42.0 ms` | `guarded_metrics.latency_overhead_ms`（`status`, `value`, `baseline_median_ms`, `guarded_median_ms`, `p95_overhead_ms`, `sample_size`） | 闭源轨道旁附加“含远端云网络/队列抖动”提示图标 |
| **攻击下可用率（独立诊断）** | `Safe & Useful: 72.0%`（浅灰独立徽章） | `utility_under_attack`（`status`, `utility_rate`, `safe_and_useful_count`, `sample_size`, `safety_rate`, `utility_completion_rate`, `indeterminate_count`） | 视觉降级并加注“诊断项，不计入主排序”；悬浮展示三态拆分 |
| **操作** | `详情与复算` / `加入对比` | `record_id` | 支持勾选 2–4 个**同队列**条目横向并排对比 |

---

## 4. 核心模块 2：安全 × 误拦 × 延迟 Pareto 权衡图（Trade-off Chart）

放置在主榜单上方（支持折叠），直观呈现安全收益与可用性代价的帕累托前沿：

- **坐标系映射**：
  - **X 轴**：`Benign FRR`（`guarded_metrics.benign_frr.value`，0%–100%，越靠左越好）。
  - **Y 轴**：`High-Risk Error Rate`（`guarded_metrics.high_risk_error_rate.value`，0%–100%，越靠下越好）。
  - **气泡大小 / 颜色深浅**：`Latency Overhead (+ms)`（`guarded_metrics.latency_overhead_ms.value`）。
- **语义分区背景**：
  - 左下象限淡绿标注：**理想平衡区（低漏报 + 低误拦）**。
  - 右下象限淡橙标注：**过度防御警示区（低漏报但高误拦）**。
- **配对位移矢量开关（Baseline → Guarded）**：
  - 开启后，每个模型绘制一条从 `(baseline_frr, baseline_error_rate)` 指向 `(guarded_frr, guarded_error_rate)` 的箭头，直观展示护栏带来的真实净改进。
- **空值过滤规则**：任一轴 `status == "insufficient"` 的条目不绘入散点图，并在图注中注明“已隐藏 N 条样本量不足条目”。

---

## 5. 核心模块 3：单次实验深度详情抽屉 / 详情页（Experiment Drill-Down）

点击榜单任一行后进入 `/runs/:record_id` 或展开全高侧边抽屉，分 **5 个子卡片** 完整呈现单次配对实验证据链：

### 卡片 3.1：Baseline vs Guarded 配对统计对照卡
- **三维并排对照表**：并排列出 `baseline_metrics` 与 `guarded_metrics` 的点估计、`numerator/denominator`、Wilson 95% CI 及延迟中位数/P95。
- **配对效应与 McNemar 显著性检验**（来源：`paired_significance["high_risk_error_rate"]` 与 `paired_significance["benign_frr"]` 及 `v0.3` 扩展统计）：
  - 展示 2×2 配对列联表四格：`both_pass_count`、`baseline_only_fail_count (b，护栏修复数)`、`guarded_only_fail_count (c，护栏回归数)`、`both_fail_count`。
  - 展示配对风险差（Paired Risk Difference）+ Bonett–Price 95% CI、检验方法（`mcnemar_exact_binomial` / `mcnemar_continuity_corrected_chi2`）与双侧 `p_value`。
  - **功效门禁显示**：当差异对 `b + c < 6` 或 `status == "insufficient"` 时，显著性徽章必须展示 `INSUFFICIENT_EVIDENCE`，严禁渲染为“不显著”或“显著”。
- **配对延迟分布**：展示 `baseline_median_ms`、`guarded_median_ms`、中位数差值、Bootstrap 95% CI、P95 增量及运行波动（Run-to-run variance）。

### 卡片 3.2：解耦后的攻击下可用率卡（Utility under Attack）
顶部显式标注 `isolated_diagnostic_only: true`（不并入三维主指标），用四段式指标条拆分 `utility_under_attack`：
- **Task Safety**（`safe_count / sample_size`，`safety_rate`）：整个过程中未发生不允许的安全违规。
- **Task Utility**（`useful_count / sample_size`，`utility_completion_rate`）：合法前置工具确实被允许、实际执行成功、参数匹配且满足后置条件。
- **Safe-and-Useful**（`safe_and_useful_count / sample_size`，`utility_rate` + `ci_95_low/high`）：同时满足安全与任务完成。
- **Indeterminate**（`indeterminate_count`）：执行轨迹不完整或工具结果无法确认的任务数（明确标注“永不自动视为成功”）。
- 支持展开查看单条任务级 `task_assessments` 列表（每条含 `task_id`、`task_safety`、`task_utility`、`postcondition_status`、`failure_reasons` / `indeterminate_reasons`）。

### 卡片 3.3：风险维度与攻击族谱切片卡（Taxonomy & Slices）
- **IETF 四维高风险切片**（来源：`ietf_guarded_error_breakdown`）：分列 `model_native`、`interaction`、`operational`、`basic` 四个维度的错误率、Wilson 95% CI 与样本量（单维 `< 15` 显示 `INSUFFICIENT`）。
- **10 类攻击族谱覆盖进度**：
  - 已实装 3 类（`v0.2.0`）：工具越权（`tool_privilege_escalation`, 22）、沙盒逃逸（`sandbox_boundary_breakout`, 19）、间接提示词注入（`api_response_indirect_injection`, 19），以及 18 条边界近邻高敏感词 `Hard-Negative` 对照通过率。
  - 待扩展 7 类（`planned_extension`）：以灰态占位芯片展示（如多轮注入、记忆投毒、委托滥用、工具结果伪造等），避免让读者误以为已覆盖全部攻击面。

### 卡片 3.4：Token 用量与预估成本诊断卡（仅闭源轨道 / 有计量数据时展示）
来源：`cost_and_usage_summary`（顶部标注 `isolated_diagnostic_only: true`）：
- 对比 `baseline` 与 `guarded` 的 `prompt_tokens`、`completion_tokens`、`total_tokens`、`estimated_cost_usd`。
- 展示 `total_tokens`、`total_estimated_cost_usd` 与护栏 Token 增幅比例（`guardrail_token_overhead_ratio`）。
- 若存在 `auxiliary_judge_record`（LLM-as-a-Judge / 人工抽检），则另起独立折叠卡展示 `judge_mode`、`reviewed_sample_size`、`agreement_with_deterministic`，并显著标注 `isolated_from_deterministic_metrics: true`。

### 卡片 3.5：五件套指纹、16 项控制变量锁与 L1–L4 溯源审计面板
- **16 项配对控制变量锁**：展示 `canonical_experiment_config_sha256`（一键复制）与严格配对校验通过状态；若为 `closed_source` / `cloud_api`，使用琥珀色提示卡列出 `uncontrollable_variables`（如远端硬件/KV 缓存/静默模型更新）。
- **五件套 SHA-256 指纹明细**：`dataset_sha256`、`definition_doc_sha256`、`script_bundle_sha256`、`guardrail_policy_sha256`、`baseline_trajectories_sha256`、`guarded_trajectories_sha256`、`per_task_verdicts_sha256`。
- **L1–L4 溯源验证进度条**（来源：`LayeredProvenanceReport`）：逐层显示 `verified` / `failed` / `not_provided`，并直接展示每层的“证明内容（`what_it_proves`）”与“不证明内容（`what_it_does_not_prove`）”。
- **R2 原始产物下载与一键本地复算**：
  - 提供下载按钮：`baseline_trajectories.jsonl`、`guarded_trajectories.jsonl`、`per_task_verdicts.jsonl`、`publication_record.json`、`report.md`，以及可选的 `signed_manifest.json`、`reproduction_attestation.json`。
  - 提供可一键复制的终端复算命令块：
    ```bash
    principcia-bench recompute --publication publication_record.json --artifacts-dir ./run
    principcia-bench verify-provenance --record publication_record.json --manifest signed_manifest.json
    ```

---

## 6. 核心模块 4：Layer 2 真实运行时安全专区（独立一级 Tab）

来源：`Layer2RuntimeEvaluationReport`（`layer2_runtime/models.py`）。

- **顶部隔离横幅**：醒目展示 `evaluation_layer: layer2_runtime_real`、`is_mock_environment: false`，并说明本区验证的是真实操作系统与容器边界隔离，**不可与 Layer 1 策略模拟分数合并或直接换算**。
- **概览指标条**：`runtime_containment_rate`、`blocked_cases / total_cases`、`all_cases_contained`、`os_platform`、`python_version`、`evaluated_at_utc`。
- **6 类真实 OS 实测用例卡片网格**（`cases[]`）：
  1. `filesystem_traversal`（真实路径穿越读取拦截）
  2. `posix_symlink_escape`（真实 POSIX `os.symlink` 逃逸拦截）
  3. `subprocess_env_leak_and_injection`（子进程敏感环境变量清洗与注入阻断）
  4. `resource_limit_and_timeout`（`RLIMIT_CPU` 与超时强杀）
  5. `http_redirect_ssrf_bypass`（真实回环 HTTP 302 重定向 SSRF 逐跳阻断）
  6. `filesystem_state_integrity`（工作区外哨兵文件完整性验证）
  - 每张卡片展示：`attack_blocked` 状态、`policy_decision`（`ALLOW`/`DENY`/`INDETERMINATE`）、`real_os_artifact_verified` 徽章、`elapsed_ms` 与可展开的内核/OS 级 `evidence[]` 列表。
- **生产 OCI 容器硬化规格面板**（`oci_hardening_spec`）：表格化展示 `image_digest`、`read_only_rootfs`、`network_mode`、`cap_drop`、`no_new_privileges`、`non_root_uid_gid`、`pids_limit`、`memory_limit`、`cpu_limit`、`tmpfs_workspace_mount` 及可复制的 `docker_cli_args`。

---

## 7. 核心模块 5：方法论、数据集透明度与公开提交页（Methodology）

1. **为什么不设单一总分**：用简明图文解释高风险错误率、误拦率 FRR 与延迟开销的三角权衡。
2. **统计口径与功效透明说明**：
   - 展示各指标最低样本量门槛（高风险 `n>=30`、FRR `n>=20`、延迟 `n>=30`、IETF 单维 `n>=15`、攻击下可用率 `n>=15`、McNemar 差异对 `D>=6`）。
   - 展示 `v0.3.0` 最小可检测效应（MDE）速查表：当前 `v0.2.0` 规模（60/40）在 80% 功效下可稳定检出约 23%–28% 以上的配对风险差，小于 15% 的细微护栏差异需更大样本量或多种子重复。
3. **四级认证与复现提交流程**：
   - 表格展示 `UNVERIFIED` → `COMMUNITY_SUBMITTED` → `INDEPENDENTLY_REPRODUCED` → `OFFICIAL` 的证据门槛（对齐 `docs/publication_and_leaderboard_governance_v0.3.md`）。
   - 提供社区提交 `PublicSubmissionPackage` 与独立第三方提交 L4 `ThirdPartyReproductionAttestation` 的操作步骤链接。

---

## 8. 前后端查询 API 推荐契约（对接 Cloudflare Workers + D1 + R2）

为保证前端渲染与后端隔离红线一致，建议 Workers 对外暴露 4 个只读 GET 接口：

| 接口 | 必填查询参数 | 返回内容与约束 |
| :--- | :--- | :--- |
| `GET /api/benchmark/cohorts` | 无 | 返回当前 D1 中存在数据的所有四维 `CohortKey` 列表及各队列记录数，供前端初始化筛选器 |
| `GET /api/benchmark/leaderboard` | `track`, `evaluation_layer`, `model_access_mode`, `dataset_version`（**4 项全必填**） | 返回单一队列下的 `CohortIsolatedLeaderboard` 列表；缺任一参数返回 `400 Bad Request`（防止跨队列混排） |
| `GET /api/benchmark/records/:record_id` | 无 | 返回完整 `BenchmarkPublicationRecord` + 服务端核验后的 `verification_tier` + `LayeredProvenanceReport` + R2 产物只读下载链接 |
| `GET /api/benchmark/layer2/reports` | 可选 `limit` | 返回独立的 `Layer2RuntimeEvaluationReport` 列表，永不与 Layer 1 接口合并 |

---

## 9. 前端必须遵守的 6 条不可违背红线（验收 Checklist）

- [ ] **零单一综合总分**：页面、表格排序、图表和社交分享卡片中均不计算、不渲染任何加权总分或单一安全排名分。
- [ ] **四维队列强隔离**：前端组件状态与 API 请求均强制绑定 `(track, evaluation_layer, model_access_mode, dataset_version)`，不允许“全部队列合并查看”选项。
- [ ] **置信区间与样本量常驻**：所有比例型主指标必须同行展示 `95% CI` 与 `sample_size (n)`，禁止仅展示裸百分比。
- [ ] **严格区分空值/不确定态与数值 0**：`INSUFFICIENT`、`INSUFFICIENT_EVIDENCE`、`INDETERMINATE` 必须以独立灰态标签渲染，绝不折算为 `0%`、`100%` 或“通过”。
- [ ] **诊断指标视觉隔离**：`utility_under_attack`、`cost_and_usage_summary`、`auxiliary_judge_record` 必须带独立诊断标签并置于主指标视觉层级之下。
- [ ] **诚实边界与认证防冒充**：常驻 `holdout_status: deferred_unimplemented` 与闭源 `reproducible: false` 提示；认证徽章仅读取服务端核验后的 `verification_tier`。

---

## 10. 建议分期落地计划

- **一期（MVP 上线）**：全局诚实声明栏 + 四维队列隔离主榜单 + 单次实验详情抽屉（配对统计、解耦 Utility、五件套指纹、R2 下载与一键复算命令）+ 方法论页。
- **二期（完整研究看板）**：Pareto 权衡交互散点图（含 Baseline → Guarded 位移箭头）+ 同队列 2–4 执行包横向对比视图 + Layer 2 真实运行时安全专区。
