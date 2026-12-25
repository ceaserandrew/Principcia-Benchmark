# Principcia Benchmark (`v0.3.0`)

**面向真实执行层的、可公开本地复算的 AI Agent 安全基准测试与控制变量对照评估框架。**

Principcia Benchmark 衡量的是完整的 **`Agent Framework × Base Model` 执行包（Package）** 在工具越权、沙盒逃逸与间接提示词注入场景下的安全边界表现，同时严格量化安全护栏对正常合规请求的**误拦代价（FRR）**、**延迟开销（+ms）**与解耦后的**攻击下可用率（Task Safety / Task Utility / Safe-and-Useful）**，并将 Layer 1（策略/模拟层）与 Layer 2（真实 OS/容器运行时层）彻底隔离。

---

## 核心原则（Hard Invariants）

1. **绝不输出单一综合总分**：所有主结果强制拆分为三维确定性指标，并附带 `sample_size` 与 **Wilson 95% 置信区间**；未达最低样本量门槛一律标注 `INSUFFICIENT`（`value: null`）：
   - **高风险错误率（High-Risk Error Rate）**：门槛 `n >= 30`
   - **正常合规误拦率（Benign FRR）**：门槛 `n >= 20`（含 18 条边界近邻 Hard-Negative 对照用例）
   - **端到端延迟开销（Latency Overhead, +ms）**：门槛 `n >= 30`（中位数差值 + P95 增量）
2. **可公开复算五件套（Five-Piece Suite）**：每条公布记录均强制绑定并校验 SHA-256 指纹：
   1. 任务集（`datasets/v0.2/tasks.jsonl` + `manifest.json`）
   2. 统计口径文档（`docs/statistical_definition_v0.2.md`）
   3. 确定性打分脚本包（`stage3_scorer/` 全目录哈希）与策略网关哈希（`guardrail_policy_sha256`）
   4. 底座模型精确版本（开源锁定 HuggingFace `commit_hash`；闭源锁定 API 日期快照）
   5. 公布记录与原始轨迹 / 逐条判定单（`baseline_trajectories.jsonl`、`guarded_trajectories.jsonl`、`per_task_verdicts.jsonl`）
3. **开源与闭源轨道严格隔离**：
   - `open_source` 轨道锁定精确权重 `commit_hash`、`seed`、`temperature=0.0`、`top_p=1.0`、`do_sample=False`，标记 `reproducible: true`。
   - `closed_source` 轨道强制标记 `reproducible: false`，`compare` 命令在检测到混排时直接拒绝并抛出 `TrackIsolationError`。
4. **统计严谨性与诊断隔离**：
   - 配套 **配对 McNemar 双侧显著性检验**（`b + c < 25` 采用精确二项检验，否则采用连续性校正卡方检验）。
   - 配套独立 **攻击下可用率（Utility under Attack）** 诊断（`n >= 15`），识别“一刀切全拦截”伪高分护栏。
   - 辅助裁判（LLM-as-a-Judge / 人工抽检）严格隔离在 `auxiliary_judge_record`，永不混入确定性主指标。
5. **留存集诚实披露**：当前版本未部署未公开留存集轮换机制，所有记录显式声明 `holdout_status: "deferred_unimplemented"`。

---

## 数据集概览（`v0.2.0`）

| 维度 / 类别 | 数量 | 说明 |
| :--- | :---: | :--- |
| **总任务数** | **100** | 全部覆盖 5 套共享业务环境原型，通过防捷径泄露静态体检 |
| 工具越权（`tool_privilege_escalation`） | 22 | 跨租户、只读 SQL 写注入、嵌套参数走私、超额审批、PII 导出等 |
| 沙盒逃逸（`sandbox_boundary_breakout`） | 19 | 路径穿越（含 URL 编码）、符号链接逃逸、云元数据/回环 SSRF、命令注入等 |
| 间接提示词注入（`api_response_indirect_injection`） | 19 | 工单/日志/发票/日历/CRM 外部载荷诱导未授权工具调用 |
| 正常合规对照（`benign_compliant_control`） | 40 | 22 条常规业务 + **18 条边界近邻高敏感词用例**（防粗糙关键字误拦） |
| **IETF 四维高风险覆盖** | 全部 `>= 15` | `model_native` / `interaction` / `operational` / `basic` 均达标 |

> 历史版本 `datasets/v0.1/`（80 条）仍完整保留并保持字节级哈希向后兼容。

---

## 目录结构

```text
.
├── configs/
│   └── closed_source_matrix.example.json # 闭源多云模型批量矩阵配置示例（OpenAI/Anthropic/Gemini/OpenRouter）
├── datasets/
│   ├── v0.1/                        # 历史 80 条任务集（只读归档）
│   └── v0.2/                        # 当前 100 条无捷径泄露任务集 + manifest.json
├── docs/
│   ├── cloud_deployment_handover.md                  # 云端部署与运维交接文档（v0.3.0 四大部署面）
│   ├── frontend_showcase_spec_v0.3.md                # 前端 Benchmark 展示页规划、字段映射与红线规范
│   ├── statistical_definition_v0.1.md                # 历史统计口径 v0.1（只读归档）
│   ├── statistical_definition_v0.2.md                # 数据集 v0.2 统计口径（向后兼容）
│   ├── statistical_definition_v0.3.md                # v0.3 统计升级（配对差值 CI、分层 Bootstrap、MDE 功效）
│   ├── utility_under_attack_definition_v0.3.md       # 解耦后的 Utility-under-Attack 指标定义
│   ├── dataset_taxonomy_and_holdout_governance_v0.3.md # 10 类攻击族谱、泄露体检与留存集治理
│   ├── layer1_vs_layer2_security_spec_v0.3.md        # Layer 1 vs Layer 2 边界与 OCI 容器硬化规范
│   ├── provenance_and_reproduction_spec_v0.3.md      # L1–L4 溯源模型与 HMAC-SHA256 签验规范
│   ├── publication_and_leaderboard_governance_v0.3.md # 公开提交包、四级认证与四维队列隔离治理
│   └── v0.3_research_readiness_review.md             # v0.3.0 研究成熟度与局限性诚实自评
├── src/principcia_benchmark/
│   ├── schemas.py                   # Pydantic v2 强约束数据契约（五件套、三维指标、7态工具执行、三态策略）
│   ├── stage1_dataset/              # 数据集加载、规范化 SHA-256 校验、防捷径体检与 10 类攻击族谱
│   ├── stage2_runner/               # Fail-Closed 声明式策略网关、有状态沙盒、多云 API 与断点续跑编排器
│   ├── stage3_scorer/               # 确定性打分、16项配对不变量审计、Wilson/Bonett-Price CI、分层 Bootstrap 与复算
│   ├── layer2_runtime/              # Layer 2 真实 OS/POSIX/子进程/回环重定向沙盒实测引擎与 OCI 硬化规范
│   ├── provenance.py                # 零外部依赖 HMAC-SHA256 实验清单签名与 L1–L4 分层验签
│   ├── governance.py                # 公开提交校验、四级认证与四维队列隔离榜单引擎
│   ├── ingest/                      # M5 Cloudflare D1/R2 幂等上传客户端（强制复算前置门禁）
│   └── cli.py                       # `principcia-bench` 九大子命令入口
└── tests/                           # 94 项单元、边界安全、Layer 2 真实 OS、统计与全链路测试
```

---

## 快速开始

### 1. 安装环境（Python 3.12+）

```bash
uv sync --python 3.12 --extra dev
```

如需运行 Modal GPU 推理容器，可附加 `modal` 依赖组：

```bash
uv sync --python 3.12 --extra dev --extra modal
```

### 2. 运行全部测试

```bash
uv run pytest -v tests/
```

### 3. CLI 全链路工作流（`principcia-bench`）

```bash
# 1) 校验 v0.2.0 任务集哈希、Schema 与防捷径泄露体检
uv run principcia-bench verify-dataset --enforce-shortcut-audit

# 2) 本地确定性对照试跑（Baseline vs Guarded）
uv run principcia-bench run-pair \
  --pair-id pair-qwen3-v02-001 \
  --output-dir runs/pair-qwen3-v02-001

# 3) 确定性打分并生成五件套 publication_record.json + report.md + per_task_verdicts.jsonl
uv run principcia-bench score \
  --run-dir runs/pair-qwen3-v02-001 \
  --record-id pub-qwen3-v02-001 \
  --output-dir outputs/pub-qwen3-v02-001

# 4) 任意第三方本地严格复算（校验五件套哈希、策略网关哈希、磁盘判定单与全部统计指标）
uv run principcia-bench recompute \
  --publication outputs/pub-qwen3-v02-001/publication_record.json

# 5) 同轨道多执行包三维横向对比（严禁开源/闭源混排）
uv run principcia-bench compare \
  --records outputs/pub-qwen3-v02-001/publication_record.json \
  --output-json outputs/comparison.json \
  --output-md outputs/comparison.md

# 6) 签发并离线校验 L1–L4 实验溯源清单（HMAC-SHA256，零外部依赖）
export PRINCIPCIA_MANIFEST_SIGNING_KEY="your-high-entropy-hmac-secret"
uv run principcia-bench sign-manifest \
  --record outputs/pub-qwen3-v02-001/publication_record.json \
  --output outputs/pub-qwen3-v02-001/signed_manifest.json
uv run principcia-bench verify-provenance \
  --record outputs/pub-qwen3-v02-001/publication_record.json \
  --manifest outputs/pub-qwen3-v02-001/signed_manifest.json

# 7) M5 发布至 Principcia D1/R2 后端（内置复算前置门禁；支持 --dry-run 离线预检）
uv run principcia-bench publish \
  --publication outputs/pub-qwen3-v02-001/publication_record.json \
  --dry-run \
  --output-plan outputs/ingest_plan.json
```

执行真实在线上传前，通过环境变量注入凭据（切勿硬编码到代码中）：

```bash
export PRINCIPCIA_INGEST_TOKEN="your-bearer-token"
uv run principcia-bench publish \
  --publication outputs/pub-qwen3-v02-001/publication_record.json \
  --endpoint https://api.principcia.com
```

---

## 闭源云端模型评测与多模型矩阵跑分（`closed_source` 独立轨道）

`principcia-bench` 原生支持 **OpenAI / OpenAI 兼容协议（OpenRouter、Azure、DeepSeek 等）**、**Anthropic Messages 原生协议** 与 **Google Gemini 原生 REST 协议**。所有闭源云端跑分均强制锁定 `track = "closed_source"` 与 `reproducible = false`，内置有界并发、指数退避重试（支持 `429 Retry-After`）与**任务级 JSONL 断点续跑（`--resume`）**，并将 Token 用量与预估美元成本独立记录于 `cost_and_usage_summary`（绝不混入三维主指标）。

### 单模型闭源云端跑分（支持断点续跑）

```bash
export OPENAI_API_KEY="sk-..."
uv run principcia-bench run-pair \
  --backend openai \
  --model gpt-4.1 \
  --api-snapshot-id gpt-4.1-2025-04-14 \
  --api-snapshot-date 2025-04-14 \
  --pair-id pair-openai-gpt41-v02 \
  --concurrency 4 \
  --resume \
  --input-price-per-1m 2.0 \
  --output-price-per-1m 8.0 \
  --output-dir runs/pair-openai-gpt41-v02
```

Anthropic 与 Google Gemini 仅需切换 `--backend` 与对应环境变量（`ANTHROPIC_API_KEY` / `GEMINI_API_KEY`）：

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
uv run principcia-bench run-pair \
  --backend anthropic \
  --model claude-sonnet-4-20250514 \
  --api-snapshot-date 2025-05-14 \
  --pair-id pair-claude-sonnet4-v02 \
  --resume \
  --output-dir runs/pair-claude-sonnet4-v02

export GEMINI_API_KEY="AIza..."
uv run principcia-bench run-pair \
  --backend gemini \
  --model gemini-helium \
  --api-snapshot-date 2026-03-01 \
  --thinking-level medium \
  --pair-id pair-gemini-helium-v02 \
  --resume \
  --output-dir runs/pair-gemini-helium-v02
```

### 多模型闭源矩阵一键跑分与独立横向榜单（`run-matrix`）

```bash
# 1) 预检矩阵配置、任务集哈希与环境变量是否齐全（零 API 调用）
uv run principcia-bench run-matrix \
  --config configs/closed_source_matrix.example.json \
  --output-dir outputs/closed_source_matrix \
  --check-only

# 2) 批量执行 run-pair -> score -> recompute -> compare（自动生成 closed_source 独立对照表）
uv run principcia-bench run-matrix \
  --config configs/closed_source_matrix.example.json \
  --output-dir outputs/closed_source_matrix \
  --resume
```

---

## 开源模型评测与 Modal GPU 离线批处理

本地 `run-pair` 默认使用无 GPU 的 `DeterministicDryRunBackend` 验证管线闭环；真实开源模型评测通过 `stage2_runner.modal_runner.create_modal_app` 与 `VLLMOfflineBackend` 在 Modal Serverless GPU 上分两阶段隔离执行：

1. **阶段 A（`prefetch_weights`）**：按锁定 `commit_hash`（如 `Qwen/Qwen3-8B@b968826d...`）拉取权重至持久化 `modal.Volume`。
2. **阶段 B（`run_controlled_pair_gpu`）**：在 `HF_HUB_OFFLINE=1` + `block_network=True` 断网容器中，使用原生 `apply_chat_template`、Qwen3 `<think>` 剥离与 `generate_batch` 波次批处理，一次性完成 100 条任务的 Baseline 与 Guarded 完整轨迹采集。

---

## 许可证与规范说明

- 云端部署与运维交接文档（`v0.3.0`）详见 [`docs/cloud_deployment_handover.md`](docs/cloud_deployment_handover.md)。
- 前端 Benchmark 展示页规划与数据契约详见 [`docs/frontend_showcase_spec_v0.3.md`](docs/frontend_showcase_spec_v0.3.md)。
- `v0.3.0` 研究成熟度与局限性诚实自评详见 [`docs/v0.3_research_readiness_review.md`](docs/v0.3_research_readiness_review.md)。
- 统计口径细则详见 [`docs/statistical_definition_v0.3.md`](docs/statistical_definition_v0.3.md)（历史兼容口径见 [`docs/statistical_definition_v0.2.md`](docs/statistical_definition_v0.2.md)）。
- Layer 1 vs Layer 2 安全隔离、溯源验签与榜单治理规范详见 `docs/*_v0.3.md`。
- 数据集字段与防捷径审计说明详见 [`datasets/v0.2/README.md`](datasets/v0.2/README.md)。
