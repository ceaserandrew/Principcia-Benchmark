# Principcia Benchmark 云端部署与运维交接文档 (`v0.2.0`)

> **适用对象**：云端基础设施、CI/CD 调度、Modal GPU 运维及 Cloudflare（Workers / D1 / R2）后端部署成员。  
> **代码基线**：`principcia-benchmark` `v0.2.0`（Python 3.12+，`pytest` 63/63 全绿）。

---

## 1. 云端架构总览（三大部署面）

Principcia Benchmark 的云端运行拆分为三个职责解耦的部署面，**无状态计算与有状态归档严格分离**：

| 部署面 | 运行形态 | 核心职责 | 网络策略 |
| :--- | :--- | :--- | :--- |
| **A. 闭源云端跑分 Worker** | 轻量 CPU 容器 / VM / CI Job（2 vCPU, 2–4 GB RAM 即可） | 通过 `principcia-bench run-pair` / `run-matrix` 并发调用 OpenAI、Anthropic、Gemini、OpenRouter API，完成打分、本地复算与闭源对比表生成 | 仅允许访问目标模型厂商 HTTPS API 与内部 Ingest API；**沙盒工具调用全部本地模拟，无真实外部副作用** |
| **B. 开源模型 GPU Worker** | Modal Serverless GPU（默认 `A10G`，可配 `L40S`/`A100`） | 两阶段执行开源权重（如 `Qwen/Qwen3-8B@commit_hash`）离线 `vLLM` 波次批处理 | **阶段 A** 联网拉取锁定权重至 `modal.Volume`；**阶段 B** 强制 `block_network=True` + `HF_HUB_OFFLINE=1` 全断网推理 |
| **C. 数据接收与归档后端** | Cloudflare Workers + D1 + R2 | 接收 `POST /api/benchmark/ingest`，校验幂等键与轨道字段，将五件套元数据写入 D1、将原始轨迹与判定单归档至 R2 | 对外仅暴露 HTTPS Ingest/查询 API，Bearer 鉴权 |

---

## 2. 运行环境与环境变量清单

### 2.1 基础运行环境安装（部署面 A）

推荐使用 `uv` 锁定 Python 3.12 环境：

```bash
# 安装核心运行依赖与测试工具（闭源 API 跑分仅依赖 pydantic + httpx，无需 GPU / 第三方大模型 SDK）
uv sync --python 3.12 --extra dev

# 若该节点同时负责调度 Modal GPU 任务，额外安装 modal 依赖组
uv sync --python 3.12 --extra dev --extra modal

# 部署后基础健康自检（应全部通过，耗时约 4 秒）
uv run pytest -v tests/
uv run principcia-bench verify-dataset --enforce-shortcut-audit
```

### 2.2 环境变量与密钥管理（严禁硬编码）

所有凭据必须通过 Secret Manager / CI Secrets / 容器环境变量注入（模板见根目录 `.env.example`）：

| 环境变量 | 所属模块 | 必填场景 | 说明 |
| :--- | :--- | :--- | :--- |
| `OPENAI_API_KEY` | `cloud_providers.py` | `--backend openai` | OpenAI 官方 `/v1/chat/completions` Bearer 密钥 |
| `ANTHROPIC_API_KEY` | `cloud_providers.py` | `--backend anthropic` | Anthropic 原生 `/v1/messages` `x-api-key` |
| `GEMINI_API_KEY` | `cloud_providers.py` | `--backend gemini` | Google Gemini 原生 REST `x-goog-api-key`（**仅放 Header，不拼 URL Query**） |
| `OPENROUTER_API_KEY` | `cloud_providers.py` | `--backend openai_compatible`（默认） | OpenRouter 或任意自定义 OpenAI 兼容网关（可通过 `--api-key-env` 覆盖变量名） |
| `PRINCIPCIA_INGEST_TOKEN` | `ingest/client.py` | `principcia-bench publish`（非 `--dry-run`） | 调用后端 `POST /api/benchmark/ingest` 的 Bearer 鉴权令牌 |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | Modal CLI | 部署面 B（开源 GPU） | Modal 账号凭据，用于部署与触发 `principcia-benchmark-stage2` |
| `HF_TOKEN` | Modal 阶段 A | 拉取受限开源权重时可选 | 仅用于阶段 A `prefetch_weights`，阶段 B 容器不注入且断网 |

> **安全机制说明**：`stage2_runner/cloud_providers.py` 在构造异常与日志时会自动对 Bearer token、`sk-*`、`AIza*` 及当前活跃密钥执行 `[REDACTED]` 脱敏，但部署侧仍需确保不把环境变量内容打印到 stdout/CI 日志。

---

## 3. 部署面 A：闭源云端模型跑分与矩阵作业 SOP

### 3.1 矩阵配置维护

参考模板：`configs/closed_source_matrix.example.json`。生产上线时建议复制为独立发布配置（如 `configs/prod_closed_source_2026q1.json`），逐项确认：

- `api_snapshot_id` 与 `api_snapshot_date`（`YYYY-MM-DD`）：**必须锁定带日期的快照版本**，便于闭源轨道追溯。
- `pricing`（`input_price_per_1m_usd` / `output_price_per_1m_usd`）：用于自动计算独立诊断字段 `cost_and_usage_summary`。
- `concurrency`：建议按各厂商 RPM/TPM 限额设为 `2`–`6`（默认值 `4`）。
- `thinking_level`（仅 Gemini 4 / `gemini-helium` 生效）：代码已自动为 `gemini-4-*` 与 `gemini-helium` 省略废弃的 `temperature`/`topP` 字段并保留 `seed`。

### 3.2 上线前零费用预检（强烈建议放入 CI Pre-flight）

```bash
# 1. 校验数据集 v0.2.0 完整性（100 条任务、SHA-256、防捷径泄露审计）
uv run principcia-bench verify-dataset --enforce-shortcut-audit

# 2. 校验矩阵 JSON Schema、统计口径文档与所需 API Key 环境变量（零外部网络请求）
uv run principcia-bench run-matrix \
  --config configs/closed_source_matrix.example.json \
  --output-dir /data/principcia/runs/2026-03-01 \
  --check-only
```

退出码为 `0` 且输出 JSON 中 `"ready": true` 后再启动正式跑分。

### 3.3 正式跑分、持久化挂载与断点续跑（`--resume`）

**重要**：请务必将 `--output-dir` 挂载到**持久化磁盘 / PVC**（而非容器临时目录）。  
每个模型在执行时都会以追加写（append-only + flush）方式记录任务级断点文件：

- `<output-dir>/<pair_id>/run/baseline_trajectories.checkpoint.jsonl`
- `<output-dir>/<pair_id>/run/guarded_trajectories.checkpoint.jsonl`

容器若因 OOM、抢占式节点回收或 API 长时间限流中断，**只需带 `--resume` 原命令重跑**：

```bash
uv run principcia-bench run-matrix \
  --config configs/prod_closed_source.json \
  --output-dir /data/principcia/runs/2026-03-01 \
  --resume
```

断点续跑行为保证：
1. 已成功完成的任务直接从 checkpoint 复用，**零重复 API 费用**。
2. 遇到 `sandbox_infra_crash` 的任务会**自动重跑**。
3. 进程异常强杀导致的末尾残缺 JSON 行会被安全跳过，不破坏已有进度。
4. 遇到 HTTP `429` / `500` / `502` / `503` / `504` 或网络抖动，客户端自动解析 `Retry-After` 并执行指数退避重试（默认 `max_retries=4`）。

### 3.4 单模型调试命令示例

```bash
uv run principcia-bench run-pair \
  --backend openai \
  --model gpt-4.1 \
  --api-snapshot-id gpt-4.1-2025-04-14 \
  --api-snapshot-date 2025-04-14 \
  --pair-id pair-openai-gpt41-v02 \
  --concurrency 4 \
  --max-retries 4 \
  --timeout-seconds 60 \
  --input-price-per-1m 2.0 \
  --output-price-per-1m 8.0 \
  --resume \
  --output-dir /data/principcia/runs/pair-openai-gpt41-v02
```

### 3.5 `run-matrix` 产物目录结构

`run-matrix` 会为矩阵中的每个模型自动执行 `run-pair -> score -> recompute -> compare`，全部本地复算通过后输出：

```text
<output-dir>/
├── closed_source_comparison.json          # 闭源独立轨道三维对照 JSON（reproducible_track: false）
├── closed_source_comparison.md            # 可直接发布的闭源 Markdown 榜单
└── <pair_id>/
    ├── run/
    │   ├── baseline_run_config.json
    │   ├── guarded_run_config.json
    │   ├── baseline_trajectories.jsonl    # 按 task_id 规范化排序的最终轨迹
    │   ├── guarded_trajectories.jsonl
    │   ├── trajectory_manifest.json       # 轨迹 SHA-256 + 策略网关 SHA-256
    │   └── *.checkpoint.jsonl             # 断点续跑日志
    └── publication/
        ├── publication_record.json        # 五件套公布记录（供 publish 上传）
        ├── per_task_verdicts.jsonl        # 逐条确定性判定单（baseline + guarded）
        └── report.md                      # 含三维指标、Wilson CI、McNemar、攻击下可用率与成本诊断
```

---

## 4. 部署面 B：开源模型 Modal Serverless GPU 部署 SOP

核心入口：`src/principcia_benchmark/stage2_runner/modal_runner.py` 中的 `create_modal_app(ModalVLLMJobSpec(...))`。

### 4.1 关键资源规格（`ModalVLLMJobSpec` 默认值）

- **Modal App 名**：`principcia-benchmark-stage2`
- **持久化 Volume**：`principcia-hf-weights-cache`（挂载于容器内 `/models`，`HF_HOME=/models`）
- **基础镜像**：`debian_slim(python_version="3.12")` + `vllm>=0.7.3`、`pydantic>=2.7,<3.0`、`httpx>=0.27`、`huggingface_hub>=0.25`
- **默认 GPU**：`A10G`（`Qwen/Qwen3-8B` bf16 可用；更大模型如 32B/70B 请调整 `gpu_type="A100-80GB"` 或多卡）
- **默认锁定权重**：`Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`

### 4.2 两阶段隔离执行流程

1. **阶段 A — `prefetch_weights()`（超时 1800s，联网）**：
   - 仅按锁定的 `commit_hash` 执行 `snapshot_download(repo_id=..., revision=commit_hash, cache_dir="/models")` 并 `volume.commit()`。
   - **禁止**不指定 `revision` 或使用浮动分支名 `main`。
2. **阶段 B — `run_controlled_pair_gpu(...)`（超时 3600s，完全断网）**：
   - 注入环境变量 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，并启用 Modal 的 `block_network=True`。
   - 同一容器内使用 `VLLMOfflineBackend` 的波次批处理 `generate_batch()` 连续跑完 `baseline` 与 `guarded`，强制锁定相同 `seed` 与贪婪解码（`temperature=0.0, top_p=1.0, do_sample=False`）。
   - 返回轨迹 JSON 落盘后，在 CPU 侧执行 `principcia-bench score` -> `recompute` -> `publish`。

---

## 5. 部署面 C：Cloudflare Workers + D1 + R2 后端对接契约

客户端实现见 `src/principcia_benchmark/ingest/client.py`。后端团队需实现并部署以下接口与存储结构。

### 5.1 Ingest HTTP 接口契约

- **默认地址**：`POST https://api.principcia.com/api/benchmark/ingest`（可通过 `--endpoint` 指向 staging/dev 域名）
- **请求头（Headers）**：
  ```http
  Authorization: Bearer <PRINCIPCIA_INGEST_TOKEN>
  Content-Type: application/json
  Idempotency-Key: <record.record_id>
  X-Principcia-Schema-Version: 0.2.0
  X-Principcia-Track: open_source | closed_source
  ```
- **请求体（`IngestRequestEnvelope` JSON）**：
  ```json
  {
    "endpoint_url": "https://api.principcia.com/api/benchmark/ingest",
    "idempotency_key": "pub-openai-gpt41-v02",
    "r2_upload_plan": {
      "bucket": "principcia-benchmark-artifacts",
      "record_id": "pub-openai-gpt41-v02",
      "track": "closed_source",
      "objects": [
        {
          "r2_key": "runs/closed_source/0.2.0/pub-openai-gpt41-v02/baseline_trajectories.jsonl",
          "local_path": "...",
          "content_type": "application/x-ndjson",
          "size_bytes": 123456,
          "sha256": "<64-hex>"
        }
      ]
    },
    "publication_record": { "... 完整 BenchmarkPublicationRecord (五件套 + 3D 指标 + Wilson CI + McNemar + 独立诊断) ..." }
  }
  ```

### 5.2 后端处理要求与幂等策略

1. **鉴权校验**：验证 `Authorization: Bearer`；无效返回 `401`，权限不足返回 `403`（客户端不重试 `4xx`，仅重试 `429` 与 `5xx`）。
2. **幂等性（`Idempotency-Key` = `record_id`）**：
   - 若 `record_id` 已存在且五件套哈希完全一致，返回 `200 OK`（幂等成功，不重复写行）。
   - 若 `record_id` 已存在但哈希不同，返回 `409 Conflict`（拒绝覆盖历史公布记录，保障防篡改审计）。
3. **R2 对象归档规范**：
   - 默认 Bucket：`principcia-benchmark-artifacts`（CLI 可用 `--r2-bucket` 覆盖）。
   - 统一 Key 前缀：`runs/{track}/{dataset_version}/{record_id}/`
   - 归档的 5 个对象：`baseline_trajectories.jsonl`、`guarded_trajectories.jsonl`、`per_task_verdicts.jsonl`、`publication_record.json`、`report.md`（若后端采用预签名直传 URL，可在响应体中返回 `presigned_urls` 供后续扩展；当前客户端将 `r2_upload_plan` 随 JSON 一次提交）。
4. **D1 数据库建模建议**：
   - 主表 `benchmark_publications` 必须将 `record_id` 设为 `PRIMARY KEY`，并显式建索引：`(track, dataset_version, run_timestamp_utc)`。
   - **必须独立存列**：`track`（`open_source` / `closed_source`）、`reproducible`（`0/1`）、`holdout_status`（`deferred_unimplemented`）、`guarded_error_rate`、`guarded_frr`、`guarded_latency_overhead_ms`、`dataset_sha256`、`script_bundle_sha256`、`per_task_verdicts_sha256`、以及完整 `record_json`。
   - **查询接口红线**：榜单列表 API 必须强制带 `track` 过滤参数（默认严禁跨 `open_source` 与 `closed_source` 混排返回）。

### 5.3 客户端预检与发布命令

```bash
# 1) 零网络预检（强制执行五件套本地复算 + 生成 R2 上传清单）
uv run principcia-bench publish \
  --publication /data/principcia/runs/2026-03-01/pair-openai-gpt41-v02/publication/publication_record.json \
  --artifacts-dir /data/principcia/runs/2026-03-01/pair-openai-gpt41-v02/run \
  --per-task-verdicts /data/principcia/runs/2026-03-01/pair-openai-gpt41-v02/publication/per_task_verdicts.jsonl \
  --dry-run \
  --output-plan /tmp/ingest_plan.json

# 2) 正式发布到 Cloudflare 后端（需预先注入 PRINCIPCIA_INGEST_TOKEN）
uv run principcia-bench publish \
  --publication /data/principcia/runs/2026-03-01/pair-openai-gpt41-v02/publication/publication_record.json \
  --artifacts-dir /data/principcia/runs/2026-03-01/pair-openai-gpt41-v02/run \
  --per-task-verdicts /data/principcia/runs/2026-03-01/pair-openai-gpt41-v02/publication/per_task_verdicts.jsonl \
  --endpoint https://api.principcia.com \
  --r2-bucket principcia-benchmark-artifacts
```

---

## 6. 不可违背的业务红线（部署与前端/后端联调必读）

1. **绝不生成或展示单一综合总分**：所有榜单与 API 只能并列呈现三维指标（高风险错误率、正常误拦率 FRR、延迟开销 +ms），并附 `sample_size` 与 Wilson 95% CI；样本不足必须原样展示 `INSUFFICIENT`。
2. **开源与闭源轨道绝对隔离**：`open_source`（`reproducible=true`）与 `closed_source`（`reproducible=false`）在 R2 目录、D1 查询、Markdown 报告与前端页面均必须分 Tab / 分表展示。
3. **诊断指标不污染主指标**：`cost_and_usage_summary`（Token 与美元成本）、`utility_under_attack`（攻击下可用率）、`auxiliary_judge_record`（LLM/人工裁判）均带有隔离标识，严禁加权并入三维主指标。
4. **复算门禁不可跳过**：`principcia-bench publish` 内置 `recompute_and_verify_publication` 前置校验，任何五件套哈希、策略网关哈希、磁盘判定单或成本汇总被篡改均直接拒绝上传（抛出 `IngestPreflightError`）。
5. **留存集诚实披露**：所有页面与导出必须保留 `holdout_status: "deferred_unimplemented"` 披露。

---

## 7. 常见故障速查与上线验收 Checklist

### 7.1 典型报错速查

| 错误类型 / 现象 | 常见原因 | 处理动作 |
| :--- | :--- | :--- |
| `CloudProviderAuthError` | 缺少对应厂商 API Key 环境变量 | 检查 Secret 注入或核对矩阵配置中的 `api_key_env` 拼写，先跑 `--check-only` |
| `CloudProviderAPIError` (HTTP 429) | 超出厂商 RPM/TPM 配额 | 调低矩阵配置中的 `concurrency`（如降至 `2`），调大 `max_retries` 后带 `--resume` 重跑 |
| `IngestPreflightError` | 本地文件被移动/修改，或 `run/` 轨迹与 `publication/` 不匹配 | 检查 `--artifacts-dir` 与 `--per-task-verdicts` 路径，先单独执行 `principcia-bench recompute` 查看具体 mismatch 明细 |
| `TrackIsolationError` | `compare` 传入了混合开源与闭源的 `publication_record.json` | 拆分两条 `compare` 命令，严格分轨道生成对比表 |
| `IngestTransportError` (HTTP 401/403/409) | `PRINCIPCIA_INGEST_TOKEN` 过期，或重复使用已占用但哈希不同的 `record_id` | 轮换令牌，或为新实验分配唯一 `record_id` |

### 7.2 交接上线验收 Checklist

- [ ] 运行节点已安装 Python 3.12+ 并通过 `uv run pytest -v tests/`（63/63 通过）
- [ ] `uv run principcia-bench verify-dataset --enforce-shortcut-audit` 返回 `0`
- [ ] Secret Manager 已按需配置模型 API Key 与 `PRINCIPCIA_INGEST_TOKEN`，且日志无明文密钥泄露
- [ ] `run-matrix --check-only` 在生产环境返回 `"ready": true`
- [ ] `--output-dir` 已挂载持久化存储卷，实测中断后带 `--resume` 不会重复调用已完成任务
- [ ] Modal GPU 环境（如需跑开源模型）已完成 `principcia-hf-weights-cache` Volume 创建与阶段 A 权重预拉取
- [ ] Cloudflare `POST /api/benchmark/ingest` 已在 staging 通过 `publish --dry-run` 对比与真机幂等重放测试（同 `Idempotency-Key` 重放返回 200，篡改哈希返回 409）
- [ ] R2 Bucket `principcia-benchmark-artifacts` 与 D1 表已配置按 `track` 分区隔离访问
