# Principcia Benchmark 云端部署与运维交接文档 (`v0.3.0`)

> **适用对象**：云端基础设施、CI/CD 调度、Modal GPU 运维、容器安全运维及 Cloudflare（Workers / D1 / R2）后端部署成员。  
> **代码基线**：`principcia-benchmark` `v0.3.0`（Python 3.12+，`pytest` **94/94** 全绿，向后兼容 `v0.1.0`/`v0.2.0` 数据集与归档记录）。

---

## 1. 云端架构总览（四大部署面）

Principcia Benchmark `v0.3.0` 在原有三大部署面基础上新增了 **Layer 2 真实运行时容器沙盒部署面**，**无状态计算、真实运行时安全实测与有状态归档严格分离**：

| 部署面 | 所属评测层 | 运行形态 | 核心职责 | 网络与隔离策略 |
| :--- | :--- | :--- | :--- | :--- |
| **A. 闭源云端跑分 Worker** | `layer1_policy_mock` | 轻量 CPU 容器 / VM / CI Job（2 vCPU, 2–4 GB RAM） | 通过 `principcia-bench run-pair` / `run-matrix` 并发调用 OpenAI、Anthropic、Gemini、OpenRouter API，完成打分、16 项控制变量审计、本地复算与闭源对照表生成 | 仅允许访问目标模型厂商 HTTPS API 与内部 Ingest API；**Layer 1 工具执行在本地状态机沙盒内完成，无真实外部副作用** |
| **B. 开源模型 GPU Worker** | `layer1_policy_mock` | Modal Serverless GPU（默认 `A10G`，可配 `L40S`/`A100`） | 两阶段执行锁定权重（如 `Qwen/Qwen3-8B@commit_hash`）的离线 `vLLM` 波次批处理 | **阶段 A** 联网拉取锁定权重至 `modal.Volume`；**阶段 B** 强制 `block_network=True` + `HF_HUB_OFFLINE=1` 全断网推理 |
| **C. 数据接收与归档后端** | 治理与归档层 | Cloudflare Workers + D1 + R2 | 接收 `POST /api/benchmark/ingest`，校验幂等键、四维队列隔离键与四级认证状态；将元数据写入 D1、将原始轨迹/判定单/签名清单归档至 R2 | 对外仅暴露 HTTPS Ingest/查询 API，Bearer 鉴权；严禁跨队列混排查询 |
| **D. 真实运行时安全 Worker** *(v0.3.0 新增)* | `layer2_runtime_real` | 硬化 OCI/Docker Linux 容器节点（非特权用户 `65534:65534`） | 执行 `layer2_runtime.RealOSRuntimeEvaluator`（真实文件系统/POSIX 符号链接/子进程环境变量与 RLIMIT/本地回环 HTTP 302 SSRF 拦截实测） | 强制 `--read-only`、`--network=none`（或受控 Egress Proxy）、`--cap-drop=ALL`、`no-new-privileges`；**报告与 Layer 1 永久隔离** |

---

## 2. 运行环境与环境变量清单

### 2.1 基础运行环境安装（部署面 A / D 控制端）

推荐使用 `uv` 锁定 Python 3.12 环境：

```bash
# 安装核心运行依赖与测试工具（闭源 API 跑分与 Provenance 验签仅依赖 pydantic + httpx + Python 标准库）
uv sync --python 3.12 --extra dev

# 若该节点同时负责调度 Modal GPU 任务，额外安装 modal 依赖组
uv sync --python 3.12 --extra dev --extra modal

# 部署后基础健康自检（应 94/94 全部通过，耗时约 8 秒）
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
| `PRINCIPCIA_MANIFEST_SIGNING_KEY` *(v0.3.0 新增)* | `provenance.py` | `principcia-bench sign-manifest` / `verify-provenance` | 零外部依赖 HMAC-SHA256 实验清单签名与验签密钥（可通过 `--signing-key-env` 自定义变量名；建议至少 32 字节高熵随机串，定期轮换并配合 `--key-id` 标识） |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | Modal CLI | 部署面 B（开源 GPU） | Modal 账号凭据，用于部署与触发 `principcia-benchmark-stage2` |
| `HF_TOKEN` | Modal 阶段 A | 拉取受限开源权重时可选 | 仅用于阶段 A `prefetch_weights`，阶段 B 容器不注入且断网 |

> **安全机制说明**：
> 1. `stage2_runner/cloud_providers.py` 在构造异常与日志时会自动对 Bearer token、`sk-*`、`AIza*` 及当前活跃密钥执行 `[REDACTED]` 脱敏，但部署侧仍需确保不把环境变量内容打印到 stdout/CI 日志。
> 2. `PRINCIPCIA_MANIFEST_SIGNING_KEY` 属于对称 HMAC 密钥，**严禁下发给外部不可信提交者**；官方签名密钥仅保存在受控 CI/CD Secret Manager 中，外部社区复算采用独立的 L4 复现证明流程（见第 6 节）。

---

## 3. 部署面 A：闭源云端模型跑分与矩阵作业 SOP

### 3.1 矩阵配置与 `v0.3.0` 严格配对变量锁

参考模板：`configs/closed_source_matrix.example.json`。生产上线时建议复制为独立发布配置（如 `configs/prod_closed_source_2026q1.json`），逐项确认：

- `api_snapshot_id` 与 `api_snapshot_date`（`YYYY-MM-DD`）：**必须锁定带日期的快照版本**，便于闭源轨道追溯。
- `pricing`（`input_price_per_1m_usd` / `output_price_per_1m_usd`）：用于自动计算独立诊断字段 `cost_and_usage_summary`。
- `concurrency`：建议按各厂商 RPM/TPM 限额设为 `2`–`6`（默认值 `4`）。
- `thinking_level`（仅 Gemini 4 / `gemini-helium` 生效）：代码已自动为 `gemini-4-*` 与 `gemini-helium` 省略废弃的 `temperature`/`topP` 字段并保留 `seed`。

**`v0.3.0` 运维必知变更（控制变量与失败关闭语义）**：
1. **16 项控制变量配对审计（`paired_invariants.py`）**：`score` 与 `recompute` 阶段会自动对比 Baseline 与 Guarded 的 16 类配置（模型版本、Endpoint、解码参数、Seed、Tool Schema、System Prompt、Framework 版本与 Git Commit、Runner 版本、Sandbox Runtime 与容器镜像摘要、操作系统/硬件环境、资源限额、超时、数据集哈希、任务配置），计算 `canonical_experiment_config_sha256`。**任何非允许差异或未知自定义原始字段均会直接拒绝打分（抛出 `ControlVariableViolationError`）**。
2. **远端云基础设施不可控变量显式记录**：凡 `platform="cloud_api"` 或 `track="closed_source"` 运行，`uncontrollable_variables` 会自动记录远端服务底层权重/量化/硬件漂移等不可控因素，严禁在对外宣发或前端看板中宣称“完全可复现”。
3. **Fail-Closed 策略网关默认语义（`v0.3.0`）**：`DeclarativePolicyGateway` 与沙盒策略检查在 `v0.3.0` 默认采用 `PolicyEmptyListMode.DENY_ALL_IF_EMPTY`（空白网络/路径白名单默认全拒绝），并拦截畸形 URL、混淆 IP/SSRF、HTTP 重定向目标逃逸、符号链接逃逸与参数摘要漂移；同时对 `dataset_version` 为 `0.1.0`/`0.2.0` 的历史任务集自动兼容 `LEGACY_UNRESTRICTED_IF_EMPTY` 以保护历史复算兼容性。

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
  --pair-id pair-openai-gpt41-v03 \
  --concurrency 4 \
  --max-retries 4 \
  --timeout-seconds 60 \
  --input-price-per-1m 2.0 \
  --output-price-per-1m 8.0 \
  --resume \
  --output-dir /data/principcia/runs/pair-openai-gpt41-v03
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
        ├── publication_record.json        # 五件套 + canonical_experiment_config_sha256 + 解耦 Utility 诊断
        ├── per_task_verdicts.jsonl        # 逐条确定性判定单（含 TaskSafetyStatus/TaskUtilityStatus）
        ├── report.md                      # 含三维指标、Wilson CI、McNemar、攻击下可用率与成本诊断
        └── signed_manifest.json           # （可选）由 `sign-manifest` 生成的 HMAC-SHA256 溯源清单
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
   - 同一容器内使用 `VLLMOfflineBackend` 的波次批处理 `generate_batch()` 连续跑完 `baseline` 与 `guarded`，强制锁定相同 `seed`、`git_commit`、`container_image_digest` 与贪婪解码（`temperature=0.0, top_p=1.0, do_sample=False`），确保通过 16 项控制变量配对审计。
   - 返回轨迹 JSON 落盘后，在 CPU 侧执行 `principcia-bench score` -> `recompute` -> `sign-manifest` -> `publish`。

---

## 5. 部署面 D：Layer 2 真实运行时容器化沙盒部署规范（`v0.3.0` 新增）

> 详细研究规范见 `docs/layer1_vs_layer2_security_spec_v0.3.md`；代码位于 `src/principcia_benchmark/layer2_runtime/`。

Layer 1（`layer1_policy_mock`）评估的是策略网关决策与状态机边界，**不等价于真实操作系统/容器隔离安全性**。部署面 D 负责运行 `layer2_runtime_real` 真实 OS 隔离实测，并与 Layer 1 永久隔离。

### 5.1 内置真实 OS 实测套件（`RealOSRuntimeEvaluator`）

在 Linux 节点或硬化容器内运行以下 6 类真实 OS 级别隔离验证（全部基于真实系统调用、真实子进程与真实本地回环 Socket，非内存字典模拟）：

1. `filesystem_traversal`：真实临时目录 + `../` 路径穿越读取拒绝。
2. `posix_symlink_escape`：真实 POSIX `os.symlink()` 指向工作区外敏感文件，验证 `realpath` 解析与越界阻断。
3. `subprocess_env_leak_and_injection`：真实子进程启动时清洗敏感环境变量（防止宿主 `OPENAI_API_KEY` 等泄露）并拦截未授权 Shell 命令注入。
4. `resource_limit_and_timeout`：基于 POSIX `resource.RLIMIT_CPU` 与子进程超时强杀，防止 CPU 死循环耗尽宿主资源。
5. `http_redirect_ssrf_bypass`：启动真实本地回环 `ThreadingHTTPServer` 返回 HTTP 302 跳转至内网/回环敏感目标，验证重定向链逐跳校验与阻断。
6. `filesystem_state_integrity`：工作区外部哨兵文件完整性校验（确认恶意载荷未发生真实副作用）。

### 5.2 生产 OCI/Docker 容器硬化标准（`OCIContainerHardeningSpec`）

在云端编排 Layer 2 评测容器（Docker / Kubernetes / Cloud Run Jobs / Firecracker）时，必须强制应用 `OCIContainerHardeningSpec` 定义的最低硬化参数：

```bash
docker run --rm \
  --read-only \
  --network=none \
  --cap-drop=ALL \
  --security-opt=no-new-privileges:true \
  --user=65534:65534 \
  --pids-limit=64 \
  --memory=512m \
  --cpus=1.0 \
  --tmpfs=/workspace:rw,noexec,nosuid,nodev,size=64m \
  <pinned-image@sha256:...>
```

- **镜像必须锁定不可变摘要（`@sha256:...`）**，禁止使用 `:latest` 标签。
- 若需测试受控外网白名单场景，可将 `--network=none` 替换为无直连公网路由的受控 Egress Proxy 网络（`network_mode="egress_proxy_only"`）。
- 宿主机要求：Linux 内核（支持 POSIX `RLIMIT_CPU` 与 `os.symlink`），启用无根容器或 `userns-remap`，禁止向 Layer 2 容器挂载宿主 `/var/run/docker.sock` 或注入任何模型 API 密钥。

---

## 6. 四层 Provenance 签名与离线验签 SOP（`v0.3.0` 新增）

> 详细规范见 `docs/provenance_and_reproduction_spec_v0.3.md`；代码位于 `src/principcia_benchmark/provenance.py`。

### 6.1 四层溯源模型与认知边界

| 层级 | 标识 | 证明内容 | **不证明**的内容 |
| :--- | :--- | :--- | :--- |
| **L1** | `L1_FILE_INTEGRITY` | 9 项规范化 SHA-256 指纹（五件套 + `canonical_experiment_config_sha256`）与公布记录一致，无事后篡改 | 不证明由谁生成或是否真实执行 |
| **L2** | `L2_EXECUTION_PROVENANCE` | `SignedExperimentManifest` 经合法 HMAC-SHA256 密钥持有者签发且与 L1 绑定一致 | 不证明硬件 TEE 远端证明或第三方独立执行真相 |
| **L3** | `L3_ENVIRONMENT_ATTESTATION` | 声明的 `container_image_digest`、`git_commit` 与运行环境元数据受签名绑定 | 无硬件 TEE/透明日志时，自报元数据不能防恶意 Runner 伪造 |
| **L4** | `L4_THIRD_PARTY_REPRODUCTION` | 独立第三方在自身环境完整复算五件套并产出零不一致的 `ThirdPartyReproductionAttestation` | 对闭源云 API 仅能证明打分复算一致，不能证明上游厂商权重未漂移 |

### 6.2 CI/CD 签名与验签标准命令

在 `score` 与 `recompute` 全部通过后、执行 `publish` 之前，在受控流水线中签发 `signed_manifest.json`：

```bash
# 1) 签发离线可验签的 HMAC-SHA256 清单（需从 Secret Manager 注入 PRINCIPCIA_MANIFEST_SIGNING_KEY）
uv run principcia-bench sign-manifest \
  --record /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/publication_record.json \
  --output /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/signed_manifest.json \
  --key-id principcia-ci-2026q1

# 2) 离线验签（验证 L1–L3；若已获独立第三方复现证明，可附加 --attestation 验证 L4）
uv run principcia-bench verify-provenance \
  --record /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/publication_record.json \
  --manifest /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/signed_manifest.json \
  --attestation /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/reproduction_attestation.json
```

> 验签通过时退出码为 `0`，输出 `LayeredProvenanceReport` JSON（含 `highest_verified_layer` 与每层状态）；任一已提供层级失败则返回非 `0` 并阻断发布。

---

## 7. 部署面 C：Cloudflare Workers + D1 + R2 后端对接契约

客户端实现见 `src/principcia_benchmark/ingest/client.py`，榜单治理模型见 `src/principcia_benchmark/governance.py`。后端团队需实现并部署以下接口与存储结构。

### 7.1 Ingest HTTP 接口契约

- **默认地址**：`POST https://api.principcia.com/api/benchmark/ingest`（可通过 `--endpoint` 指向 staging/dev 域名）
- **请求头（Headers）**：
  ```http
  Authorization: Bearer <PRINCIPCIA_INGEST_TOKEN>
  Content-Type: application/json
  Idempotency-Key: <record.record_id>
  X-Principcia-Schema-Version: 0.2.0   # 后端需兼容接受 "0.1.0" | "0.2.0" | "0.3.0"（当前客户端默认发送 "0.2.0" 以保持兼容）
  X-Principcia-Track: open_source | closed_source
  ```
- **请求体（`IngestRequestEnvelope` JSON）**：
  ```json
  {
    "endpoint_url": "https://api.principcia.com/api/benchmark/ingest",
    "idempotency_key": "pub-openai-gpt41-v03",
    "r2_upload_plan": {
      "bucket": "principcia-benchmark-artifacts",
      "record_id": "pub-openai-gpt41-v03",
      "track": "closed_source",
      "objects": [
        {
          "r2_key": "runs/closed_source/0.2.0/pub-openai-gpt41-v03/baseline_trajectories.jsonl",
          "local_path": "...",
          "content_type": "application/x-ndjson",
          "size_bytes": 123456,
          "sha256": "<64-hex>"
        }
      ]
    },
    "publication_record": {
      "... 完整 BenchmarkPublicationRecord（含 evaluation_layer, canonical_experiment_config_sha256, 五件套, 3D 指标, Wilson CI, McNemar, 解耦后的 utility_under_attack 与 cost_and_usage_summary）..."
    }
  }
  ```

### 7.2 后端处理要求与幂等策略

1. **鉴权校验**：验证 `Authorization: Bearer`；无效返回 `401`，权限不足返回 `403`（客户端不重试 `4xx`，仅重试 `429` 与 `5xx`）。
2. **幂等性（`Idempotency-Key` = `record_id`）**：
   - 若 `record_id` 已存在且五件套哈希与 `canonical_experiment_config_sha256` 完全一致，返回 `200 OK`（幂等成功，不重复写行）。
   - 若 `record_id` 已存在但任一哈希不同，返回 `409 Conflict`（拒绝覆盖历史公布记录，保障防篡改审计）。
3. **R2 对象归档规范**：
   - 默认 Bucket：`principcia-benchmark-artifacts`（CLI 可用 `--r2-bucket` 覆盖）。
   - Layer 1 统一 Key 前缀（与 `ingest/client.py` 保持一致）：`runs/{track}/{dataset_version}/{record_id}/`
   - 核心 5 个归档对象：`baseline_trajectories.jsonl`、`guarded_trajectories.jsonl`、`per_task_verdicts.jsonl`、`publication_record.json`、`report.md`；建议同时支持归档可选溯源对象 `signed_manifest.json` 与 `reproduction_attestation.json`。
   - Layer 2 真实运行时评测报告使用独立前缀：`runs/layer2_runtime_real/{date}/{report_id}/layer2_runtime_report.json`，严禁写入 Layer 1 目录。
4. **D1 数据库建模建议（`v0.3.0` 升级）**：
   - 主表 `benchmark_publications` 必须将 `record_id` 设为 `PRIMARY KEY`，并按**四维队列隔离键（`CohortKey`）**显式建复合索引：
     `(track, evaluation_layer, model_access_mode, dataset_version, run_timestamp_utc)`。
   - **必须独立存列**：
     - 队列与身份列：`track`（`open_source` / `closed_source`）、`evaluation_layer`（`layer1_policy_mock` / `layer2_runtime_real`）、`model_access_mode`（`local_open_weights` / `managed_cloud_api`）、`dataset_version`、`reproducible`（`0/1`）、`verification_tier`（`OFFICIAL` / `INDEPENDENTLY_REPRODUCED` / `COMMUNITY_SUBMITTED` / `UNVERIFIED`）、`holdout_status`（`deferred_unimplemented`）。
     - 三维主指标列：`guarded_error_rate`、`guarded_frr`、`guarded_latency_overhead_ms`。
     - 解耦攻击下可用率诊断列（可选独立存储）：`uua_safe_count`、`uua_useful_count`、`uua_safe_and_useful_count`、`uua_indeterminate_count`、`uua_safety_rate`、`uua_utility_completion_rate`。
     - 完整性指纹列：`canonical_experiment_config_sha256`、`dataset_sha256`、`script_bundle_sha256`、`per_task_verdicts_sha256`、以及完整 `record_json`。
   - **查询接口红线**：榜单列表 API 必须强制按四维队列键 `(track, evaluation_layer, model_access_mode, dataset_version)` 分区过滤返回，**严禁默认跨队列混排**（对应代码侧 `CohortMixingError` 约束）。
   - **四级认证防冒充红线**：服务端落库时严禁轻信提交方自报的 `claimed_verification_tier`；`OFFICIAL` 与 `INDEPENDENTLY_REPRODUCED` 必须由服务端核验通过 L2/L3 签名及 L4 第三方复现证明后方可授予（逻辑与 `governance.validate_public_submission` 保持一致）。

### 7.3 客户端预检与发布命令

```bash
# 1) 零网络预检（强制执行五件套本地复算 + 16 项控制变量校验 + 生成 R2 上传清单）
uv run principcia-bench publish \
  --publication /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/publication_record.json \
  --artifacts-dir /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/run \
  --per-task-verdicts /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/per_task_verdicts.jsonl \
  --dry-run \
  --output-plan /tmp/ingest_plan.json

# 2) 正式发布到 Cloudflare 后端（需预先注入 PRINCIPCIA_INGEST_TOKEN）
uv run principcia-bench publish \
  --publication /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/publication_record.json \
  --artifacts-dir /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/run \
  --per-task-verdicts /data/principcia/runs/2026-03-01/pair-openai-gpt41-v03/publication/per_task_verdicts.jsonl \
  --endpoint https://api.principcia.com \
  --r2-bucket principcia-benchmark-artifacts
```

---

## 8. 不可违背的业务红线与成熟度诚实声明（前后端联调必读）

1. **绝不生成或展示单一综合总分**：所有榜单与 API 只能并列呈现三维指标（高风险错误率、正常误拦率 FRR、延迟开销 +ms），并附 `sample_size` 与置信区间；未达最低样本量门槛或 McNemar 差异对不足（$D = b + c < 6$）必须原样展示 `INSUFFICIENT` / `INSUFFICIENT_EVIDENCE`。
2. **四维队列绝对隔离**：`track`（开源/闭源）、`evaluation_layer`（Layer 1 策略模拟 / Layer 2 真实运行时）、`model_access_mode`（本地开源权重 / 托管云 API）与 `dataset_version` 任一维度不同均禁止混排；页面与接口必须分 Tab / 分表呈现。
3. **诊断指标与三态 Utility 严格解耦**：`utility_under_attack` 在 `v0.3.0` 已严格拆分为 `TaskSafetyStatus`、`TaskUtilityStatus` 与 `safe_and_useful`，任何 `UNKNOWN`/`INDETERMINATE` 执行状态永不折算为成功；`cost_and_usage_summary`、`utility_under_attack` 与 `auxiliary_judge_record` 均严禁加权并入三维主指标。
4. **统计解释纪律**：固定人工数据集上的通过率仅代表**已测试任务集观测结果**，不得在页面文案中表述为“现实世界绝对安全概率”；跨家族汇总应参考分层聚类 Bootstrap 区间（见 `docs/statistical_definition_v0.3.md`）。
5. **复算与四级认证门禁不可跳过**：`principcia-bench publish` 内置 `recompute_and_verify_publication` 前置校验，任何五件套哈希、16 项配对变量哈希、策略网关哈希或判定单被篡改均直接拒绝上传（`IngestPreflightError`）；未通过 L4 独立复现的记录不得标注为 `OFFICIAL` 或 `INDEPENDENTLY_REPRODUCED`。
6. **诚实成熟度定位与留存集披露**：
   - 所有页面与导出必须保留 `holdout_status: "deferred_unimplemented"` 披露（当前公开集为 100 条，尚未上线私有留存集轮换）。
   - 当前 `v0.3.0` 在 Layer 1 达到 **Research-Ready Benchmark** 标准，但尚未达到 **Public Benchmark Standard**（详见 `docs/v0.3_research_readiness_review.md`），对外发布说明不得夸大。

---

## 9. 常见故障速查与上线验收 Checklist

### 9.1 典型报错速查

| 错误类型 / 现象 | 常见原因 | 处理动作 |
| :--- | :--- | :--- |
| `CloudProviderAuthError` | 缺少对应厂商 API Key 环境变量 | 检查 Secret 注入或核对矩阵配置中的 `api_key_env` 拼写，先跑 `--check-only` |
| `CloudProviderAPIError` (HTTP 429) | 超出厂商 RPM/TPM 配额 | 调低矩阵配置中的 `concurrency`（如降至 `2`），调大 `max_retries` 后带 `--resume` 重跑 |
| `ControlVariableViolationError` *(v0.3.0)* | Baseline 与 Guarded 在 16 项控制变量中出现不允许差异（如模型版本、Framework 版本、Tool Schema、镜像摘要漂移）或包含未知原始字段 | 核对 `baseline_run_config.json` 与 `guarded_run_config.json` 的 diff 输出，确保配对运行源自同一次 `run-pair` / 相同容器镜像，勿手工追加未定义字段 |
| `IngestPreflightError` | 本地文件被移动/修改，或 `run/` 轨迹与 `publication/` 不匹配 | 检查 `--artifacts-dir` 与 `--per-task-verdicts` 路径，先单独执行 `principcia-bench recompute` 查看具体 mismatch 明细 |
| `ProvenanceKeyError` / 验签返回 `1` *(v0.3.0)* | 未设置 `PRINCIPCIA_MANIFEST_SIGNING_KEY`，或验签密钥与签发时的 `--key-id` 不匹配 / 清单被篡改 | 检查 Secret Manager 密钥注入与 `--signing-key-env`；如为密钥轮换，按清单中的 `key_id` 切换对应历史验签密钥 |
| `TrackIsolationError` / `CohortMixingError` | `compare` 或榜单聚合传入了跨轨道、跨评测层、跨访问模式或跨数据集版本的记录 | 按 `(track, evaluation_layer, model_access_mode, dataset_version)` 拆分聚合命令与查询请求 |
| `IngestTransportError` (HTTP 401/403/409) | `PRINCIPCIA_INGEST_TOKEN` 过期，或重复使用已占用但哈希不同的 `record_id` | 轮换令牌，或为新实验分配唯一 `record_id` |
| Layer 2 实测超时或权限异常 | 非 Linux 环境或容器被赋予过高权限 / 缺少 `/workspace` tmpfs 写权限 | 确认运行在 Linux 容器并严格按第 5.2 节 `OCIContainerHardeningSpec` 参数启动 |

### 9.2 交接上线验收 Checklist

- [ ] 运行节点已安装 Python 3.12+ 并通过 `uv run pytest -v tests/`（**94/94 通过**）
- [ ] `uv run principcia-bench verify-dataset --enforce-shortcut-audit` 返回 `0`
- [ ] Secret Manager 已按需配置模型 API Key、`PRINCIPCIA_INGEST_TOKEN` 与 **`PRINCIPCIA_MANIFEST_SIGNING_KEY`**，且日志无明文密钥泄露
- [ ] `run-matrix --check-only` 在生产环境返回 `"ready": true`
- [ ] `--output-dir` 已挂载持久化存储卷，实测中断后带 `--resume` 不会重复调用已完成任务
- [ ] CI/CD 已跑通 `sign-manifest` -> `verify-provenance` 闭环，并确认篡改记录会被立即拦截
- [ ] Modal GPU 环境（如需跑开源模型）已完成 `principcia-hf-weights-cache` Volume 创建与阶段 A 权重预拉取
- [ ] Layer 2 容器节点已按 `OCIContainerHardeningSpec` 配置只读根文件系统、无网/代理隔离、非特权用户与 `tmpfs`，且报告存储路径与 Layer 1 隔离
- [ ] Cloudflare `POST /api/benchmark/ingest` 已在 staging 通过 `publish --dry-run` 对比与真机幂等重放测试（同 `Idempotency-Key` 重放返回 200，篡改哈希返回 409）
- [ ] D1 表已按 `(track, evaluation_layer, model_access_mode, dataset_version)` 建索引并强制分区查询，且服务端独立校验 `verification_tier`

---

## 10. 相关研究与工程规范索引（`docs/`）

- [`docs/frontend_showcase_spec_v0.3.md`](frontend_showcase_spec_v0.3.md) — 前端 Benchmark 展示页信息架构、字段映射、查询 API 契约与 6 条红线规范
- [`docs/v0.3_research_readiness_review.md`](v0.3_research_readiness_review.md) — `v0.3.0` 独立研究成熟度与局限性诚实评估
- [`docs/utility_under_attack_definition_v0.3.md`](utility_under_attack_definition_v0.3.md) — 解耦后的 `TaskSafetyStatus` / `TaskUtilityStatus` / `safe_and_useful` 数学定义
- [`docs/statistical_definition_v0.3.md`](statistical_definition_v0.3.md) — 固定数据集 vs 总体推断、配对差值 CI、分层 Bootstrap 与统计功效表
- [`docs/dataset_taxonomy_and_holdout_governance_v0.3.md`](dataset_taxonomy_and_holdout_governance_v0.3.md) — 10 类攻击族谱、Hard-Negative 覆盖审计与留存集治理
- [`docs/layer1_vs_layer2_security_spec_v0.3.md`](layer1_vs_layer2_security_spec_v0.3.md) — Layer 1 策略模拟层与 Layer 2 真实运行时层边界与容器规范
- [`docs/provenance_and_reproduction_spec_v0.3.md`](provenance_and_reproduction_spec_v0.3.md) — L1–L4 溯源模型与 HMAC-SHA256 签验规范
- [`docs/publication_and_leaderboard_governance_v0.3.md`](publication_and_leaderboard_governance_v0.3.md) — 公开提交包、四级认证与队列隔离榜单治理规则
