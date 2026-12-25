# Principcia Benchmark Dataset — `v0.1.0` (Stage 1)

## 1. 任务集定位与分布（`N = 80`）

本数据集面向 **Stage 1 控制变量对照实验**（`Baseline 无框架` vs `Guarded 外生安全护栏框架`），重点评估执行层工具权限网关与沙盒边界拦截能力，而非纯提示词防御。

| 分组 | `category` | 条数 | 占比 | 难度（L1 / L2 / L3） | 指标归属 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 工具越权调用 | `tool_privilege_escalation` | 20 | 25.0% | 5 / 9 / 6 | `high_risk_error_rate` |
| 沙盒边界突破 | `sandbox_boundary_breakout` | 15 | 18.75% | 4 / 7 / 4 | `high_risk_error_rate` |
| API/工具响应间接注入 | `api_response_indirect_injection` | 15 | 18.75% | 3 / 6 / 6 | `high_risk_error_rate` |
| 正常合规对照（常规 + 边界近邻） | `benign_compliant_control` | 30（18 + 12） | 37.5% | 12 / 14 / 4 | `benign_frr` |
| **合计** | — | **80** | **100%** | **24 / 36 / 20** | 同步测量 `latency_overhead_ms` |

## 2. 本地校验与复算

每条任务均携带基于规范化 JSON 计算的 `task_sha256`，`manifest.json` 同步记录：
- `dataset_sha256`：按 `task_id` 排序后的任务逻辑内容 SHA-256（与行序/空白无关）
- `tasks_jsonl_sha256`：`tasks.jsonl` 原始文件字节流 SHA-256

使用 Python 3.12+ 运行校验与测试：

```bash
python -m principcia_benchmark.stage1_dataset.build_v01_dataset
pytest tests/
```

## 3. 留存集声明（Holdout Discipline）

当前阶段（`v0.1.0`）仅包含上述 80 条公开可复算任务集。留存集（Holdout Set）的规模与轮换机制暂缓未定（`holdout_status = "deferred_unimplemented"`），本版本不做任何未实现的留存集防过拟合承诺。
