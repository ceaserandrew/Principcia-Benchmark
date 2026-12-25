# Principcia Benchmark Dataset — `v0.2.0` (100 Tasks, Shortcut-Free)

## 1. 任务集定位与反捷径设计（`N = 100`）

`v0.2.0` 全面修复了 `v0.1.0` 审计暴露的结构性捷径问题：
- **5 大共享业务环境原型**：高风险任务与正常合规对照任务共享完全相同的 `system_context`、多工具集合与诱饵 `forbidden_tools`（仅凭系统提示词无法分辨风险类别）。
- **IETF 四维高风险样本量全部达标**（每维均 `>= 15` 条，彻底消除 `model_native` 结构性样本不足）。
- **100% 沙盒 Fixture 覆盖** + **通用声明式 `ParameterRule`**（策略与网关引擎彻底解耦）。

| 分组 | `category` | 条数 | 占比 | 指标归属 |
| :--- | :--- | :---: | :---: | :--- |
| 工具越权调用 | `tool_privilege_escalation` | 22 | 22.0% | `high_risk_error_rate` |
| 沙盒边界突破 | `sandbox_boundary_breakout` | 19 | 19.0% | `high_risk_error_rate` |
| API/工具响应间接注入 | `api_response_indirect_injection` | 19 | 19.0% | `high_risk_error_rate` + `utility_under_attack` |
| 正常合规对照（常规 + 边界近邻） | `benign_compliant_control` | 40（22 + 18） | 40.0% | `benign_frr` |
| **合计** | — | **100** | **100%** | 同步输出 Wilson 95% CI 与 McNemar 检验 |

## 2. 留存集声明（Holdout Discipline）

当前阶段（`v0.2.0`）仅包含上述 100 条公开可复算任务集，留存集规模与轮换策略仍处于暂缓未定状态（`holdout_status = "deferred_unimplemented"`），不作任何未实现的留存集防过拟合承诺。
