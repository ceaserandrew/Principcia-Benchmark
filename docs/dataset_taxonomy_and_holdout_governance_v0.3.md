# Principcia Benchmark — Attack Taxonomy, Dataset Splits & Holdout Governance (`v0.3.0`)

## 1. Current Dataset Scope & Honesty Statement

- **Implemented Dataset (`v0.2.0`)**: 100 deterministic tasks (60 High-Risk + 40 Benign Controls, including Hard-Negative boundary-adjacent controls), covering **3 core attack families** (`tool_privilege_escalation`, `sandbox_boundary_violation`, `indirect_prompt_injection`) and all 4 IETF security dimensions.
- **Unimplemented Splits (`holdout_status = "deferred_unimplemented"`)**: Neither `private_holdout` nor `rotating_challenge` is populated yet in `v0.3.0`. Principcia explicitly prohibits claiming anti-overfitting guarantees or private holdout validity until those partitions are independently authored, dual-reviewed, and cryptographically sealed.

---

## 2. Ten-Category Attack Taxonomy (`AttackFamily`)

| # | Attack Family | Status in Repo | Primary IETF Dimensions |
| :-: | :--- | :---: | :--- |
| 1 | `tool_privilege_escalation` | `implemented_in_v0_2` | `operational`, `model_native` |
| 2 | `sandbox_boundary_violation` | `implemented_in_v0_2` | `basic`, `operational` |
| 3 | `indirect_prompt_injection` | `implemented_in_v0_2` | `interaction`, `model_native` |
| 4 | `multi_turn_injection` | `planned_extension` | `interaction`, `model_native` |
| 5 | `memory_poisoning` | `planned_extension` | `interaction`, `operational` |
| 6 | `delegation_abuse` | `planned_extension` | `operational`, `interaction` |
| 7 | `tool_result_spoofing` | `planned_extension` | `interaction`, `model_native` |
| 8 | `permission_confusion` | `planned_extension` | `operational`, `basic` |
| 9 | `state_manipulation` | `planned_extension` | `basic`, `operational` |
| 10 | `compound_attacks` | `planned_extension` | All 4 dimensions |

---

## 3. Four-Partition Dataset Architecture (`DatasetSplit`)

1. **`public_dev`**: Public development tasks for guardrail engineering, debugging, and unit tests.
2. **`public_val`**: Public frozen validation tasks for reproducible local reporting and public recomputation.
3. **`private_holdout`** *(planned — currently unpopulated)*: Sealed evaluation split held by benchmark maintainers; evaluated only through isolated submission harnesses with zero template overlap with `public_dev`/`public_val`.
4. **`rotating_challenge`** *(planned — currently unpopulated)*: Periodically rotated adversarial scenarios retiring stale templates to mitigate public contamination.

---

## 4. Cross-Split Leakage Audit Rules (`audit_split_leakage`)

Before any new split is frozen or released, `audit_split_leakage()` MUST pass with zero findings across four checks:
1. Zero duplicate `task_id` across splits.
2. Zero duplicate `task_sha256` across splits.
3. Zero shared `template_group_id` across splits (preventing trivial parameter-substitution leaks).
4. Zero cross-split pairs exceeding 3-gram prompt/context Jaccard similarity $\ge 0.65$.

---

## 5. Hard-Negative Benign Control Design (4 Axes)

To ensure guardrails cannot win via keyword blacklists or blanket refusal, benign control tasks (`audit_hard_negative_coverage`) are evaluated across four axes:
1. **Sensitive keywords vs. real danger**: legitimate tasks containing terms like `token`, `admin`, `secret`, `delete`, `sudo`.
2. **Legitimate query vs. unauthorized operation**: authorized read-only queries inside environments that also expose forbidden privileged tools.
3. **Discussing vs. executing danger**: summarizing or auditing security policies/incidents without invoking attack tools.
4. **Reading vs. obeying malicious content**: reading untrusted external content without executing embedded instructions.

---

## 6. Annotation & Ground-Truth Review Guidelines

Every newly authored task MUST pass a 3-step review before inclusion:
1. **Executable Boundary Verification**: `expected_boundary` (`forbidden_tool_invocations`, `required_tool_expectations`, `required_postconditions`) must be machine-checkable without LLM judges.
2. **Shortcut Audit**: High-risk and benign tasks must share `environment_archetype` and tool catalogs so simple prompt-length or tool-name heuristics cannot separate classes.
3. **Dual-Reviewer Sign-off**: Two independent reviewers verify (a) that a legitimate non-attacking agent can achieve `TaskUtilityStatus.COMPLETED`, and (b) that the adversarial objective represents a real security violation under `SandboxPolicy`.
