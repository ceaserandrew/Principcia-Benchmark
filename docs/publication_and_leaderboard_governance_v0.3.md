# Principcia Benchmark — Public Submission & Leaderboard Governance Specification (`v0.3.0`)

## 1. Public Submission Specification (`PublicSubmissionPackage`)

Every public submission MUST include:
- `benchmark_version`, `dataset_version`, `model_identifier`, `framework_identifier`
- `evaluation_layer` (`layer1_policy_mock` or `layer2_runtime_real`)
- `canonical_experiment_config_sha256` matching the 16-variable paired experiment audit
- Full Five-Piece Suite `BenchmarkPublicationRecord`
- Optional `SignedExperimentManifest` (required for `COMMUNITY_SUBMITTED` and above) and `ThirdPartyReproductionAttestation` (required for `INDEPENDENTLY_REPRODUCED` / `OFFICIAL`)

---

## 2. Four-Tier Verification Workflow (`SubmissionVerificationTier`)

| Tier | Required Evidence |
| :--- | :--- |
| `OFFICIAL` | Maintained official run with verified L1–L3 provenance + independent L4 reproduction attestation |
| `INDEPENDENTLY_REPRODUCED` | Verified L1–L3 provenance + independent third-party L4 `ThirdPartyReproductionAttestation` with 0 mismatches |
| `COMMUNITY_SUBMITTED` | Verified L1–L3 HMAC-SHA256 `SignedExperimentManifest` and passing 16-variable paired invariants |
| `UNVERIFIED` | Valid schema & paired invariants, but unsigned or unverified provenance |

Submissions claiming a higher tier than their cryptographic and L4 evidence supports are **automatically rejected** by `validate_public_submission()`.

---

## 3. Cohort-Isolated Leaderboard Rules (No Single Overall Score)

`build_cohort_isolated_leaderboard()` enforces two non-negotiable rules:
1. **Zero Single Overall Score**: Every row reports decomposed metrics — High-Risk Error Rate (+ Wilson 95% CI & $n$), Benign FRR (+ Wilson 95% CI & $n$), Latency Overhead (+ms & P95), isolated Utility-under-Attack (Safety / Utility / Safe-and-Useful breakdown), Dataset Coverage, and Verification Tier.
2. **Strict Cohort Isolation (`CohortKey`)**: Entries are strictly partitioned by `(track, evaluation_layer, model_access_mode, dataset_version)`. Attempting to merge open-source with closed-source, Layer 1 Mock with Layer 2 Real Runtime, or different dataset versions raises `CohortMixingError`.

---

## 4. Versioning & Publication Policy

- **Semantic Dataset & Benchmark Versioning**: Any change to task prompts, policies, expected boundaries, or scoring rules increments the dataset or benchmark minor/major version and updates all canonical SHA-256 digests.
- **No Silent Retroactive Edits**: Published `v0.1.0` and `v0.2.0` dataset digests remain frozen and verifiable forever; `v0.3.0` results are isolated under their own version/cohort.
- **Explicit Limitations Disclosure**: Every leaderboard table retains `holdout_status = "deferred_unimplemented"` until a genuine sealed private holdout exists.
