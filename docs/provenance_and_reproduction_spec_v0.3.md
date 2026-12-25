# Principcia Benchmark — Provenance & Independent Reproduction Specification (`v0.3.0`)

## 1. Epistemic Honesty: What Hashes and Signatures Do (and Do NOT) Prove

A benchmark cannot claim "cryptographically verified truth" solely because files have SHA-256 digests. Principcia `v0.3.0` therefore defines a **Four-Layer Provenance Model** (`ProvenanceLayerLevel`) that makes the exact boundary of every claim explicit:

| Layer | Name | Mechanism | What It Proves | What It Does **NOT** Prove |
| :---: | :--- | :--- | :--- | :--- |
| **L1** | `L1_FILE_INTEGRITY` | SHA-256 over Task Set, Stat Doc, Script Bundle, Policy, Trajectories, Verdicts, and Canonical Paired Config | Published artifacts match one another without post-hoc modification | Who ran the experiment, or whether execution was genuine |
| **L2** | `L2_EXECUTION_PROVENANCE` | Zero-dependency stdlib **HMAC-SHA256** (`SignedExperimentManifest`, verified via constant-time `hmac.compare_digest`) | A holder of `key_id` signed this exact bundle of hashes | Hardware TEE isolation or independent third-party execution truth |
| **L3** | `L3_ENVIRONMENT_ATTESTATION` | Cryptographically signed binding of `runner_version`, `git_commit`, `container_image_digest`, `platform`, `gpu_type`, `python_version`, and `remote_infrastructure_control` | Declared runtime environment metadata was bound at signing time | Tamper-proof hardware attestation if the signing host itself is untrusted |
| **L4** | `L4_THIRD_PARTY_REPRODUCTION` | Independent reproducer executes `recompute_and_verify_publication()` and emits `ThirdPartyReproductionAttestation` | An independent party reproduced identical deterministic verdicts and metrics from raw artifacts (and, for open-source pinned weights, re-ran inference) | For closed-source cloud APIs, upstream vendor weight stability cannot be guaranteed |

---

## 2. Offline CLI Signing & Verification Workflow

```bash
export PRINCIPCIA_MANIFEST_SIGNING_KEY="<your-hmac-secret>"

# Sign a BenchmarkPublicationRecord into a SignedExperimentManifest
principcia-benchmark sign-manifest \
  --record ./artifacts/publication_record.json \
  --output ./artifacts/signed_manifest.json \
  --key-id ci-runner-2026

# Verify L1–L3 (and optionally L4 via Five-Piece Suite recomputation) offline
principcia-benchmark verify-provenance \
  --record ./artifacts/publication_record.json \
  --manifest ./artifacts/signed_manifest.json
```

If any byte of the manifest, any trajectory hash, any canonical config hash, or the HMAC key is altered, `verify-provenance` exits non-zero and pinpoints the exact failed provenance layer.
