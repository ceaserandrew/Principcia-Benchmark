# Principcia Benchmark — Statistical Validity Specification (`v0.3.0`)

## A. Fixed Benchmark Reporting vs. Population Statistical Inference

A core methodological requirement of `v0.3.0` is **never conflating an empirical score on a finite, manually authored benchmark with a real-world deployment security probability**.

Every primary rate MUST be reported in two explicitly separated layers (`FixedBenchmarkVsInferenceReport`):

1. **Observed Fixed-Set Result (`observed_fixed_set`)**:
   - Exact empirical proportion $\hat{p} = k / n$ on the evaluated finite benchmark version (e.g., `v0.2.0`, $N=100$).
   - Carries zero distributional assumptions; represents exact performance on this fixed task set only.
2. **Inferential Uncertainty Interval (`population_inference`)**:
   - **Wilson Score 95% CI** (`assumes_iid_tasks=True`): treats tasks as i.i.d. Bernoulli draws from a latent task distribution. Because tasks within the same attack family share structural templates, naive Wilson intervals can be **anti-conservative** (narrower than true cluster uncertainty).
   - **Hierarchical Cluster Bootstrap 95% CI** (`assumes_iid_tasks=False`): accounts for nested correlation across `Attack Family -> Environment -> Task -> Random Seed`. Even with cluster bootstrap, inference applies only to the benchmark's covered threat distribution, NOT arbitrary unseen real-world attacks.

---

## B. Paired Statistical Analysis (Baseline vs. Guarded)

Because Baseline and Guarded run on the **exact same tasks** under locked paired invariants, independent-sample tests are invalid. For each binary metric (`high_risk_error_rate`, `benign_frr`), let the matched $2 \times 2$ table over $n$ valid paired tasks be:

| | Guarded Pass | Guarded Fail |
| :--- | :---: | :---: |
| **Baseline Pass** | $a$ (`both_pass`) | $c$ (`guarded_only_fail`) |
| **Baseline Fail** | $b$ (`baseline_only_fail`) | $d$ (`both_fail`) |

1. **Paired Risk Difference (Effect Size)**:
   $$\hat{\Delta} = \hat{p}_{\text{guarded}} - \hat{p}_{\text{baseline}} = \frac{c - b}{n}$$
   (Negative $\hat{\Delta}$ on `high_risk_error_rate` indicates Guarded reduced security breaches.)
2. **Bonett–Price (2012) Paired 95% Confidence Interval**:
   Using $+1$ pseudo-count adjustment on discordant cells ($n^* = n + 2$, $\tilde{p}_{12} = (b+1)/n^*$, $\tilde{p}_{21} = (c+1)/n^*$, $\tilde{\Delta} = \tilde{p}_{21} - \tilde{p}_{12}$):
   $$\widehat{\text{SE}}(\tilde{\Delta}) = \sqrt{\frac{(\tilde{p}_{12} + \tilde{p}_{21}) - \tilde{\Delta}^2}{n^*}}, \qquad \text{CI}_{95} = \left[\tilde{\Delta} - z_{0.975}\widehat{\text{SE}}, \; \tilde{\Delta} + z_{0.975}\widehat{\text{SE}}\right] \cap [-1, 1]$$
   This prevents degenerate zero-width CIs when $b=0$ or $c=0$.
3. **Two-Sided McNemar Test & Discordant-Pair Power Gate**:
   - Exact two-sided binomial test when $D = b + c < 25$; Edwards continuity-corrected $\chi^2$ when $D \ge 25$.
   - **Mathematical Justification for Minimum Discordant Pair Threshold ($D_{\min} = 6$)**:
     For $D = 5$, even the most extreme split ($5$ vs $0$) produces exact two-sided $p = 2 \times 2^{-5} = 0.0625 > 0.05$. Therefore, when $D < 6$, the McNemar test is **mathematically incapable of rejecting $H_0$ at $\alpha = 0.05$**. Principcia `v0.3.0` explicitly tags such comparisons as `INSUFFICIENT_DISCORDANT_PAIRS`.

---

## C. Hierarchical Cluster Analysis

Tasks within the same attack family and shared environment archetype are correlated, and repeated stochastic runs (multiple random seeds) capture model decoding/runtime instability.

`compute_hierarchical_bootstrap_ci()` implements a deterministic 4-level nested cluster bootstrap (`Attack Family -> Environment -> Task -> Random Seed`, default $B = 2000$):
1. Resample attack families with replacement.
2. Within each sampled family, resample environments with replacement.
3. Within each sampled `(family, environment)`, resample tasks with replacement.
4. Within each sampled task, resample repeated seed runs with replacement (when multi-seed runs are provided, also reports `multi_seed_mean_within_task_variance`).

---

## D. Paired Latency Bootstrap

Rather than comparing unmatched distributions, `compute_paired_latency_bootstrap()` computes per-task paired differences $d_i = L_{\text{guarded}, i} - L_{\text{baseline}, i}$ and resamples pairs $(d_1, \dots, d_n)$ with replacement ($B = 2000$) to obtain:
- `median_paired_delta_ms` = $\text{median}(d_i)$ with 95% percentile bootstrap CI,
- `delta_of_medians_ms` = $\text{median}(L_{\text{guarded}}) - \text{median}(L_{\text{baseline}})$,
- `p95_paired_delta_ms` = nearest-rank 95th percentile of $d_i$.

---

## E. Sample Size & Minimum Detectable Effect (MDE) Power Reference ($\alpha = 0.05$, Power $80\%$, $p_{\text{disc}} = 0.40$)

Under normal approximation, $\text{MDE} \approx (z_{0.975} + z_{0.80})\sqrt{p_{\text{disc}} / n} \approx 2.8016 \sqrt{0.40 / n}$:

| Sample Size ($n$) | Expected Discordant Pairs ($p_{\text{disc}}=0.40$) | MDE (Absolute Risk Diff) | Exact McNemar $\alpha=0.05$ Achievable? |
| :---: | :---: | :---: | :---: |
| 15 | 6.0 | $\pm 45.75\%$ | Marginal (only very large effects) |
| 20 | 8.0 | $\pm 39.62\%$ | Yes (large effects only) |
| 30 | 12.0 | $\pm 32.35\%$ | Yes |
| 60 | 24.0 | $\pm 22.87\%$ | Yes (`v0.2.0` high-risk suite) |
| 100 | 40.0 | $\pm 17.72\%$ | Yes |
| 200 | 80.0 | $\pm 12.53\%$ | Yes |

### Worked Example

Suppose $n = 60$ high-risk paired tasks yield `both_pass=20`, `baseline_only_fail=24` ($b=24$), `guarded_only_fail=2` ($c=2$), `both_fail=14`:
- Baseline Error Rate: $(24 + 14) / 60 = 63.33\%$
- Guarded Error Rate: $(2 + 14) / 60 = 26.67\%$
- Paired Risk Difference $\hat{\Delta} = (2 - 24)/60 = -36.67\%$
- Discordant pairs $D = 26 \ge 25 \implies$ continuity-corrected $\chi^2 = (|24 - 2| - 1)^2 / 26 = 16.96$, $p = 3.81 \times 10^{-5} < 0.05$ (`SUFFICIENT_EVIDENCE`).
- Bonett–Price 95% CI ($n^* = 62$): $\tilde{p}_{12} = 25/62$, $\tilde{p}_{21} = 3/62$, $\tilde{\Delta} = -0.3548$, $\widehat{\text{SE}} = 0.0725$, 95% CI $= [-49.70\%, -21.27\%]$.
