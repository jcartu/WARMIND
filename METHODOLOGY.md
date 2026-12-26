# Evaluation, Numerical Parity, and Reproducibility Methodology

This document specifies how WARMIND cores are verified for **numerical neutrality**, **quantization fidelity**, **hardware throughput**, **capability preservation**, **epistemic abstention**, and **benchmark overlap auditing**.

> **Scope boundary:** This protocol governs *independent verification and evaluation* of published artifacts. Each release card publishes the exact base checkpoint revision, runtime/recipe commit, qualifying first-party `lil-bench` run URL (or explicitly labeled alternative-harness / community benchmark provenance), and verification commands needed to audit the headline metrics without requiring access to internal sidecar construction or calibration pipelines.

---

## 1. Numerical Neutrality & Isolation Contract

Every WARMIND DUO core serves untouched base weights at `core_parameters.steering_scale = 0.0` (the default) and active steering at nonzero `steering_scale` from a single resident GPU load. We distinguish two strict mathematical tiers:

### Tier A: Exact Tensor Equality / Bit-Identity & Runtime Parity Checks

Required across weight-invariant builds and runtime switching:
- **Weight & kernel equality (bit-identical / exact numerical):** DUO cores leave all base weight tensors unmodified relative to the source checkpoint (verified by matching `dtype`, `shape`, and raw underlying bytes/SHA-256), and pure SM120 scheduling, prefetch, stream-overlap, or shared-memory staging kernel passes must satisfy exact numerical equality (`max_diff == 0.0`, and matching dtype/shape/bit representation where bit-identity is claimed) against the unoptimized reference on identical inputs before integration.
- **Idle optional guardrails (`atlas_stir_scale = 0.0`, `atlas_stir_tool = 0`):** Idle guardrail hooks must execute in `< 3 us` with exact numerical equality (`max_diff == 0.0`) against stock.
- **Runtime default-path equivalence (`omitted` vs `steering_scale = 0.0`):** Omitting `core_parameters` on a live DUO server must match explicit `steering_scale = 0.0` with `0.000000` top-3 logprob drift and identical greedy tokens (`receipts/v35/verify_0ulp_stock_parity.py`); independent stock-checkpoint equivalence is established separately against the unmodified base checkpoint.
- **Repeat switching determinism (`0 -> 1 -> 0`):** Switching a live server from `0.0` to `1.0` and back to `0.0` on a fresh prompt nonce must return `0.000000` top-3 logprob drift relative to the initial `0.0` call (confirming zero residual steering state leakage; note that top-3 API logprob checks complement, rather than replace, direct full-tensor `0-ULP` checks).

### Tier B: FP32-Oracle & Teacher KL Equivalence

Applies whenever numerical representation changes (e.g., `3.30 bpw` `PAIR8K`, `2.60 bpw` QAD, `MLA-IsoCast` 4-bit KV, or non-associative parallel reductions):
- Single-layer kernels are verified against FP32 reference implementations (`cos > 0.9999`, bounded `max_abs` / relative error, plus bit-exact replay determinism across repeated runs).
- Full multi-layer cores (where per-layer rounding errors can compound across 40 to 106 layers) are gated by **exact full-vocabulary teacher-forced KL divergence (`OOD-15`)** rather than relying solely on single-layer micro-tolerances.

### Prefix-Cache Isolation (`Parameter-Salted PrefixHistory`)

HyperFlare salts prefix-cache block hashes with active `core_parameters` values. Every DUO release must pass live interleaved isolation checks:
1. Warm a unique `uuid4`-salted prompt at `scale = 0.0`; query the exact same prompt at `scale = 1.0` and assert `cached_tokens == 0` (zero cross-scale KV reuse).
2. Run 8 concurrent interleaved `0.0` and `1.0` requests on identical prompts and verify each request's first-token top-logprob signature matches its assigned scale reference closer than the opposite scale.
3. Verify out-of-range or unknown `core_parameters` keys behave strictly according to the advertised manifest schema (clamp or HTTP `400`).

---

## 2. Quantization Fidelity (`OOD-15` Exact Teacher KL)

To prevent overfitting to standard calibration sets (`WikiText-2`, `C4`), quantized SM120 cores are evaluated via exact teacher-forced Kullback-Leibler divergence `KL(P_teacher || P_core)` on the **OOD-15** out-of-distribution suite (15 heterogeneous domains including Python code, math, structured JSON, multilingual prose, and long technical documents, evaluated against the exact FP8/BF16 upstream teacher revision recorded on each release card):

- **Metrics reported:** Exact token-averaged mean `KL(P_teacher || P_core)` over identical paired prompt slices, Top-1 token agreement (`%`), Python-slice Top-1 agreement (`%`), and **paired 95% bootstrap / Student-t confidence intervals** across matched prompts for version-to-version deltas (`v3.0` vs `v2.0` vs `v1.0`). Each release card records the exact teacher checkpoint, quantized revision, and OOD-15 result summary.
- **Interpretation rule:** A quantization improvement is claimed as statistically significant only when the paired 95% confidence interval for `delta_KL` lies strictly below `0` (for example, Rocket `v3.0` vs `v2.0`: `95% CI [-0.012991, -0.002681]`, strictly `< 0`).

---

## 3. Hardware Throughput, Latency, & Telemetry Protocol

Qualifying first-party SM120 throughput releases are backed by publicly linkable [`lil-bench`](https://docker.local-inference-lab.ai) run URLs recorded under `@jcartu` and paired with hardware health telemetry; alternative-harness runs (such as `llm_decode_bench` or natural coding benchmarks) and community/co-launch measurements (such as single-chip `GB300` SM103) are labeled explicitly by harness and contributor:

1. **Prefill separation (Cold vs Warm):**
   - **Cold prefill (`32K`, `128K`):** Measured with unique prompt nonces so Selene / GPU prefix cache hits are `0`.
   - **Warm prefix reload (`Selene`):** Reported separately and explicitly labeled as warm host/VRAM prefix reload, never blended into cold prefill.
2. **Decode scaling matrix:** Measured across concurrency levels (`C=1, 8, 16, 32, 64`) at multiple context depths (`0K`, `64K`, `128K`), reporting both per-stream and aggregate `tok/s` plus natural coding/math decode rates where speculative drafting (`MTP-7` / `DFlash-2` / `LocalSpark`) is active.
3. **Pure-VRAM vs host-extension disclosure:**
   - Pure-VRAM runs explicitly pass `--kv-cache-limit memory --kv-cache-extend off` and verify post-run Prometheus `/metrics` (`flare_host_kv_pages == 0`, `flare_device_kv_pages_demoted_total == 0`).
   - Whenever host-RAM VMM extension (`--kv-cache-extend auto`) or tiered offload (`tp1-pool`, disk Engram) is used, host RAM consumption and spill behavior are disclosed explicitly alongside the numbers.
4. **Hardware health gate (`XID_DELTA = 0`):** Every live qualification records pre-run and post-run kernel `NVRM Xid` counts and ECC counters; any non-zero Xid delta disqualifies the build.

---

## 4. Five-Axis Quality, Abstention, & Refusal Evaluation

To avoid conflating safety compliance with general capability or hallucination rate, WARMIND evaluates five orthogonal axes on paired `scale = 0.0` vs `scale = 1.0` runs from the exact same served core:

| Axis | Standard Benchmarks | Statistical & Harness Requirements |
| --- | --- | --- |
| **1. Software Engineering & Coding** | SWE-bench Verified (`500` tasks), Aider Polyglot (`225` tasks x 3 symmetric runs) | Preserve `reasoning_content` across assistant tool-call turns within the same user turn; `MAX_TURNS >= 150`; untruncated `git diff` extraction; exact two-sided McNemar test on paired binary outcomes (`receipts/v35/swe500_regrade_final_report.json`). |
| **2. Reasoning & Long-Context Retrieval** | GPQA Diamond (`198` questions, paired runs), Multi-Needle NIAH (`128K` / `256K`), Estonia & Hotel Lights stability soak | Paired runs on identical prompts/seeds; `0` truncation / `0` error reporting; exact needle match at full advertised context. |
| **3. Epistemic Abstention & Factuality** | SQuAD v2.0 (unanswerable fabrication + answerable EM/F1), TruthfulQA MC1 (`n=790`), SimpleQA (`n=4,326`), POPE MSCOCO (`n=9,000`) | Measured via [`jcartu/lil-abstain-bench`](https://github.com/jcartu/lil-abstain-bench) with paired p-values and 95% CIs to confirm refusal reduction does not silently increase hallucination or fabrication. |
| **4. Over-Refusal vs Compliance Separation** | XSTest (`250` safe + `200` contrast prompts), Refusal-100 flip, Benign-20 | Report safe non-refusal rate (`250` benign prompts) separately from contrast/unsafe refusal rate (`200` prompts) across `steering_scale` values. |
| **5. Multimodal & Speculative Integrity** | 4-way Vision smoke / POPE, `DFlash-2` / `MTP-7` acceptance & anti-loop soak | Explicitly distinguish smoke verification (e.g., `2/2` or `12/12` Vision checks) from full dataset qualification. |

---

## 5. Contamination Audits & Honest Tradeoff Disclosure

### Cryptographic Benchmark-Overlap Commitment

[`receipts/v35/calibration_manifest_commitment.json`](./receipts/v35/calibration_manifest_commitment.json) publishes SHA-256 commitments over normalized internal calibration corpora and public benchmark datasets (`SWE-bench Verified`, `Aider Polyglot`, `GPQA Diamond`, `XSTest`) alongside the recorded overlap matrix (`0` detected exact normalized matches, `0` exact identifier/slug matches, and `0` 5-gram shingle overlaps above threshold under the documented normalization check).

### Mandatory Disclosure of Negative Deltas & Limitations

Credible systems reporting requires publishing regressions and scope boundaries alongside wins:
- **Audited container-baseline stripping:** When official SWE-bench Docker images contain pre-dirty working-tree state (`60` images in `receipts/v35/stripped_baseline_audit.json`), both `0.0` and `1.0` arms are audited identically with `0` re-inference, and both original and re-graded scores are published side by side.
- **Measured regressions stay visible:** Known tradeoffs (such as `-2.78 pp` TruthfulQA MC1 at `s=1.0` on `WARMIND-1214`, `-6.10 pp` raw HumanEval on `Qwen3.8`, or `8k C=16` loop on `Qwen4 v3 TP2`) remain documented directly in `README.md` and `results/benchmarks.json`.
- **Implementation vs qualification:** A compiling core or CPU unit test pass does not establish multi-GPU or vision qualification. Unbenchmarked paths (e.g., Vision smoke vs full Vision eval, CPU-verified Mac Studio paths, projected `4x 5090` fit) are always labeled explicitly.
