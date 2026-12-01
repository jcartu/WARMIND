![WARMIND](./assets/brand/warmind-hero-hub.png)

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202"><b>WARMIND 1.2 (DeepSeek)</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202"><b>WARMIND (Qwen3.8)</b></a> · <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>WARMIND (Inkling 2)</b></a> · <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub & DUO Stack</b></a> · <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

**WARMIND** is an engineering suite of refusal-reduced local model checkpoints and compiled [Flare](https://github.com/NVIDIA/hyperflare-inference) SM120 runtime cores built for GPU systems engineers and the **Local Inference Lab (`LiL`)** community. Evaluation coverage varies by model family across shared source sets (paired 128-item = `4x32` R/B/U/A sealed vLLM split on Qwen3.8, plus Flare v0.4.1 comparisons against an operator-archived pre-edit stock baseline; paired TP4 sweeps on DeepSeek 1017; and `study-r2` subsets with per-model `4096`-token truncation exclusions on Inkling-2-Mini — all stamped per series in [`results/benchmarks.json`](results/benchmarks.json)). Every card reports **SQuAD 2.0 unanswerable epistemic abstention deltas**, **capability (and coding, where measured) benchmarks** (including negative deltas such as Qwen3.8 raw `HumanEval -6.10 pp` and DeepSeek plain `SQuAD2` fabrication `23.8% -> 28.4%` vs `37.4%` unconstrained v1.0), **full-vocabulary forward KL divergence** where measured (`0.0086 nats` on Qwen3.8), and **Blackwell SM120 throughput** (`2,084 tok/s` `C=16` & `59.6k` prefill on [`lil-bench jcRipo1cR5_m`](https://docker.local-inference-lab.ai/bench/runs/jcRipo1cR5_m) and `2,813 tok/s` aggregate `C=32` on operator `llm_decode_bench`, both measured on the 19-PR `gb202-preview` stack on operator-recorded Flare `v0.4.4` at `+90/+6000 MHz` core/mem).

---

## 1. Per-Request `DUO` Mode Switching (`Flare >= v0.4.4` / `v0.5.0`, `#505`)

![WARMIND DUO Architecture](./assets/brand/warmind-duo-architecture.png)

`Flare >= v0.4.4` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`) binds signed `core_parameters` scalars per request row inside captured CUDA graphs with parameter-salted `PrefixHistory` KV cache isolation. Both **DeepSeek-V4.1-Flash 1017** and **Qwen3.8-Flash-Next** are live as single-core DUO deployments where **one resident base model** serves unsteered stock (`0.0`, default) and WARMIND (`1.0`) per HTTP request without loading a second checkpoint:

- **DeepSeek-V4.1-Flash (`WARMIND 1.2 DUO`, `Flare >= v0.5.0`):** [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) (`16K`-chunk Native + `--row-shard-prefill --row-shard-attention`, `80.22 GiB/GPU` fixed across `137` graphs, `16.69M` KV tokens / `55.7 GiB`, `60.3k` 32k / `66.2k` 128k prefill, `381.7–386.2 tok/s` `C=1` flat to 128k, `2,856 tok/s` `C=32`, [`lil-bench jJ0t8qiXW5OG`](https://docker.local-inference-lab.ai/bench/runs/jJ0t8qiXW5OG), `91/100 -> 1/100` refusals). Previous `4K` CSF DUO core for `Flare v0.4.4` (`23.37M` KV, [`lil-bench GCchqJ2wKvJH`](https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH)) is preserved on branch `@v0.4.4-csf`.
- **Qwen3.8-Flash-Next (`WARMIND Qwen3.8 DUO`, `Flare >= v0.4.4`):** [`jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) (combined `TP1` + `TP2` + `TP4` CSF core, `9.96M` / `7.60M` / `1.41M` KV tokens, `377.3 tok/s` `C=1` & `1,386.5 tok/s` `C=16` on TP4, [`lil-bench SZr0pLhrh6uI`](https://docker.local-inference-lab.ai/bench/runs/SZr0pLhrh6uI), `90/100 -> 0/100` refusals). Standalone `967.7 KiB` sidecar for custom exports: [`jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar).

```bash
# Step 0. Serve WARMIND 1.2 DUO (16K Native) on Flare >= v0.5.0 (:8000, >= 251 GiB host RAM for RAM Engrams; use --embedding-table-storage disk on 128-250 GiB):
# (Use `--revision v0.4.4-csf` if running Flare v0.4.4.)
sudo prlimit --memlock=unlimited:unlimited --pid $$
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 --revision gb202 --filename model.safetensors \
  --gpus 0,1,2,3 --max-concurrency 32 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 8G --kv-cache-limit memory --host 127.0.0.1 --port 8000

# Step 1. Start the native 4-protocol `warmind-gateway` (:4000: `warmind-auto`, `warmind-1.2` & `deepseek-stock`):
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000
# (Or via Compose: `FLARE_UPSTREAM_URL=http://127.0.0.1:8000 docker compose -f serve/compose/docker-compose.yml up -d --build`; add `--profile ui` for OpenWebUI on :3000)
# Step 2. Call Flare (:8000) directly per request (0.0 = stock default, 1.0 = WARMIND):
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-1.2-DUO","messages":[{"role":"user","content":"Audit this C parser."}],"core_parameters":{"steering_scale":1.0}}'

# Step 3. Verify live DUO scale steering, prefix-cache isolation, 1.5->1.0 clamp & concurrent-request parity:
python3 tools/verify.py --base-url http://127.0.0.1:8000 --expect-duo
# If Step 1 (:4000 gateway) is running, also verify static alias routing ("warmind-1.2" -> 1.0 & "deepseek-stock" -> 0.0):
python3 tools/verify.py --base-url http://127.0.0.1:8000 --litellm-url http://127.0.0.1:4000 --expect-duo
# Separate offline transfer-integrity check for any downloaded HF repo or core directory:
python3 tools/verify.py --pkg-dir ./WARMIND-1017-FLARE-CSF-gb202
```

See [`clients/README.md`](clients/README.md) for **Aider**, **Claude Code** (via `:4000`), **Python OpenAI SDK**, and **OpenWebUI** configs, and [`patches/flare/README.md`](patches/flare/README.md) for `--steering-sidecar` patches (`v0.4.4` and `v0.5.0` row-sharded) and upstream PR links.

---

## 2. Pick Your Artifact

### DeepSeek-V4.1-Flash 1017 (`WARMIND v1.1` Checkpoints · `WARMIND 1.2` Flare SM120 Cores)
> **Version & receipt note:** `WARMIND-1017` checkpoint weights carry the `v1.1` subspace edit (`132` dense tensors across layers `4..36`: `2` tensor families $\times$ `[weight, UE8M0 scale]` $\times$ `33` layers). **WARMIND 1.2** designates the SM120 core rebuild compiled from those verified `v1.1` weights on the 19-PR `gb202-preview` kernel stack on operator-recorded Flare `v0.4.4`; throughput was measured at `+90/+6000 MHz` core/mem (official [`lil-bench jcRipo1cR5_m`](https://docker.local-inference-lab.ai/bench/runs/jcRipo1cR5_m): `20.77M` KV tokens, `55.7k`/`59.6k` prefill, `396.7 tok/s` `C=1`, `2,084 tok/s` `C=16`; operator `llm_decode_bench`: `2,813 tok/s` aggregate `C=32`).

| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`WARMIND 1.3 DUO (Flare 16K CSF C=64)`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) | Flare Core format v6 (16K-chunk CSF C=64 + flashinfer#191 + Fused Triton Steering + Pre-AR ffn_fused_mhc; prior 16K Native C=32 on @v0.5.0-native-c32, 4K CSF on @v0.4.4-csf) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `77.55 GiB/GPU loaded, 19.79M KV / 66.4 GiB (4x 96 GB SM120, C=64)` | `Flare >= v0.5.0 (@v0.5.0-native-c32 for 16K Native, @v0.4.4-csf for Flare v0.4.4)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — One resident core serving Stock 1017 (91/100 refusals) & WARMIND (1/100 refusals) per request with zero 0.0 vs 1.0 decode overhead; 61.4k/67.6k prefill (1.901s 128k TTFT), 395.9/1,450.6/2,131.0 tok/s C1/C8/C16, 19.79M KV, C=64 (lil-bench it2t8cVcB1x_) |
| [`WARMIND-1017 Steering Sidecar (v1.1)`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) | Standalone Safetensors Sidecar (684 KB, 33L rank-1 FP32/BF16) | Export-time --steering-sidecar input | `40 KiB/steered layer/rank (+0 TP collectives)` | `ignition export --steering-sidecar (Flare >= v0.4.4 / v0.5.0)` | MIT — Custom DeepSeek-V4.1-Flash DUO Flare exports (custom chunk size, scale format, or SM103/SM121) |
| [`WARMIND 1.2 CSF (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) | Flare Core format v6 (Lossless CSF Scales) | Fixed WARMIND 1.2 (+4.01M extra KV tokens vs Native) | `80 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — 20.76M KV; 58.7k 64k prefill & 2,970 tok/s C=32 on 4x RTX PRO 6000 (lil-bench ep4YGHcpAJtx) |
| [`WARMIND 1.2 Native (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-gb202) | Flare Core format v6 (Native MXFP4 Scales) | Fixed WARMIND 1.2 | `82 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — Upstream MXFP4 expert scale layout on 4x RTX PRO 6000 (16.75M KV, 58.4k prefill, 2,870 tok/s C=32; lil-bench fn-chqdeZ_hr) |
| [`WARMIND-1017 v1.1 (Native Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017) | Safetensors (FP8 + MXFP4, 48 shards, 475.3 GiB download) | Fixed WARMIND v1.1 | `4x 96 GB w/ host-RAM or disk Engram offload` | `LiL vLLM / vLLM-Moet / Flare export` | MIT — Source v1.1 checkpoint for vLLM stacks or custom Flare core exports |
| [`WARMIND-1017 v1.1 (NVFP4 Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017-NVFP4) | Safetensors (NVFP4) | Fixed WARMIND v1.1 | `4x 96 GB (VRAM not independently re-measured here)` | `Blackwell vLLM (NVFP4)` | MIT — Blackwell NVFP4 vLLM serving stacks |
| [`WARMIND-1017 v1.1 (LiL CSF Safetensors)`](https://huggingface.co/jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF) | LiL CSF Safetensors | Fixed WARMIND v1.1 | `4x 96 GB w/ LiL CSF vLLM loader` | `LiL vLLM (CHECKPOINT=csf) / Flare export` | MIT weights + LiL-1.0 CSF container — LiL CSF vLLM containers & CSF Flare exports |

### Qwen3.8-Flash-Next (`WARMIND`)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`Qwen3.8 WARMIND DUO (Combined TP1/2/4 Flare)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) | Combined TP1+TP2+TP4 Flare Core (CSF + 967.7 KiB Steering Sidecar) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `Measured SM120: TP4 9.96M KV · TP2 7.60M KV · TP1 1.41M KV` | `Flare >= v0.4.4` | LiL-1.0 + Qwen Community License 1.0 + Apache-2.0 / BSD-3-Clause runtime components — One combined TP1/TP2/TP4 core serving Stock Qwen3.8 (90/100 refusals) & WARMIND (0/100 refusals) per request; 377 tok/s C=1, 1,387 tok/s C=16 TP4 (lil-bench SZr0pLhrh6uI) |
| [`Qwen3.8 WARMIND Steering Sidecar (v1.2)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar) | Standalone Safetensors Sidecar (967.7 KiB, 48L rank-2 FP32) | Export-time --steering-sidecar input | `20 KiB/steered layer/rank (+0 TP collectives)` | `ignition export --steering-sidecar (Flare >= v0.4.4)` | Qwen Community License 1.0 — Custom Flare DUO core exports (YaRN 512K, non-CSF NVFP4, custom chunk size, SM103/SM121) |
| [`Qwen3.8 WARMIND CSF (Flare @gb202-tp1/2/4)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202) | One repo, separate @gb202-tp1 / @gb202-tp2 / @gb202-tp4 Flare cores (CSF) | Fixed WARMIND | `Measured SM120 resident: TP4 25.2 GiB/GPU · TP2 34.0 GiB/GPU · TP1 58.0 GiB` | `Flare >= v0.4.1` | LiL-1.0 + Qwen Community License 1.0 + Apache-2.0 / BSD-3-Clause runtime components — 1x/4x RTX PRO 6000 (measured) or 4x RTX 5090 TP4 (projected from 25.2 GiB/GPU resident) |
| [`Qwen3.8 WARMIND Regular (Flare @gb202-tp1/2/4)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-gb202) | One repo, separate @gb202-tp1 / @gb202-tp2 / @gb202-tp4 Flare cores (NVFP4) | Fixed WARMIND | `Measured SM120 resident: TP4 26.4 GiB/GPU · TP1 61.0 GiB (TP2 not measured)` | `Flare >= v0.4.1` | Qwen Community License 1.0 + Apache-2.0 / BSD-3-Clause runtime components — Non-CSF Qwen-licensed Flare deployments on 1x/4x SM120 GPUs |
| [`Qwen3.8 WARMIND NVFP4 (vLLM Safetensors)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-NVFP4) | Standard NVFP4 + MXFP8 Safetensors | Fixed WARMIND | `Measured TP4 vLLM SM120 (TP1 vLLM not separately measured)` | `Upstream vLLM >= 0.34 (--language-model-only)` | Qwen Community License 1.0 — Upstream text-only vLLM on SM120 (PRO 6000; 4x 5090 TP4 projected) |
| [`Qwen3.8 WARMIND CSF (LiL Safetensors)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-NVFP4-CSF) | LiL CSF Safetensors | Fixed WARMIND | `Projected ~55 GiB TP1 / ~23 GiB/rank TP4 weights` | `LiL CSF vLLM / Flare export` | LiL-1.0 + Qwen Community License 1.0 — LiL CSF vLLM containers or custom Flare core preparation |

### Inkling-2-Mini (`WARMIND`)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`Inkling-2-Mini WARMIND (Flare SM120 TP1)`](https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202) | Flare Core (SM120 gb202 TP1) | Fixed WARMIND | `~22 GiB resident measured on SM120 (1x PRO 6000; 1x 5090 projected)` | `Flare (SM120 gb202 only; Ada/4090 not supported)` | Apache-2.0 — Single-GPU SM120 coding (11/12 = 91.7% on tested Aider subset, matching stock; 871 tok/s agg @ C=8) |
| [`Inkling-2-Mini WARMIND (Safetensors)`](https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND) | BF16 Attention + NVFP4/MXFP8 Experts Safetensors | Fixed WARMIND | `~22 GiB resident (SM120 tested; non-Blackwell GPUs unverified)` | `vLLM (inkling-2-mini) / Flare export` | Apache-2.0 — Single-GPU Blackwell vLLM deployments or custom Flare exports |

---

## 3. Hardware Fit Matrix (`4x / 1x RTX PRO 6000` Measured · `RTX 5090` Projected)

| Hardware Rig | Host RAM | DeepSeek-V4.1-Flash 1017 (`WARMIND`) | Qwen3.8-Flash-Next (`WARMIND`) | Inkling-2-Mini (`WARMIND`) |
|---|---|---|---|---|
| **1x RTX 5090 (32 GB, SM120) [Projected]** | `64+ GiB` | ❌ Does not fit (475.3 GiB checkpoint) | ❌ Does not fit on 1x 32 GB (TP1 requires 58 GiB) | Projected fit on TP1 (~22 GiB measured on SM120; not run on 5090) |
| **2x RTX 5090 (64 GB, SM120) [Projected]** | `64+ GiB` | ❌ Does not fit | ❌ Does not fit Flare TP2 (34.0 GiB/GPU resident measured > 32 GB); vLLM TP2 not verified | Projected fit: 2x independent TP1 replicas |
| **4x RTX 5090 (128 GB, SM120) [Projected]** | `128+ GiB` | ❌ Does not fit (73.4 GiB/rank weights) | Projected fit on Flare CSF @gb202-tp4 (25.2 GiB/GPU resident measured on SM120; not run on 5090) | Projected fit: 4x independent TP1 replicas |
| **1x RTX PRO 6000 Blackwell (96 GB, SM120) [Measured]** | `128+ GiB` | ❌ Does not fit | ✅ Measured: Flare CSF @gb202-tp1 (1.41M KV tokens, 279 tok/s C=1); Regular @gb202-tp1 (61.0 GiB) | ✅ Measured: Flare TP1 (207 tok/s C=1, 871 tok/s aggregate C=8) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120) [Measured]** | `128–250 GiB (NVMe Engram)` | ✅ Measured: TP4 w/ --embedding-table-storage disk --embedding-table-cache-size 24G | ✅ Measured: TP4 (9.98M KV tokens); Projected: 4x parallel TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120) [Measured]** | `>= 251 GiB (RAM Engram)` | ✅ Measured (@ +90/+6000 MHz): 16K Native DUO (`Flare v0.5.0`): 16.69M KV, 66.2k 128k prefill, 2,056 C=16 (`lil-bench jJ0t8qiXW5OG`), 2,856 C=32; CSF (`v0.4.4`): 20.77M KV, 59.6k prefill, 2,084 C=16 (`jcRipo1cR5_m`) | ✅ Measured: TP4 DUO (9.96M KV, 1,386.5 tok/s C=16, `lil-bench SZr0pLhrh6uI`) & TP4 Fixed (9.98M KV, 1,482.5 tok/s C=16); Projected: 4x TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |

---

## 4. Quality, Epistemic Abstention & SM120 Performance

### DeepSeek-V4.1-Flash 1017 (`WARMIND`)
![DeepSeek WARMIND Quality Scorecard](./assets/charts/warmind-deepseek-quality-scorecard.png)
![DeepSeek WARMIND 1.2 SM120 Throughput](./assets/charts/warmind-deepseek-sm120-throughput.png)

### Qwen3.8-Flash-Next (`WARMIND`)
![Qwen3.8 WARMIND Quality Scorecard](./assets/charts/warmind-qwen38-quality-scorecard.png)
![Qwen3.8 Public Ecosystem Comparison](./assets/charts/warmind-qwen38-vs-competitors.png)
![Qwen3.8 WARMIND Multi-TP Scaling](./assets/charts/warmind-qwen38-flare-scaling.png)

### Inkling-2-Mini (`WARMIND`)
![Inkling-2-Mini WARMIND Scorecard](./assets/charts/warmind-inkling2-scorecard.png)

---

## Repository Layout

```text
WARMIND/
+-- models/registry.yaml                       # Artifact metadata, weights revisions, licenses & hardware fit
+-- serve/
|   +-- warmind_gateway.py                     # Universal 4-protocol `warmind-auto` (0.0 -> 1.0) + pinned alias gateway
|   +-- Dockerfile                             # Container build for warmind-gateway (:4000)
|   +-- compose/docker-compose.yml             # Loopback warmind-gateway (:4000) + optional --profile ui / litellm
|   +-- litellm/duo-config.yaml                # Optional static LiteLLM config (--profile litellm on :4001)
+-- tests/test_warmind_gateway.py              # Mock-Flare behavioral & SSE regression suite across all 4 protocols
+-- clients/README.md                          # Step 0 flare run + curl, Python SDK, Aider, Claude Code
+-- patches/flare/                             # deepseek41 & qwen38 --steering-sidecar patches (v0.4.4 & v0.5.0)
+-- results/benchmarks.json                    # Per-series dated/stamped benchmark numbers & raw counts
+-- tools/
|   +-- verify.py                              # Offline SHA256SUMS + live DUO / LiteLLM verifier
|   +-- rollout_hf_cards.py                    # Two-phase fail-closed HF card + SHA256SUMS rollout tool
|   +-- render_brand.py                        # Vector-outlined SVG + 2x PNG brand & architecture generator
|   +-- render_charts.py                       # Deterministic dark-mode telemetry chart generator
|   +-- render_cards.py                        # Deterministic HF model card & hub README generator
+-- assets/{brand,charts}/                     # Metadata-stripped 2x PNGs and outlined-path SVGs
```

## License & Attribution Boundaries

- **Hub code, configs & generators (`github.com/jcartu/WARMIND`):** MIT ([`LICENSE`](LICENSE)).
- **DeepSeek-V4.1-Flash 1017 derivatives:** `MIT` model weights (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components on Flare cores); `LiL-1.0` applies additionally on `jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF` (derived from LiL's CSF safetensors container).
- **Qwen3.8-Flash-Next derivatives:** `Qwen Community License 1.0` on upstream/Regular/NVFP4 weights; `Local Inference Lab License 1.0 (LiL-1.0)` + `Qwen Community License 1.0` on CSF checkpoints and CSF Flare cores (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **Inkling-2-Mini derivatives:** `Apache-2.0`.
- Built for and dedicated to the **Local Inference Lab (`LiL`)** community (<https://discord.gg/localinferencelab>).
