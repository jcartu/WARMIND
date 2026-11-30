![WARMIND](./assets/brand/warmind-hero-hub.png)

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202"><b>WARMIND 1.2 (DeepSeek)</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202"><b>WARMIND (Qwen3.8)</b></a> · <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>WARMIND (Inkling 2)</b></a> · <a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub & DUO Stack</b></a> · <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

**WARMIND** is an engineering suite of refusal-reduced local model checkpoints and compiled [Flare](https://github.com/NVIDIA/hyperflare-inference) SM120 runtime cores built for GPU systems engineers and the **Local Inference Lab (`LiL`)** community. Evaluation coverage varies by model family across shared source sets (paired 128-item = `4x32` R/B/U/A sealed vLLM split on Qwen3.8, plus Flare v0.4.1 comparisons against an operator-archived pre-edit stock baseline; paired TP4 sweeps on DeepSeek 1017; and `study-r2` subsets with per-model `4096`-token truncation exclusions on Inkling-2-Mini — all stamped per series in [`results/benchmarks.json`](results/benchmarks.json)). Every card reports **SQuAD 2.0 unanswerable epistemic abstention deltas**, **capability (and coding, where measured) benchmarks** (including negative deltas such as Qwen3.8 raw `HumanEval -6.10 pp` and DeepSeek plain `SQuAD2` fabrication `23.8% -> 28.4%` vs `37.4%` unconstrained v1.0), **full-vocabulary forward KL divergence** where measured (`0.0086 nats` on Qwen3.8), and **Blackwell SM120 throughput** (`2,084 tok/s` `C=16` & `59.6k` prefill on [`lil-bench jcRipo1cR5_m`](https://docker.local-inference-lab.ai/bench/runs/jcRipo1cR5_m) and `2,813 tok/s` aggregate `C=32` on operator `llm_decode_bench`, both measured on the 19-PR `gb202-preview` stack on operator-recorded Flare `v0.4.4` at `+90/+6000 MHz` core/mem).

---

## 1. Per-Request `DUO` Mode Switching (`Flare >= v0.4.4`, `#505`)

![WARMIND DUO Architecture](./assets/brand/warmind-duo-architecture.png)

`Flare >= v0.4.4` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`) binds signed `core_parameters` scalars per request row inside captured CUDA graphs with parameter-salted `PrefixHistory` KV cache isolation. On [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) (`73.16 GiB/GPU` fixed across `133` graphs, `23.37M` KV tokens / `80.4 GiB`, `2,866 tok/s` `C=32`, [`lil-bench GCchqJ2wKvJH`](https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH); the 684 KB sidecar tensors are compiled directly inside `model.safetensors` so `flare run` needs no runtime sidecar flag), **one resident base model on `:8000`** serves unsteered stock (`0.0`, default: `91/100` refusals) and WARMIND 1.2 (`1.0`: `0/100` refusals) per HTTP request without loading a second checkpoint:

```bash
# Step 0. Serve WARMIND 1.2 DUO on Flare >= v0.4.4 (:8000, >= 251 GiB host RAM for RAM Engrams; use --embedding-table-storage disk on 128-250 GiB):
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

See [`clients/README.md`](clients/README.md) for **Aider**, **Claude Code** (via `:4000`), **Python OpenAI SDK**, and **OpenWebUI** configs, and [`patches/flare/README.md`](patches/flare/README.md) for `--steering-sidecar` patches verified against public `local-inference-lab/hyperflare-recipes` commit `f5ba13d9cfed6b68c10e5b21d7f78e318268d112`.

---

## 2. Pick Your Artifact

### DeepSeek-V4.1-Flash 1017 (`WARMIND v1.1` Checkpoints · `WARMIND 1.2` Flare SM120 Cores)
> **Version & receipt note:** `WARMIND-1017` checkpoint weights carry the `v1.1` subspace edit (`132` dense tensors across layers `4..36`: `2` tensor families $\times$ `[weight, UE8M0 scale]` $\times$ `33` layers). **WARMIND 1.2** designates the SM120 core rebuild compiled from those verified `v1.1` weights on the 19-PR `gb202-preview` kernel stack on operator-recorded Flare `v0.4.4`; throughput was measured at `+90/+6000 MHz` core/mem (official [`lil-bench jcRipo1cR5_m`](https://docker.local-inference-lab.ai/bench/runs/jcRipo1cR5_m): `20.77M` KV tokens, `55.7k`/`59.6k` prefill, `396.7 tok/s` `C=1`, `2,084 tok/s` `C=16`; operator `llm_decode_bench`: `2,813 tok/s` aggregate `C=32`).

| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`WARMIND 1.2 DUO (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) | Flare Core format v6 (CSF + 684 KB Steering Sidecar) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `73.2 GiB/GPU fixed, 23.37M KV (4x 96 GB SM120)` | `Flare >= v0.4.4` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — One resident core serving Stock 1017 (91/100 refusals) & WARMIND 1.2 (0/100 refusals) per request; 23.37M KV, 2,866 tok/s C=32 (lil-bench GCchqJ2wKvJH) |
| [`WARMIND 1.2 CSF (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) | Flare Core format v6 (Lossless CSF Scales) | Fixed WARMIND 1.2 (+4.01M extra KV tokens vs Native) | `80 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — 20.76M KV; 58.7k 64k prefill & 2,970 tok/s C=32 on 4x RTX PRO 6000 (lil-bench ep4YGHcpAJtx) |
| [`WARMIND 1.2 Native (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-gb202) | Flare Core format v6 (Native MXFP4 Scales) | Fixed WARMIND 1.2 | `82 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components — Upstream MXFP4 expert scale layout on 4x RTX PRO 6000 (16.75M KV, 58.4k prefill, 2,870 tok/s C=32; lil-bench fn-chqdeZ_hr) |
| [`WARMIND-1017 v1.1 (Native Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017) | Safetensors (FP8 + MXFP4, 48 shards, 475.3 GiB download) | Fixed WARMIND v1.1 | `4x 96 GB w/ host-RAM or disk Engram offload` | `LiL vLLM / vLLM-Moet / Flare export` | MIT — Source v1.1 checkpoint for vLLM stacks or custom Flare core exports |
| [`WARMIND-1017 v1.1 (NVFP4 Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017-NVFP4) | Safetensors (NVFP4) | Fixed WARMIND v1.1 | `4x 96 GB (VRAM not independently re-measured here)` | `Blackwell vLLM (NVFP4)` | MIT — Blackwell NVFP4 vLLM serving stacks |
| [`WARMIND-1017 v1.1 (LiL CSF Safetensors)`](https://huggingface.co/jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF) | LiL CSF Safetensors | Fixed WARMIND v1.1 | `4x 96 GB w/ LiL CSF vLLM loader` | `LiL vLLM (CHECKPOINT=csf) / Flare export` | MIT weights + LiL-1.0 CSF container — LiL CSF vLLM containers & CSF Flare exports |

### Qwen3.8-Flash-Next (`WARMIND`)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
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
| **4x RTX PRO 6000 Blackwell (384 GB, SM120) [Measured]** | `>= 251 GiB (RAM Engram)` | ✅ Measured (19-PR stack @ +90/+6000 MHz): 20.77M KV; 59.6k prefill & 2,084 tok/s C=16 (lil-bench); 2,813 tok/s C=32 (llm_decode_bench) | ✅ Measured: TP4 (9.98M KV, 1,482.5 tok/s aggregate C=16); Projected: 4x TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |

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
+-- patches/flare/                             # deepseek41 & qwen38 --steering-sidecar patches (@ f5ba13d9)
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
