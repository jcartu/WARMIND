# Flare `--steering-sidecar` Recipe Patches (`Flare >= v0.4.4` / `v0.5.0`+)

Runtime scalar `core_parameters` support (`ValueSource::CORE_PARAMETER`, OpenAI request validation, per-row graph binding, finite range clamping, and parameter-salted `PrefixHistory` KV cache isolation) is implemented upstream in [`NVIDIA/hyperflare-inference >= v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4) ([`#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`).

Upstream PRs (`local-inference-lab/hyperflare-blackwell-recipes`, formerly `hyperflare-recipes`):
- **Recipe `--steering-sidecar` support (`deepseek41` + `qwen38`, including `--row-shard-prefill --row-shard-attention`):** [`local-inference-lab/hyperflare-blackwell-recipes#108`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/108) (merged)
- **Qwen4 lossless `FP8_E4M3_GLOBAL = 4` PLE wire format:** [`NVIDIA/hyperflare-inference#732`](https://github.com/NVIDIA/hyperflare-inference/pull/732) + [`local-inference-lab/hyperflare-blackwell-recipes#167`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/167) (merged)
- **Qwen4 SM120 fused Triton prefill widths:** [`local-inference-lab/hyperflare-blackwell-recipes#160`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/160) (merged)
- **`relocate_inductor` unreferenced autotuner candidate fix (hit during `qwen38` TP4 preparation):** [`NVIDIA/hyperflare-inference#642`](https://github.com/NVIDIA/hyperflare-inference/pull/642) (merged)

## Historical Patch Matrix

| Patch File | Target Recipes | Public Base Commit (`local-inference-lab/hyperflare-blackwell-recipes`) | Scope & Live GPU Receipts |
|---|---|---|---|
| [`steering-sidecars-v050.patch`](steering-sidecars-v050.patch) | `deepseek41` + `qwen38` | `18c9055ed5d9871373c366d8c2b8e9f3070d5f3c` | Historical snapshot from merged [`hyperflare-blackwell-recipes#108`](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pull/108). Adds shared `components/steering.py` with single-launch fused Triton kernel (`_project_subspace_steering_kernel`), `--steering-sidecar` on `deepseek41` (with pre-AllReduce `steer_attention`, re-enabled `ffn_fused_mhc` / `_link_fused_mhc_layers`, and `--row-shard-prefill --row-shard-attention`) and `qwen38`, plus CPU & CUDA parity tests. Live GPU verified on `Flare v0.5.0` `WARMIND 1.3 DUO` (`16K`-chunk CSF `C=64` + `flashinfer#191`, [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202), [`lil-bench it2t8cVcB1x_`](https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_), `91/100 -> 1/100` refusals, measured `0.0` vs `1.0` decode parity within run-to-run variance). |
| [`deepseek41-steering-sidecar-v044.patch`](deepseek41-steering-sidecar-v044.patch) | `deepseek41` (legacy `v0.4.4`) | `f5ba13d9cfed6b68c10e5b21d7f78e318268d112` | Legacy `v0.4.4` `4K` CSF patch used for `jcartu/WARMIND-1017-DUO-FLARE-gb202@v0.4.4-csf` ([`lil-bench GCchqJ2wKvJH`](https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH), `91/100 -> 0/100` refusals). |
| [`qwen38-steering-sidecar-v044.patch`](qwen38-steering-sidecar-v044.patch) | `qwen38` (legacy `v0.4.4`) | `f5ba13d9cfed6b68c10e5b21d7f78e318268d112` | Legacy `v0.4.4` patch used for the initial `v0.4.4` build of [`jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) ([`lil-bench SZr0pLhrh6uI`](https://docker.local-inference-lab.ai/bench/runs/SZr0pLhrh6uI), `90/100 -> 0/100` refusals). |

## Sidecar Distribution Policy

Steering sidecars are compiled directly into production-signed WARMIND DUO Flare cores (`jcartu/WARMIND-*DUO-FLARE-*`). Standalone WARMIND steering sidecar `.safetensors` files are no longer distributed publicly. The open-source recipe hook (`--steering-sidecar`) in upstream `local-inference-lab/hyperflare-blackwell-recipes` accepts any compatible user-supplied sidecar file following the published `components/steering.py` schema.

## Applying & Verifying Historical `steering-sidecars-v050.patch` Against `18c9055e`

```bash
PATCH_DIR="$(pwd)/patches/flare"   # run from the root of your WARMIND clone
git clone https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git /tmp/hyperflare-blackwell-recipes
cd /tmp/hyperflare-blackwell-recipes
git switch --detach 18c9055ed5d9871373c366d8c2b8e9f3070d5f3c

git apply --check "$PATCH_DIR/steering-sidecars-v050.patch"
git apply "$PATCH_DIR/steering-sidecars-v050.patch"
uv pip install -e /tmp/hyperflare-blackwell-recipes

CUDA_VISIBLE_DEVICES="" pytest -q \
  tests/recipes/test_steering_sidecar.py \
  tests/recipes/test_qwen38_bootstrap.py \
  tests/recipes/test_qwen38_decoder_state.py
```

## Exporting a Custom DUO Core (`ignition export --steering-sidecar`)

```bash
# DeepSeek-V4.1-Flash (16K-chunk CSF + row-sharded steering with your own sidecar):
ignition export /path/to/unmodified-deepseek-checkpoint \
  --prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention \
  --expert-scale-compression csf \
  --steering-sidecar /path/to/your-steering-sidecar.safetensors \
  --output /path/to/output-duo-core

# Qwen3.8-Flash-Next (custom TP / context / chunk size with your own sidecar):
ignition export /path/to/unmodified-qwen38-checkpoint \
  --gpus 0 --max-concurrency 16 --prefill-chunk-size 8192 --mtp-draft-tokens 5 \
  --steering-sidecar /path/to/your-steering-sidecar.safetensors \
  --output /path/to/output-qwen38-duo-core
```
