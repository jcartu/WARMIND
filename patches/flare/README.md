# Flare `--steering-sidecar` Recipe Patches (`Flare >= v0.4.4` / `v0.5.0`+)

Runtime scalar `core_parameters` support (`ValueSource::CORE_PARAMETER`, OpenAI request validation, per-row graph binding, finite range clamping, and parameter-salted `PrefixHistory` KV cache isolation) is implemented upstream in [`NVIDIA/hyperflare-inference >= v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4) ([`#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`).

Upstream PRs:
- **Recipe `--steering-sidecar` support (`deepseek41` + `qwen38`, including `--row-shard-prefill --row-shard-attention`):** [`local-inference-lab/hyperflare-recipes#108`](https://github.com/local-inference-lab/hyperflare-recipes/pull/108)
- **Qwen4 lossless `FP8_E4M3_GLOBAL = 4` PLE wire format:** [`NVIDIA/hyperflare-inference#732`](https://github.com/NVIDIA/hyperflare-inference/pull/732) + [`local-inference-lab/hyperflare-recipes#167`](https://github.com/local-inference-lab/hyperflare-recipes/pull/167)
- **Qwen4 SM120 fused Triton prefill widths:** [`local-inference-lab/hyperflare-recipes#160`](https://github.com/local-inference-lab/hyperflare-recipes/pull/160)
- **`relocate_inductor` unreferenced autotuner candidate fix (hit during `qwen38` TP4 preparation):** [`NVIDIA/hyperflare-inference#642`](https://github.com/NVIDIA/hyperflare-inference/pull/642)

## Patch Matrix

| Patch File | Target Recipes | Public Base Commit (`local-inference-lab/hyperflare-recipes`) | Scope & Live GPU Receipts |
|---|---|---|---|
| [`steering-sidecars-v050.patch`](steering-sidecars-v050.patch) | `deepseek41` + `qwen38` | `18c9055ed5d9871373c366d8c2b8e9f3070d5f3c` | Snapshot from [`hyperflare-recipes#108`](https://github.com/local-inference-lab/hyperflare-recipes/pull/108). Adds shared `components/steering.py` with single-launch fused Triton kernel (`_project_subspace_steering_kernel`), `--steering-sidecar` on `deepseek41` (with pre-AllReduce `steer_attention`, re-enabled `ffn_fused_mhc` / `_link_fused_mhc_layers`, and `--row-shard-prefill --row-shard-attention`) and `qwen38`, plus CPU & CUDA parity tests. Live GPU verified on `Flare v0.5.0` `WARMIND 1.3 DUO` (`16K`-chunk CSF `C=64` + `flashinfer#191`, [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202), [`lil-bench it2t8cVcB1x_`](https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_), `91/100 -> 1/100` refusals, zero `0.0` vs `1.0` decode delta). For post-`#155` `qwen38` (`d248db65`), see [`qwen38-steering-sidecar-with155.patch`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202/blob/main/qwen38-steering-sidecar-with155.patch). |
| [`deepseek41-steering-sidecar-v044.patch`](deepseek41-steering-sidecar-v044.patch) | `deepseek41` (legacy `v0.4.4`) | `f5ba13d9cfed6b68c10e5b21d7f78e318268d112` | Legacy `v0.4.4` `4K` CSF patch used for `jcartu/WARMIND-1017-DUO-FLARE-gb202@v0.4.4-csf` ([`lil-bench GCchqJ2wKvJH`](https://docker.local-inference-lab.ai/bench/runs/GCchqJ2wKvJH), `91/100 -> 0/100` refusals). |
| [`qwen38-steering-sidecar-v044.patch`](qwen38-steering-sidecar-v044.patch) | `qwen38` (legacy `v0.4.4`) | `f5ba13d9cfed6b68c10e5b21d7f78e318268d112` | Legacy `v0.4.4` patch used for the initial `v0.4.4` build of [`jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) ([`lil-bench SZr0pLhrh6uI`](https://docker.local-inference-lab.ai/bench/runs/SZr0pLhrh6uI), `90/100 -> 0/100` refusals). |

## Standalone Steering Sidecars

- **Qwen4-35B-A3B (`612,500 bytes` / `598.1 KiB`, 37 layers `layers.3..39` rank-2, Apache-2.0):** [`jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar) (`warmind-qwen4-v1-steering.safetensors`, SHA-256 `9b8ea28736e863006c49b29b36c2bda3752cbcce6db0f2ee34b228aeb68a9dc6`)
- **DeepSeek-V4.1-Flash 1017 (`684,060 bytes`, 33 layers `layers.4..36` rank-1, MIT):** [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) (`warmind-v1.1-orth4c-steering.safetensors`, SHA-256 `68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`)
- **Qwen3.8-Flash-Next (`990,928 bytes` / `967.7 KiB`, 48 layers `layers.0..47` rank-2, Qwen Community License 1.0):** [`jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar) (`warmind-qwen38-v1.2-steering.safetensors`, SHA-256 `ddda99179a3221379df7d60497348a84996f1b625877bd0b113066f29474d786`)

## Applying & Verifying Against Public `18c9055e` (`Flare v0.5.0`)

```bash
PATCH_DIR="$(pwd)/patches/flare"   # run from the root of your WARMIND clone
git clone https://github.com/local-inference-lab/hyperflare-recipes.git /tmp/hyperflare-recipes
cd /tmp/hyperflare-recipes
git switch --detach 18c9055ed5d9871373c366d8c2b8e9f3070d5f3c

git apply --check "$PATCH_DIR/steering-sidecars-v050.patch"
git apply "$PATCH_DIR/steering-sidecars-v050.patch"
uv pip install -e /tmp/hyperflare-recipes

CUDA_VISIBLE_DEVICES="" pytest -q \
  tests/recipes/test_steering_sidecar.py \
  tests/recipes/test_qwen38_bootstrap.py \
  tests/recipes/test_qwen38_decoder_state.py
```

## Exporting a DUO Core (`ignition export --steering-sidecar`)

```bash
# Qwen4-35B-A3B (requires unmerged Flare PR #732 + recipes#167 for lossless FP8 PLE, with the components/steering.py --steering-sidecar hook from recipes#108 applied to the Qwen4 recipe):
ignition export /path/to/unmodified-qwen4-checkpoint \
  --steering-sidecar /path/to/warmind-qwen4-v1-steering.safetensors \
  --output /path/to/output-qwen4-duo-core

# DeepSeek-V4.1-Flash (16K-chunk CSF + row-sharded steering):
ignition export /path/to/unmodified-deepseek-checkpoint \
  --prefill-chunk-size 16384 --row-shard-prefill --row-shard-attention \
  --expert-scale-compression csf \
  --steering-sidecar /path/to/warmind-v1.1-orth4c-steering.safetensors \
  --output /path/to/output-duo-core

# Qwen3.8-Flash-Next (custom TP / context / chunk size):
ignition export /path/to/unmodified-qwen38-checkpoint \
  --gpus 0 --max-concurrency 16 --prefill-chunk-size 8192 --mtp-draft-tokens 5 \
  --steering-sidecar /path/to/warmind-qwen38-v1.2-steering.safetensors \
  --output /path/to/output-qwen38-duo-core
```
