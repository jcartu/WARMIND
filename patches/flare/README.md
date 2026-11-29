# Flare `--steering-sidecar` Recipe Patches (`Flare >= v0.4.4`)

Runtime scalar `core_parameters` support (`ValueSource::CORE_PARAMETER`, OpenAI request validation, per-row graph binding, finite range clamping, and parameter-salted `PrefixHistory` KV cache isolation) is implemented and CPU-verified upstream in [`NVIDIA/hyperflare-inference >= v0.4.4`](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.4.4) ([`#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`; live GPU DUO serving evidence runs through `tools/verify.py --expect-duo` once the DUO core export completes).

Zero changes to `flare` / `helios` are required. Both independent patches below apply cleanly onto `local-inference-lab/hyperflare-recipes` at publicly reachable commit **`f5ba13d9cfed6b68c10e5b21d7f78e318268d112`** (apply onto separate worktrees per family rather than stacking both at once):

| Patch File | Target Recipe | Public Base Commit (`local-inference-lab/hyperflare-recipes`) | Scope & Notes |
|---|---|---|---|
| [`deepseek41-steering-sidecar-v044.patch`](deepseek41-steering-sidecar-v044.patch) | `deepseek41` (`DeepSeek-V4.1-Flash-1017`) | `f5ba13d9cfed6b68c10e5b21d7f78e318268d112` | Bundles `recipes/deepseek41/steering.py` (`core_parameters.steering_scale` in `[0.0, 1.0]`, default `0.0`; in [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar), `warmind-v1.1-orth4c-steering.safetensors` is `684,060 bytes`, SHA-256 `68551f9b8deca315d0c23f31519f69e240d0d4bf0459676add70762635d86a2d`) together with the SM120 `hyperflare-recipes#90` hardening PR. |
| [`qwen38-steering-sidecar-v044.patch`](qwen38-steering-sidecar-v044.patch) | `qwen38` (`Qwen3.8-Flash-Next`) | `f5ba13d9cfed6b68c10e5b21d7f78e318268d112` | Adds `recipes/qwen38/steering.py` (48 attention output writers, rank-2 projection sidecar) and 29 CPU unit tests in `tests/recipes/test_qwen38_steering_sidecar.py` + `test_qwen38_bootstrap.py` (export in progress; no public Qwen3.8 DUO core published yet). |

## Applying & Verifying Against Public `f5ba13d9`

```bash
PATCH_DIR="$(pwd)/patches/flare"   # run from the root of your WARMIND clone
git clone https://github.com/local-inference-lab/hyperflare-recipes.git /tmp/hyperflare-recipes
cd /tmp/hyperflare-recipes
git switch --detach f5ba13d9cfed6b68c10e5b21d7f78e318268d112

# Verify both independent patches against f5ba13d9:
git apply --check "$PATCH_DIR/deepseek41-steering-sidecar-v044.patch"
git apply --check "$PATCH_DIR/qwen38-steering-sidecar-v044.patch"

# Apply Qwen3.8 patch into your export virtualenv and run the 29 CPU unit tests:
git apply "$PATCH_DIR/qwen38-steering-sidecar-v044.patch"
uv pip install -e /tmp/hyperflare-recipes
pytest -q tests/recipes/test_qwen38_steering_sidecar.py tests/recipes/test_qwen38_bootstrap.py
```

## Exporting a DUO Core (`ignition export` in the Patched Recipe Venv)

```bash
# With the patched /tmp/hyperflare-recipes installed editable (`uv pip install -e /tmp/hyperflare-recipes`):
ignition export /path/to/unmodified-stock-checkpoint \
  --steering-sidecar /path/to/warmind-v1.1-orth4c-steering.safetensors \
  --output /path/to/output-duo-core
```
