# Adapting and Re-Exporting Flare Cores for Different Blackwell SM Counts

This guide explains why a prebuilt Flare (`sm_120`) core can fail to boot on another Blackwell GPU with fewer Streaming Multiprocessors (SMs), how to inspect any core's compiled SM floor before running it, and how to re-export cores cleanly for your exact GPU (or cross-target lower SM counts from a larger-SM build machine).

---

## 1. Why Flare Bakes SM Count Into Compiled Cores

During `ignition export`, Flare captures static CUDA graphs (`prefill*`, `decode*`, `speculative*`, `mtp*`) whose Stream-K MXFP8 GEMMs, persistent MoE kernels, Lamport PCIe spin-barrier collectives, and cooperative Triton launches size their 1-CTA/SM grids directly against the exporting GPU's active SM count and record the resulting floor as `min_compute_sms` in the signed core metadata. At load time, Helios strictly enforces `min_compute_sms <= avail_sms` before launching any graph to prevent spin-barrier GPU deadlocks, and because those fixed grids and cooperative barriers are already compiled into the captured CUDA graph binaries, no `flare run` flag can shrink or override them at serve time.

**Portability rules across Blackwell GPUs:**

- **Upward compatible (`sm_120`):** A core exported on a lower-SM `sm_120` GPU (for example, RTX 5090 at `170 SMs` or RTX PRO 5000 at `110 SMs`) runs upward on any higher-SM `sm_120` GPU (such as RTX PRO 6000 at `188 SMs`) as long as VRAM fits.
- **Not downward compatible (`sm_120`):** A core exported on a higher-SM GPU (`188 SM` RTX PRO 6000) fails on a lower-SM GPU (`170 SM` RTX 5090 or `110 SM` RTX PRO 5000) whenever any captured graph records `min_compute_sms > device_sms`:
  ```text
  Error: graph prefill2048 requires at least 188 compute SMs, but device has 170 SMs
  ```
- **Separate compute capability (`sm_121`):** NVIDIA DGX Spark (`GB10`, `48 SMs`) is `sm_121` and is not binary-compatible with `sm_120` desktop/workstation cores in either direction. See [`docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md`](WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) for `sm_121` exports.

---

## 2. Blackwell GPU SM-Count Reference Table

| GPU Model | Die | Arch | Compute SMs | CUDA Cores | Memory | Portability Notes |
|---|---|---|---:|---:|---|---|
| **RTX PRO 6000 Blackwell** (Workstation / Server) | GB202 | `sm_120` | **188** | 24,064 | 96 GB GDDR7 ECC | Highest `sm_120` SM count; runs all `<= 188 SM` cores |
| **GeForce RTX 5090** | GB202 | `sm_120` | **170** | 21,760 | 32 GB GDDR7 | Requires `<= 170 SM` cores; cores built here also run upward on PRO 6000 |
| **RTX PRO 5000 Blackwell** | GB202 | `sm_120` | **110** | 14,080 | 48 GB / 72 GB GDDR7 ECC | Requires `<= 110 SM` cores; hits SM errors on `170` / `188 SM` cores |
| **GeForce RTX 5080** | GB203 | `sm_120` | **84** | 10,752 | 16 GB GDDR7 | Requires `<= 84 SM` cores |
| **RTX PRO 4500 Blackwell** | GB203 | `sm_120` | **82** | 10,496 | 32 GB GDDR7 ECC | Requires `<= 82 SM` cores |
| **RTX PRO 4000 Blackwell** | GB203 | `sm_120` | **70** | 8,960 | 24 GB GDDR7 ECC | Requires `<= 70 SM` cores |
| **GeForce RTX 5070 Ti** | GB203 | `sm_120` | **70** | 8,960 | 16 GB GDDR7 | Requires `<= 70 SM` cores |
| **NVIDIA DGX Spark (GB10)** | GB10 | `sm_121` | **48** | 6,144 | 128 GB LPDDR5x unified | Separate `sm_121` target; always export on GB10 |

Verify your own GPU's exact SM count and compute capability:

```bash
python3 -c 'import torch; [print(f"GPU {i}: {torch.cuda.get_device_name(i)} | cc {p.major}.{p.minor} | {p.multi_processor_count} SMs | {p.total_memory/1024**3:.1f} GiB") for i in range(torch.cuda.device_count()) for p in [torch.cuda.get_device_properties(i)]]'
```

---

## 3. Inspect a Core's SM Requirements Before Running

Check every compiled graph's `min_compute_sms` and `max_cluster_size` in any local or cached Flare core with `flare inspect`. For a signed core with its `publisher.json` (pass `--deployment gb202-tp2` if the core contains multiple deployments):

```bash
flare inspect /path/to/model.safetensors --deployment gb202-tp2 --json --all \
  --publisher-keys ./publisher.json | python3 -c '
import json, sys
doc = json.load(sys.stdin)
for rank in doc.get("ranks", []):
    graphs = rank.get("execution_graphs") or (rank.get("graphs") if isinstance(rank.get("graphs"), list) else [])
    max_sm = max((g.get("min_compute_sms") or 0) for g in graphs) if graphs else 0
    top = sorted(
        [(g.get("min_compute_sms") or 0, g.get("max_cluster_size") or 0, g.get("name")) for g in graphs if (g.get("min_compute_sms") or 0) > 0],
        reverse=True,
    )[:10]
    rk = rank.get("rank")
    dep = rank.get("deployment", "default")
    print(f"rank {rk} ({dep}): max min_compute_sms={max_sm} across {len(graphs)} graphs")
    for sm, cl, name in top:
        print(f"  {name:20s} min_compute_sms={sm:3d}  max_cluster_size={cl}")
'
```

If you do not have `publisher.json` locally yet, replace `--publisher-keys ./publisher.json` with `--unverified` (`flare inspect --unverified --graphs --json /path/to/model.safetensors`); the same Python snippet handles both JSON shapes.

To see the exact export flags recorded inside an existing core (`preparation.reproduction_args`):

```bash
flare inspect --unverified --all --json /path/to/model.safetensors | python3 -c '
import json, sys
doc = json.load(sys.stdin)
prep = doc.get("preparation") or (doc.get("deployments", [{}])[0].get("preparation", {}))
print(" ".join(prep.get("reproduction_args", [])))
'
```

---

## 4. Workflow A: Native Re-Export on Your Own Blackwell GPU(s)

The cleanest way for any owner of an RTX PRO 5000 (`110 SM`), RTX 5090 (`170 SM`), RTX PRO 4500 (`82 SM`), or RTX 5080 (`84 SM`) to adapt a Flare model is to run `ignition export` directly on your target card(s).

### Prerequisites

- Linux with NVIDIA driver supporting CUDA 13.x and Blackwell (`sm_120`), plus CUDA toolkit (`nvcc` / CUPTI)
- `flare` CLI installed (`>= v0.7.7` recommended)
- `uv` (`https://docs.astral.sh/uv/`) and Git
- System build packages on Ubuntu/Debian:
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    build-essential cmake ninja-build pkg-config protobuf-compiler \
    libssl-dev python3-dev liburing-dev
  ```

### Step 1: Clone and Sync `hyperflare-recipes`

```bash
git clone https://github.com/local-inference-lab/hyperflare-recipes.git
cd hyperflare-recipes
uv sync
```

Verify the `ignition` entrypoint (both `uv run ignition` and `uv run python -m hyperflare_recipes.cli` invoke the same CLI):

```bash
uv run ignition --help
```

> **Note on recipe flags:** Upstream `local-inference-lab/hyperflare-recipes` includes `--language-model-only`, `--gdp-quantization mxfp8`, `--draft-head-quantization mxfp8`, and DeepSeek-V4.1 `--steering-sidecar`. WARMIND-specific Mistral 5 extensions (`--host-embeddings` and Mistral 5 `--steering-sidecar`) live on the WARMIND Mistral 5 branch; omit them when exporting a stock upstream Mistral 5 core.

### Step 2: Fresh Export vs Fast `--reuse-weights`

- **Fresh export (recommended when changing TP size, quantization, or flags):** Reads the Hugging Face base checkpoint and writes a new core into `~/.cache/flare/cores`.
- **Fast re-export with `--reuse-weights` (same checkpoint revision, same TP size, same weight layout):** If you already downloaded a published core into `~/.cache/flare/cores` and only need to recompile its CUDA graphs for your GPU's SM count, add `--reuse-weights --publisher-key /path/to/publisher.json`. Ignition reuses and hardlinks the cached signed weight blobs without re-reading or rehashing them, while recompiling and recapturing all CUDA graphs on your local GPU. (`--reuse-weights` cannot be combined with unified multi-TP `--tp` exports.)

### Step 3: Copy-Paste Export Commands

#### A. Single-GPU (`TP=1`) Re-Export (e.g., 1x RTX PRO 5000 72 GB `110 SM` or 1x RTX 5090 `170 SM`)

Example for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`nemochonk-nano`) on a single `72 GB` RTX PRO 5000 (`110 SM`, text-only MXFP8 draft + GDP):

```bash
uv run ignition export mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --gpus 0 \
  --max-concurrency 4 \
  --prefill-chunk-size 2048 \
  --mtp-draft-tokens 3 \
  --speculative-token-capacity 64 \
  --language-model-only \
  --gdp-quantization mxfp8 \
  --draft-head-quantization mxfp8 \
  --autotune-effort default
```

- Remove `--language-model-only` if you have enough VRAM (for example, 72 GB or 96 GB) and want the Pixtral vision encoder included.
- Use `--autotune-effort off` for a fast bring-up verification before running a full `--autotune-effort default` pass.

#### B. Multi-GPU Single-Host (`TP=2` / `TP=4`) Re-Export (e.g., 2x RTX 5090 `170 SM` or 2x RTX PRO 5000 `110 SM`)

Pass all local GPU indices via `--gpus` (the number of GPUs sets the tensor-parallel world size):

```bash
uv run ignition export mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --gpus 0,1 \
  --max-concurrency 4 \
  --prefill-chunk-size 2048 \
  --mtp-draft-tokens 3 \
  --speculative-token-capacity 64 \
  --language-model-only \
  --gdp-quantization mxfp8 \
  --draft-head-quantization mxfp8 \
  --autotune-effort default
```

When using a WARMIND Mistral 5 recipe branch on `2x 32 GB` RTX 5090s, also add `--host-embeddings` (moves the 262K embedding table to `~1.5 GiB` host RAM, saving `~6 GiB` VRAM per GPU) and `--steering-sidecar /path/to/sidecar.safetensors` for live DUO `0.0 <-> 1.0` switching.

#### C. DeepSeek-V4.1-Flash-1214 DUO Re-Export (with Public Steering Sidecar)

Download the public WARMIND-1214 steering sidecar (`684,164` B, SHA-256 `eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f`):

```bash
curl -fL -o ./warmind-1214-steering.safetensors \
  https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar/resolve/main/warmind-1214-steering.safetensors
sha256sum ./warmind-1214-steering.safetensors
```

Pass `--steering-sidecar ./warmind-1214-steering.safetensors` to `uv run ignition export deepseek-ai/DeepSeek-V4.1-Flash-1214 --gpus 0,1,2,3 ...` (matching your GPU count and VRAM budget).

#### D. Multi-Host Export (e.g., 2x Single-GPU Nodes Over Network)

On Rank 0:

```bash
uv run ignition export <MODEL_REPO> \
  --ranks 2 --rendezvous <RANK0_IP>:29500 --gpus 0 \
  --autotune-effort default
```

On Rank 1:

```bash
uv run ignition join <RANK0_IP>:29500 --rank 1 --ranks 2 --gpu 0
```

> **Single-GPU vs Multi-GPU TP note:** Single-host `gb202-tp2` strictly requires 2 distinct physical GPUs (`ignition` enforces `len(gpus) == tp` and exchanges live CUDA VMM peer handles between ranks via `cuMemExportToShareableHandle`). Multi-host `--ranks 2` produces a network (RoCE/TCP) core rather than a single-host PCIe `gb202-tp2` core. If you have 1 GPU, export a `TP=1` core (`--gpus 0`) sized for your card's VRAM.

### Step 4: Verify Every Graph's `min_compute_sms` Before Serving

Locate your new core with `flare models list` and run the Section 3 inspect check. Confirm **every graph on every rank** satisfies:

```text
max(min_compute_sms) <= your_gpu_sm_count
```

- RTX 5090 target: `max(min_compute_sms) <= 170`
- RTX PRO 5000 target: `max(min_compute_sms) <= 110`

---

## 5. Workflow B: Cross-Targeting Lower SM Counts From a Larger-SM Build Machine

If you maintain multi-SKU cores on a larger-SM build host (for example, building a `2x RTX 5090` `<= 170 SM` or `2x RTX PRO 5000` `<= 110 SM` `gb202-tp2` core on a `2x RTX PRO 6000` `188 SM` rig), upstream **`local-inference-lab/flashinfer#621`** (merged in commit `99b0b71d`) provides a process-scoped active SM budget:

```python
from b12x._lib.utils.device import limit_active_sm_count

with limit_active_sm_count(170):  # 170 for RTX 5090, 160 for 5090 + GPU KV codec, 110 for RTX PRO 5000
    # run ignition export inside this scope
    ...
```

**Why this works cleanly:** `limit_active_sm_count(max_sms)` clamps `b12x` active/visible SM queries, CuTe compile keys (`_device_arch_key`), DSMEM split-K selection, `detect_device().identity.sm_count`, offline `CompilePool` workers, Stream-K GEMM / persistent MoE / DSA indexer grids, and `min_compute_sms` tracking without switching the primary CUDA context or breaking CUDA VMM/IPC peer handles across TP ranks.

**Critical 4-CTA cluster detail (`max_cluster_size=4`, verified on real RTX 5090 silicon):**
- Physical 4-CTA cluster residency is not simply `floor(SMs / 4)` on every Blackwell SKU: real `170-SM` RTX 5090 hardware reports `get_max_active_clusters(1 / 2 / 4) = 170 / 85 / 41` (`41 x 4 = 164` SMs max for 4-CTA clusters, vs `47 x 4 = 188` on RTX PRO 6000).
- Because `flashinfer#621` (`99b0b71d`) does not yet clamp `get_max_active_clusters(cluster_size)` for `cluster_size > 1`, dense GEMM config selection on `speculative*` (`max_cluster_size=4`) can still choose `47` clusters (`188` SMs) on a larger build host unless `get_max_active_clusters(cs)` is also bounded across parent and spawned worker processes.

| Target Blackwell Profile | Active SM Cap | Max 4-CTA Clusters (`c4`) | Max Clustered SMs (`c4 x 4`) | Serving Notes |
|---|---:|---:|---:|---|
| **RTX 5090 (Default)** | `170` | `41` | `164` | 100% of RTX 5090 SMs (`--lossless-kv-compression` off, default) |
| **RTX 5090 (+ GPU KV Codec)** | `160` | `40` | `160` | Leaves 8-SM Green Context headroom for `--lossless-kv-compression gpu` |
| **RTX PRO 5000 Blackwell** | `110` | `26` | `104` | Safe ceiling for `110-SM` GB202 cards (48 GB / 72 GB) |

Always verify **both** `min_compute_sms <= target_sms` and 4-CTA cluster bounds via Section 3 `flare inspect` before publishing a cross-targeted core.

**Upstream SM-portability stack status:**
- **Merged:** [`local-inference-lab/flashinfer#621`](https://github.com/local-inference-lab/flashinfer/pull/621) (`99b0b71d`) - `b12x._lib.utils.device.limit_active_sm_count(max_sms)` active SM budget (live-verified on real 170-SM RTX 5090 across `170`, `168`, `160`, and `110` SM caps).
- **In progress upstream:**
  - [`NVIDIA/hyperflare-inference#1267`](https://github.com/NVIDIA/hyperflare-inference/pull/1267) - reserves GPU KV-codec SM partition budget in Ignition at export and warns on headroom overflow.
  - [`NVIDIA/hyperflare-inference#1269`](https://github.com/NVIDIA/hyperflare-inference/pull/1269) - cooperative grid clamping improvements and SM-portability policy API in Helios and Ignition.
  - [`local-inference-lab/hyperflare-recipes#566`](https://github.com/local-inference-lab/hyperflare-recipes/pull/566) - clamp-safe cooperative grid guidelines and SM-portability tests across recipes.

---

## 6. Serving Tips (`flare run`)

### Launch Your Re-Exported Core

Development exports from `ignition export` are automatically signed with your local per-user development key (`~/.config/flare/development-publisher.json`):

```bash
CUDA_DEVICE_MAX_CONNECTIONS=32 \
flare run /path/to/your/exported/model.safetensors \
  --gpus 0,1 --host 127.0.0.1 --port 8000 \
  --publisher-keys ~/.config/flare/development-publisher.json
```

For DUO cores exported with `--steering-sidecar`, add `--core-parameter steering_scale=1.0` to make WARMIND mode the server default (or omit it to default to untouched stock and toggle per request).

### Desktop Display & Tight-VRAM Headroom (`--memory-limit` and `--kv-cache-limit`)

If GPU 0 also drives a desktop display (Linux X11/Wayland or Windows/WSL2), reserve VRAM for the display compositor using **`--memory-limit`** (accepts an occupied size such as `29G`, a free reserve such as `-2G`, or a total fraction such as `0.85`), and optionally cap KV cache token capacity using **`--kv-cache-limit`** (accepts `auto`, `memory`, `context`, `concurrency`, or a positive integer token count such as `262144`):

```bash
CUDA_DEVICE_MAX_CONNECTIONS=32 \
flare run /path/to/your/exported/model.safetensors \
  --gpus 0,1 --host 127.0.0.1 --port 8000 \
  --memory-limit -2G \
  --kv-cache-limit 262144
```

### Green Context SM-Partition Tip (`--lossless-kv-compression`)

Enabling disk prefix-cache offload with `--lossless-kv-compression gpu` carves out dedicated codec SMs via a CUDA Green Context. If any compiled graph's `min_compute_sms` equals your GPU's full physical SM count, that split can trigger:

```text
Error: graph ... requires at least N compute SMs, but partition has (N - K) SMs
```

Switch to `--lossless-kv-compression cpu` (or leave GPU compression off, which is the default) so all physical SMs remain available to the compute partition.
