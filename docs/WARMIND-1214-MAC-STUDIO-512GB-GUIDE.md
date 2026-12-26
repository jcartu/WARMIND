# WARMIND 1214 on a 512 GB Mac Studio (Apple Silicon, oMLX v0.8.5) - Agent Runbook

This runbook lets an autonomous coding agent (or operator) serve **WARMIND-1214** (`DeepSeek-V4.1-Flash-1214` with the WARMIND edit) on a single **Apple Silicon Mac Studio with 512 GB of unified memory**, using [oMLX](https://github.com/jundot/omlx) `v0.8.5` and the 4-bit MLX checkpoint [`mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp). It covers three ways to get there:

- **Mode 1 (`full`):** download the complete WARMIND MLX checkpoint `jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp`.
- **Mode 2 (`convert`):** you already have the 477 GiB mlx-community checkpoint. `tools/convert_mlx_1214_to_warmind.py` fetches only the 132 changed public tensors (`1,775,136,000` bytes) from [`jcartu/WARMIND-1214`](https://huggingface.co/jcartu/WARMIND-1214) and rewrites 33 shards in place, SHA-256 verified.
- **Mode 3 (`duo`):** keep the stock checkpoint and load a local compatible steering sidecar at runtime with `serve/omlx_warmind_duo.py` (note: standalone WARMIND sidecar downloads are now private; Mode 1 and Mode 2 remain 100% public). Every request picks `core_parameters.steering_scale` in `[0.0, 1.0]` (`0.0` stock, `1.0` WARMIND-1214), and `serve/warmind_gateway.py` adds the `warmind-auto`, `warmind` and `stock` model aliases. No weight is modified.

Every pin below was checked against the real sources and Hugging Face metadata:

- **oMLX:** `jundot/omlx` tag `v0.8.5` = commit `318f6c65e1ba74772233e67b0c0e1b094f5ba96c` (`omlx/_version.py`: `0.8.5`), `mlx==0.32.5`, Python `3.11` to `3.13`, macOS 15.0+ (Sequoia), Apple Silicon only. The Homebrew formula in that tag still downloads the `v0.8.5rc2` tarball (`Formula/omlx.rb` line 4), so this guide builds the tag from source.
- **Stock MLX checkpoint:** `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` revision `8dcf1c38117b3cdcc7acbe2602848a732f1af33e` (oQ4e repack of `deepseek-ai/DeepSeek-V4.1-Flash-1214` `8108c1f477ea07125394e8be834696f6f9b13cfe`, 82 shards, `511,914,635,869` bytes / `476.76 GiB`, MXFP4 routed experts, MXFP8 dense projections, `188.83 GiB` FP8 Engram tables in shards 1 and 2, 3 DSpark MTP layers, vision encoder).
- **WARMIND-1214 tensors (Mode 2):** `jcartu/WARMIND-1214` revision `f81568021b2cd6e576e8c0ae3995c8958df59f08`, 132 tensors `layers.4..36.{attn.wo_b,ffn.shared_experts.w2}.{weight,scale}` (FP8 E4M3 weights, UE8M0 `32x32` block scales).
- **Steering sidecar (Mode 3):** `warmind-1214-steering.safetensors`, `684,164` bytes, SHA-256 `eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f`, 99 tensors for layers `4..36` (`alpha`, unit `direction`, `attn_row_gain`), repo revision `e12f0e64259a8724720a46135f867c1d53056210`.
- **Shard checksum files (`jcartu/WARMIND` `tools/checksums/`):**
  - `DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp.SHA256SUMS` (33 stock shards, equal to the Hugging Face LFS SHA-256 values): `007bda756858e2feca5f0c769ac4b0e2949ce285dca1420efb16b1356d0676ab`
  - `WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS` (the same 33 shards after conversion): `939f6675e1b07b89136a362a519d35ce47b83004b5db5dd86384bb9bc8fb0a43`

---

## Pick Your Mode

| Mode | Disk on the Mac | Download | Behavior | Serves with |
|---|---|---|---|---|
| `full` | `477 GiB` | `477 GiB` from `jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp` | Fixed WARMIND-1214 | `omlx serve` |
| `convert` | `477 GiB` in place, or about `+1.7 GiB` as an APFS clone next to stock | `1.78 GB` of tensors (stock checkpoint already local) | Fixed WARMIND-1214 | `omlx serve` |
| `duo` | `477 GiB` (stock) + `668 KiB` sidecar | `684,164` bytes | Per request: `0.0` stock to `1.0` WARMIND-1214, plus `warmind-auto` | `serve/omlx_warmind_duo.py` + `serve/warmind_gateway.py` |

> **Mode 1 source:** [`jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) holds all 82 shards (`476.75 GiB`) with a `SHA256SUMS` file: the 49 untouched shards carry the mlx-community LFS digests and the 33 converted shards carry `WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS`. Section 5.1 first runs a `curl -fsS` reachability check against the Hugging Face API (a network or proxy problem stops there), then pins the revision it returns and verifies every file. Mode 2 turns the stock checkpoint into the same 82 shard bytes, so Mode 1 and Mode 2 folders pass the same checks.

### What Was Verified Before Publication

- **Converter (Mode 2):** run end to end on all 33 real `8dcf1c38` shards (`92 GiB`) on CPU with Python 3.9 standard library only: `DONE: 33 shards are warmind (... 52.9 s)`, then `sha256sum -c` of all 33 shards against `WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS`. Those expected values were computed independently with numpy, and the same numpy repack of the stock `deepseek-ai` tensors reproduces the published mlx-community LFS SHA-256 of all 33 shards byte for byte. `mx.load` + `mx.dequantize(..., mode="mxfp8")` of a converted shard equals the published WARMIND-1214 FP8 x UE8M0 values exactly, and `__metadata__` stays `{"format": "mlx"}`. A rerun reports `already` for all 33 shards, `--target stock` restores the published bytes, a corrupted input shard is refused and left untouched, and Hugging Face cache layouts (snapshot symlinks) work.
- **DUO hooks (Mode 3):** loaded into the real oMLX `v0.8.5` `deepseek_v41` model code (`language.py`, `decode_fused.py`, `a8.py`, `request.py`, `scheduler.py`) with `mlx==0.32.5` on CPU, on a small randomly initialized DeepSeek V4.1 model with a DSpark stage. Results: `0.0` is bit-exact with unhooked oMLX, every steered `wo_b` and shared-expert output equals the weight-folded WARMIND reference within float32 rounding (`2.6e-06` max relative error), DSpark draft layers stay untouched, the prefix cache is salted per scale, and the scale gate never lets two scales share a decode window. The Metal-only packed attention kernel was replaced by a deterministic stand-in for that CPU run.
- **Not yet measured:** throughput and latency of Mode 3 steered requests on Metal. Section 9 runs the acceptance suite on your Mac.

---

## oMLX v0.8.5 Flag and Setting Audit (Source File and Line)

| Item | Exact name and default | Source |
|---|---|---|
| Server CLI | `omlx serve --model-dir --host --port --paged-ssd-cache-max-size --no-hf-cache --api-key --memory-guard --headless`; defaults `~/.omlx/models`, `127.0.0.1`, `8000`, cache size `auto` | `omlx/cli.py` 1224 to 1421, `omlx/settings.py` 194 to 585 |
| API key | Required for non-loopback binds; also read from `OMLX_API_KEY`; `Authorization: Bearer` or `x-api-key` | `omlx/cli.py` 1412, `omlx/settings.py` 1394, `omlx/server.py` 383 to 459 |
| Per-model settings file | `~/.omlx/model_settings.json`, `{"version": 3, "models": {ID: {...}}}` | `omlx/model_settings.py` 35, 786 to 1027 |
| Engram SSD offload | `deepseek_v41_engram_ssd_offload` (`false`); forced on when the resident estimate exceeds the memory ceiling and the mmap estimate fits | `omlx/model_settings.py` 498, `omlx/patches/deepseek_v41/residency.py` 10 to 22 |
| CED prefill | `deepseek_v41_ced_prefill_enabled` (`null` means on; only a saved `false` turns it off) | `omlx/model_settings.py` 504, 300 to 302 |
| INT8 activation prefill | `a8_prefill_enabled` (`null` means off), `a8_prefill_min_tokens` (`128`); native on INT8 tensor hardware (M5 family) | `omlx/model_settings.py` 566 to 567, `docs/experimental/prefill-accelerator.md` |
| Lightning MTP (DSpark) | `mtp_enabled` (`false`), `mtp_adaptive_max_depth` / `mtp_fixed_depth` (`1` to `8`, `null` = checkpoint `dspark_block_size`, which is `5` here) | `omlx/model_settings.py` 610 to 623, `omlx/utils/model_loading.py` 1131 to 1134 |
| Pinning and alias | `is_pinned`, `model_alias` (alias is listed in `/v1/models`; the folder name is still accepted) | `omlx/model_settings.py` 520 |
| Wired limit | Reads `sysctl -n iogpu.wired_limit_mb` as the Metal cap and calls `mx.set_wired_limit`; its own suggestion is capped at 95% of RAM | `omlx/process_memory_enforcer.py` 176 to 352 |
| Health | `GET /health` answers `503` with `"status": "loading"` until the pinned model is loaded | `omlx/server.py` 3443 to 3492 |
| Prefix cache opt-out | Header `X-oMLX-Cache-Store: off` (lookups still run) | `omlx/server.py` 2181 |
| launchd | Homebrew service runs `omlx serve` with `KeepAlive` and `OMLX_SUPERVISED=launchd` (enables `/admin/api/server/restart`) | `Formula/omlx.rb` 35 to 47, `omlx/admin/routes.py` 4918 |

---

## Operator Configuration File

Every block below sources `~/.config/warmind-mac/mac.env`. Set `MODE` to `full`, `convert` or `duo`. Keep `OMLX_HOST=127.0.0.1` unless you also create the API key file in Section 7.1.

```bash
(
  set -euo pipefail
  mkdir -p "$HOME/.config/warmind-mac"
  cat > "$HOME/.config/warmind-mac/mac.env" <<'EOF'
# WARMIND 1214 on Mac Studio: sourced by every block of the guide and by the launchd wrappers.
MODE="duo"                        # full | convert | duo
MODEL_DIR="$HOME/models"          # internal SSD, see Section 1.3
OMLX_SRC="$HOME/src/omlx"
OMLX_VENV="$HOME/.venvs/omlx"
GATEWAY_VENV="$HOME/.venvs/warmind-gateway"
WARMIND_SRC="$HOME/src/WARMIND"
SIDECAR="$HOME/warmind-sidecar/warmind-1214-steering.safetensors"
API_KEY_FILE="$HOME/.config/warmind-mac/omlx-api-key"   # optional; required when OMLX_HOST is not loopback
OMLX_HOST="127.0.0.1"
OMLX_PORT="8000"
GATEWAY_HOST="127.0.0.1"
GATEWAY_PORT="4000"
SSD_CACHE_MAX="100GB"
PYTHON_BIN="/opt/homebrew/bin/python3.12"
OMLX_TAG="v0.8.5"
OMLX_COMMIT="318f6c65e1ba74772233e67b0c0e1b094f5ba96c"
STOCK_REPO="mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
STOCK_REV="8dcf1c38117b3cdcc7acbe2602848a732f1af33e"
STOCK_ID="DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp"
FULL_REPO="jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp"
FULL_ID="WARMIND-1214-MLX-oQ4e-ngram-mtp"
CONVERT_ID="WARMIND-1214-oQ4e-ngram-mtp"
SIDECAR_SHA256="eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f"
case "$MODE" in
  full)    MODEL_ID="$FULL_ID";    MODEL_ALIAS="WARMIND-1214" ;;
  convert) MODEL_ID="$CONVERT_ID"; MODEL_ALIAS="WARMIND-1214" ;;
  duo)     MODEL_ID="$STOCK_ID";   MODEL_ALIAS="WARMIND-1214-DUO" ;;
  *) echo "mac.env: MODE must be full, convert or duo" >&2; return 1 ;;
esac
EOF
  source "$HOME/.config/warmind-mac/mac.env"
  echo "MODE=$MODE MODEL_ID=$MODEL_ID MODEL_ALIAS=$MODEL_ALIAS MODEL_DIR=$MODEL_DIR"
)
```

---

## 0. Preflight (macOS, Chip, Memory, Disk, Ports)

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  sw_vers
  test "$(uname -m)" = arm64 || { echo "FAIL: Apple Silicon (arm64) required" >&2; exit 1; }
  MAJOR=$(sw_vers -productVersion | cut -d. -f1)
  test "$MAJOR" -ge 15 || { echo "FAIL: macOS 15 (Sequoia) or newer required" >&2; exit 1; }
  CHIP=$(sysctl -n machdep.cpu.brand_string)
  MEM=$(sysctl -n hw.memsize)
  echo "Chip: $CHIP, unified memory: $((MEM / 1073741824)) GiB"
  test "$MEM" -ge 549755813888 || { echo "FAIL: 512 GB unified memory required" >&2; exit 1; }
  mkdir -p "$MODEL_DIR"
  FREE_GB=$(df -g "$MODEL_DIR" | awk 'NR == 2 {print $4}')
  echo "Free space on the model volume: ${FREE_GB} GiB"
  if [ -f "$MODEL_DIR/$STOCK_ID/model.safetensors.index.json" ]; then NEED=110; else NEED=600; fi
  test "$FREE_GB" -ge "$NEED" || { echo "FAIL: need ${NEED} GiB free (checkpoint 477 GiB + 100 GB SSD cache)" >&2; exit 1; }
  for PORT in "$OMLX_PORT" "$GATEWAY_PORT"; do
    if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "Port $PORT is in use:"; lsof -nP -iTCP:"$PORT" -sTCP:LISTEN
    fi
  done
  echo "Preflight PASS"
)
```

If a port is in use by an older oMLX (the oMLX app, `brew services` or a manual `omlx serve`), Section 2.2 stops it.

---

## 1. Unified Memory, Metal Wired Limit and Storage

### 1.1 Raise the Metal Wired Limit to 448 GiB (Now)

macOS lets the GPU wire about 75% of unified memory by default (about 384 GiB on a 512 GB Mac). oMLX reads `iogpu.wired_limit_mb` as its Metal cap (`get_iogpu_wired_limit_bytes`, `process_memory_enforcer.py` 176) and passes it to `mx.set_wired_limit`. `458752` MiB is 448 GiB and leaves 64 GiB for macOS, the page cache that serves Engram rows, and the gateway. With Engram SSD offload, oMLX estimates this checkpoint at about `302 GiB` (`residency.py`: non-Engram tensors x 1.05 + 32 MiB), and the mlx-community model card reports about 316 GB wired at load. Without offload the estimate is `500.6 GiB`, above any safe cap.

```bash
(
  set -euo pipefail
  sudo sysctl iogpu.wired_limit_mb=458752
  test "$(sysctl -n iogpu.wired_limit_mb)" = 458752
  echo "Wired limit PASS: $(sysctl -n iogpu.wired_limit_mb) MiB"
)
```

### 1.2 Persist It Across Reboots (LaunchDaemon)

`sysctl` settings reset at boot. This root LaunchDaemon reapplies the value at every boot:

```bash
(
  set -euo pipefail
  PLIST=/Library/LaunchDaemons/com.warmind.iogpu-wired-limit.plist
  sudo tee "$PLIST" >/dev/null <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.warmind.iogpu-wired-limit</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/sbin/sysctl</string>
    <string>iogpu.wired_limit_mb=458752</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>StandardErrorPath</key>
  <string>/var/log/warmind-iogpu-wired-limit.log</string>
</dict>
</plist>
PLIST
  sudo chown root:wheel "$PLIST"
  sudo chmod 644 "$PLIST"
  plutil -lint "$PLIST"
  sudo launchctl bootout system "$PLIST" 2>/dev/null || true
  sudo launchctl bootstrap system "$PLIST"
  sleep 1
  test "$(sysctl -n iogpu.wired_limit_mb)" = 458752
  echo "LaunchDaemon PASS (reapplies iogpu.wired_limit_mb=458752 at boot)"
)
```

To undo: `sudo launchctl bootout system /Library/LaunchDaemons/com.warmind.iogpu-wired-limit.plist`, delete the plist, then `sudo sysctl iogpu.wired_limit_mb=0` (`0` restores the macOS default).

### 1.3 Internal SSD Placement (188.8 GiB Engram Tables Streamed From SSD)

With `deepseek_v41_engram_ssd_offload`, oMLX keeps the two Engram tables (`model-00001` and `model-00002`, `101.4 GB` each) memory-mapped with `MADV_RANDOM` and reads the rows each token needs with positional reads on up to 48 I/O workers (`patches/deepseek_v41/storage.py`). Decode speed therefore follows random-read latency of the volume that holds `MODEL_DIR`. oMLX does not enforce a location, but keep the model on the **internal SSD** (Thunderbolt and USB enclosures add latency on every token):

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  DEV=$(df "$MODEL_DIR" | awk 'NR == 2 {print $1}')
  diskutil info "$DEV" | grep -E "Device Location|Solid State|File System Personality|Volume Name"
  diskutil info "$DEV" | grep -q "Device Location:.*Internal" || { echo "FAIL: $MODEL_DIR is not on an internal disk" >&2; exit 1; }
  diskutil info "$DEV" | grep -q "APFS" || { echo "FAIL: APFS volume required (Mode 2 clones files)" >&2; exit 1; }
  echo "Placement PASS: $MODEL_DIR on internal APFS"
)
```

### 1.4 Spotlight and Time Machine Exclusions

Indexing or backing up 477 GiB of shards competes with Engram reads. Exclude the model folder and the oMLX SSD prefix cache before downloading:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  mkdir -p "$MODEL_DIR" "$HOME/.omlx/cache"
  for DIR in "$MODEL_DIR" "$HOME/.omlx/cache"; do
    touch "$DIR/.metadata_never_index"
    tmutil addexclusion "$DIR"
    tmutil isexcluded "$DIR"
  done
  COUNT=$(mdfind -onlyin "$MODEL_DIR" "kMDItemFSName == '*.safetensors'" | wc -l | tr -d ' ')
  echo "Spotlight hits under $MODEL_DIR: $COUNT (expected 0)"
)
```

`tmutil addexclusion` without `-p` marks the folder itself, so the exclusion follows it if it moves. If Spotlight still returns hits later, add `MODEL_DIR` under System Settings > Spotlight > Search Privacy.

### 1.5 Power Settings for an Always-On Server

```bash
(
  set -euo pipefail
  sudo pmset -a sleep 0 disksleep 0 powernap 0 autorestart 1
  pmset -g | grep -E " sleep | disksleep | powernap | autorestart "
)
```

---

## 2. Install oMLX v0.8.5 From the Tagged Source (arm64)

### 2.1 Toolchain: Xcode Metal Compiler and Python 3.12

oMLX's native custom kernels cover DeepSeek V4.1 attention, sparse indexing and quantized matmul (`docs/custom-kernels.md`). Building them needs full Xcode with the Metal toolchain; Command Line Tools alone do not provide `metal`.

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  xcode-select -p
  if ! xcrun -f metal >/dev/null 2>&1; then
    xcodebuild -downloadComponent MetalToolchain
  fi
  xcrun -f metal
  command -v brew >/dev/null || { echo "Install Homebrew from https://brew.sh first" >&2; exit 1; }
  test -x "$PYTHON_BIN" || brew install python@3.12
  "$PYTHON_BIN" --version
)
```

### 2.2 Stop Any Other oMLX Instance

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  if command -v brew >/dev/null && brew services list 2>/dev/null | grep -q "^omlx "; then
    brew services stop omlx
  fi
  osascript -e 'quit app "oMLX"' 2>/dev/null || true
  launchctl bootout "gui/$(id -u)/com.warmind.omlx" 2>/dev/null || true
  sleep 3
  if lsof -nP -iTCP:"$OMLX_PORT" -sTCP:LISTEN; then
    echo "FAIL: port $OMLX_PORT still in use; stop that process first" >&2; exit 1
  fi
  echo "Port $OMLX_PORT is free"
)
```

### 2.3 Clone, Pin and Build

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  mkdir -p "$(dirname "$OMLX_SRC")" "$(dirname "$OMLX_VENV")"
  if [ ! -d "$OMLX_SRC/.git" ]; then
    git clone https://github.com/jundot/omlx.git "$OMLX_SRC"
  fi
  cd "$OMLX_SRC"
  git fetch --tags origin
  git checkout --detach "$OMLX_TAG"
  test "$(git rev-parse HEAD)" = "$OMLX_COMMIT" || { echo "FAIL: $OMLX_TAG is not $OMLX_COMMIT" >&2; exit 1; }
  test -x "$OMLX_VENV/bin/python" || "$PYTHON_BIN" -m venv "$OMLX_VENV"
  "$OMLX_VENV/bin/python" -m pip install --upgrade pip
  make PYTHON="$OMLX_VENV/bin/python" install
)
```

`make install` is `pip install -e .` (server and web UI) followed by `make kernels`, which rebuilds every native kernel and fails if one does not load. On a Mac without full Xcode use `make PYTHON="$OMLX_VENV/bin/python" install-no-kernels`, at the cost of slower generic paths.

### 2.4 Verify the Install

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  test "$("$OMLX_VENV/bin/omlx" --version)" = 0.8.5
  "$OMLX_VENV/bin/python" - <<'PY'
import mlx.core as mx
from omlx.custom_kernels import native_kernel_status

assert mx.__version__ == "0.32.5", mx.__version__
info = mx.device_info()
print("MLX", mx.__version__, mx.default_device(), "max_recommended_working_set_size", info.get("max_recommended_working_set_size"))
failed = {k: v["import_error"] for k, v in native_kernel_status().items() if not v["available"]}
print("native kernels:", "all available" if not failed else failed)
PY
  test -x "$OMLX_VENV/bin/hf"
  echo "oMLX install PASS"
)
```

---

## 3. WARMIND Tools, Steering Sidecar and Gateway Environment

### 3.1 Clone `jcartu/WARMIND` and Check the Pinned Checksum Files

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  mkdir -p "$(dirname "$WARMIND_SRC")"
  if [ ! -d "$WARMIND_SRC/.git" ]; then
    git clone https://github.com/jcartu/WARMIND.git "$WARMIND_SRC"
  fi
  cd "$WARMIND_SRC"
  git pull --ff-only
  shasum -a 256 -c - <<'SUMS'
007bda756858e2feca5f0c769ac4b0e2949ce285dca1420efb16b1356d0676ab  tools/checksums/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp.SHA256SUMS
939f6675e1b07b89136a362a519d35ce47b83004b5db5dd86384bb9bc8fb0a43  tools/checksums/WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS
SUMS
  for f in tools/convert_mlx_1214_to_warmind.py tools/verify_mac_studio.py serve/omlx_warmind_duo.py serve/warmind_gateway.py; do
    test -f "$f" || { echo "FAIL: missing $f" >&2; exit 1; }
  done
  echo "WARMIND $(git rev-parse --short HEAD) PASS"
)
```

### 3.2 Validate a Local Steering Sidecar (Mode 3)

> **Note:** Standalone WARMIND steering sidecar downloads are now private. Operators who already hold a local copy of the verified sidecar (`$SIDECAR`) can validate it below; new Apple Silicon users should use **Mode 1 (`full`)** or **Mode 2 (`convert`)**, both of which remain 100% public.

The validation uses the same loader that serves it (`SteeringTable.load`: SHA-256, `flare-runtime-steering-v1` metadata, base model revision, layers `4..36`, positive `alpha`, unit-norm `direction`, finite values):

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  test -f "$SIDECAR"
  echo "$SIDECAR_SHA256  $SIDECAR" | shasum -a 256 -c -
  "$OMLX_VENV/bin/python" - "$WARMIND_SRC/serve/omlx_warmind_duo.py" "$SIDECAR" <<'PY'
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("omlx_warmind_duo", sys.argv[1])
duo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(duo)
table = duo.SteeringTable.load(Path(sys.argv[2]))
layers = sorted(table.layers)
print(f"Sidecar PASS: {len(layers)} layers L{layers[0]}..{layers[-1]}, hidden {table.hidden}, sha256 {table.sha256[:12]}")
PY
)
```

### 3.3 Gateway Virtual Environment (Mode 3)

The gateway needs only `aiohttp`, which oMLX does not install:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  test -x "$GATEWAY_VENV/bin/python" || "$PYTHON_BIN" -m venv "$GATEWAY_VENV"
  "$GATEWAY_VENV/bin/python" -m pip install --upgrade pip "aiohttp>=3.9,<4"
  "$GATEWAY_VENV/bin/python" "$WARMIND_SRC/serve/warmind_gateway.py" --help >/dev/null
  echo "Gateway venv PASS"
)
```

---

## 4. Download and Verify a Checkpoint

### 4.1 Snapshot Verifier (Every File, Size and Hash)

This script compares a local folder with the Hugging Face file list of one revision: every file must exist with the published size, LFS files must match their SHA-256 and small files their git blob id. Save it once:

```bash
(
  set -euo pipefail
  cat > "$HOME/.config/warmind-mac/verify_snapshot.py" <<'PY'
"""Verify a local Hugging Face snapshot against the file list of one revision."""
import concurrent.futures
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

repo, revision, folder = sys.argv[1], sys.argv[2], Path(sys.argv[3]).expanduser()
req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true")
token = os.environ.get("HF_TOKEN")
if token:
    req.add_header("Authorization", f"Bearer {token}")
with urllib.request.urlopen(req, timeout=60) as resp:
    siblings = json.load(resp)["siblings"]


def check(entry):
    name, path = entry["rfilename"], folder / entry["rfilename"]
    if not path.is_file():
        return name, "missing"
    if path.stat().st_size != entry["size"]:
        return name, f"size {path.stat().st_size} != {entry['size']}"
    lfs = entry.get("lfs")
    if lfs:
        digest = hashlib.sha256()
        want = lfs["sha256"]
    else:
        digest = hashlib.sha1(b"blob %d\0" % entry["size"])
        want = entry["blobId"]
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            digest.update(block)
    return name, "ok" if digest.hexdigest() == want else "hash mismatch"


bad = 0
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    for name, state in pool.map(check, siblings):
        if state != "ok":
            bad += 1
            print(f"  {name}: {state}")
print(f"{'SNAPSHOT PASS' if not bad else 'SNAPSHOT FAIL'}: {len(siblings) - bad}/{len(siblings)} files match {repo}@{revision[:8]}")
sys.exit(1 if bad else 0)
PY
  echo "saved ~/.config/warmind-mac/verify_snapshot.py"
)
```

### 4.2 Stock Checkpoint (Modes 2 and 3)

Skip the download if the folder already exists; the verifier still runs. Hashing 477 GiB reads the whole checkpoint once.

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  DEST="$MODEL_DIR/$STOCK_ID"
  if [ ! -f "$DEST/model-00082-of-00082.safetensors" ]; then
    "$OMLX_VENV/bin/hf" download "$STOCK_REPO" --revision "$STOCK_REV" --local-dir "$DEST" --max-workers 8
  fi
  "$OMLX_VENV/bin/python" "$HOME/.config/warmind-mac/verify_snapshot.py" "$STOCK_REPO" "$STOCK_REV" "$DEST"
  "$OMLX_VENV/bin/python" "$WARMIND_SRC/tools/convert_mlx_1214_to_warmind.py" "$DEST" --verify-only
)
```

The last line must print `VERIFY PASS: all 33 shards are stock DeepSeek-V4.1-Flash-1214`. If the checkpoint was downloaded into the Hugging Face cache instead, point `DEST` at `~/.cache/huggingface/hub/models--mlx-community--DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp/snapshots/8dcf1c38117b3cdcc7acbe2602848a732f1af33e` and move or clone that folder into `MODEL_DIR` (or serve without `--no-hf-cache`; oMLX then lists it as `mlx-community--DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`).

---

## 5. Set Up the Mode

### 5.1 Mode 1 (`full`): Complete WARMIND MLX Checkpoint

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  test "$MODE" = full || { echo "MODE is $MODE; skip Section 5.1" >&2; exit 0; }
  if ! curl -fsS --max-time 30 "https://huggingface.co/api/models/$FULL_REPO" >/dev/null; then
    echo "$FULL_REPO is not reachable from this Mac; fix network access, or set MODE=convert in mac.env and use Section 5.2" >&2; exit 1
  fi
  REV=$(curl -fsS "https://huggingface.co/api/models/$FULL_REPO" | "$OMLX_VENV/bin/python" -c 'import json, sys; print(json.load(sys.stdin)["sha"])')
  echo "Pinning $FULL_REPO at $REV"
  DEST="$MODEL_DIR/$FULL_ID"
  "$OMLX_VENV/bin/hf" download "$FULL_REPO" --revision "$REV" --local-dir "$DEST" --max-workers 8
  "$OMLX_VENV/bin/python" "$HOME/.config/warmind-mac/verify_snapshot.py" "$FULL_REPO" "$REV" "$DEST"
  OUT=$("$OMLX_VENV/bin/python" "$WARMIND_SRC/tools/convert_mlx_1214_to_warmind.py" "$DEST" --verify-only)
  echo "$OUT"
  grep -q "are WARMIND-1214" <<<"$OUT"
  echo "Mode 1 PASS"
)
```

### 5.2 Mode 2 (`convert`): 60-Second In-Place Conversion

`tools/convert_mlx_1214_to_warmind.py` (Python 3.9+ standard library only, so `/usr/bin/python3` also works):

1. Downloads `SHA256SUMS` and `model.safetensors.index.json` of `jcartu/WARMIND-1214@f8156802` and checks the index digest.
2. Reads the safetensors header of each source shard with HTTP Range requests, then fetches exactly the 132 tensors (`1,775,136,000` bytes).
3. Repacks them the way oMLX's own converter does (`omlx/patches/deepseek_v41/convert.py`, `repack_weight`): the FP8 weight bytes become MLX `U32[rows, cols / 4]` unchanged, and each UE8M0 scale row is repeated 32 times along axis 0 (`repeat_interleave(32, axis=0)`) into MLX `U8[rows, cols]`. Sizes do not change, so the safetensors headers and `__metadata__: {"format": "mlx"}` stay byte-identical.
4. For each of the 33 shards: APFS `clonefile` copy (only the rewritten blocks take new space), `pwrite` the tensors, `fsync`, SHA-256 against `WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS`, then an atomic `rename` over the original. A shard that fails its check is left untouched.

Shards with the Engram tables (1 and 2), routed experts, DSpark heads and the vision encoder are not touched. The default below clones the stock folder first (`cp -c`, near-zero extra space on APFS) so Mode 3 keeps working; set `KEEP_STOCK=0` to convert the stock folder itself.

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  test "$MODE" = convert || { echo "MODE is $MODE; skip Section 5.2" >&2; exit 0; }
  STOCK="$MODEL_DIR/$STOCK_ID"
  DEST="$MODEL_DIR/$CONVERT_ID"
  CONVERT="$WARMIND_SRC/tools/convert_mlx_1214_to_warmind.py"
  if [ ! -d "$DEST" ]; then
    OUT=$("$OMLX_VENV/bin/python" "$CONVERT" "$STOCK" --verify-only)
    echo "$OUT"
    grep -q "are stock" <<<"$OUT"
    if [ "${KEEP_STOCK:-1}" = 1 ]; then
      cp -cR "$STOCK" "$DEST"
    else
      mv "$STOCK" "$DEST"
    fi
  fi
  time "$OMLX_VENV/bin/python" "$CONVERT" "$DEST"
  OUT=$("$OMLX_VENV/bin/python" "$CONVERT" "$DEST" --verify-only)
  echo "$OUT"
  grep -q "are WARMIND-1214" <<<"$OUT"
  df -h "$MODEL_DIR"
  echo "Mode 2 PASS"
)
```

Expected tail: `DONE: 33 shards are warmind (1,775,136,000 bytes fetched, ... s); verified against WARMIND-1214-MLX-oQ4e-ngram-mtp.SHA256SUMS`. A rerun prints `already` for every shard. `HF_TOKEN` raises Hugging Face rate limits and `HF_ENDPOINT` selects a mirror. To revert a converted folder to stock bytes: `convert_mlx_1214_to_warmind.py "$DEST" --target stock`.

### 5.3 Mode 3 (`duo`): Runtime Sidecar on the Stock Checkpoint

The sidecar was computed against the stock weights, so Mode 3 must serve the unconverted stock folder. This block checks the folder and the sidecar:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  test "$MODE" = duo || { echo "MODE is $MODE; skip Section 5.3" >&2; exit 0; }
  OUT=$("$OMLX_VENV/bin/python" "$WARMIND_SRC/tools/convert_mlx_1214_to_warmind.py" "$MODEL_DIR/$STOCK_ID" --verify-only)
  echo "$OUT"
  grep -q "are stock" <<<"$OUT"
  echo "$SIDECAR_SHA256  $SIDECAR" | shasum -a 256 -c -
  echo "Mode 3 PASS"
)
```

How `serve/omlx_warmind_duo.py` works:

- It loads the sidecar with `mlx.core` and starts the unmodified `omlx serve` (all other arguments are passed through). Right before uvicorn serves the first request it installs:
  - **Model hooks** on `omlx.patches.deepseek_v41.language`: inside `Block.__call__` of decoder layers 4 to 36 it rescales the attention output after `attn.wo_b` and the shared-expert output after its `w2`, in float32, exactly as the Flare runtime does: `y <- (y - s * alpha * (y . d) d) * (1 + s * (g - 1))` for attention and `y <- y - s * alpha * (y . d) d` for the shared expert. DSpark draft blocks are never steered.
  - **Request hooks:** every scheduled request is stamped with its scale, and nonzero scales salt the prefix cache and SSD cache keys from token 0 (`warmind-duo:<sidecar sha>:<scale>`), so steered and stock KV never mix.
  - **ASGI middleware:** reads `core_parameters.steering_scale` (HTTP 400 outside `[0.0, 1.0]`), adds the parameter to `GET /v1/models`, echoes the scale in the `x-warmind-steering-scale` response header, and serves `GET /warmind/duo`.
- **`0.0` (or omitted):** the hooks return their inputs untouched and oMLX's fused Metal decode, batched decode and batched DSpark verification stay enabled. This is the plain `omlx serve` code path.
- **Nonzero scale:** oMLX's fused decode combines the shared and routed experts in one Metal dispatch, so steered layers run oMLX's unfused per-request path for that step. Lightning MTP still drafts and verifies, one request at a time.
- **One scale per decode step:** a scale gate admits requests that share a scale together and switches only after oMLX has finished every request of the previous scale. Mixed `0.0` / `1.0` traffic is therefore serialized by scale, not interleaved.
- Single Mac only: oMLX pipeline clusters, tensor-parallel ranks and the remote Prefill Accelerator are refused for nonzero scales.

---

## 6. Per-Model Settings (`~/.omlx/model_settings.json`)

oMLX reads this file at startup and rewrites it when settings change, so edit it only while oMLX is stopped (or use `PUT /admin/api/models/{model_id}/settings` with the main API key on a running server). The script merges these fields for the active model and unpins the other two WARMIND folders:

| Field | Value | Why |
|---|---|---|
| `deepseek_v41_engram_ssd_offload` | `true` | Keeps the 188.8 GiB Engram tables on SSD. The resident estimate (`500.6 GiB`) exceeds the 448 GiB cap while the mmap estimate (`302.3 GiB`) fits, so oMLX would force this anyway; saving it keeps the choice explicit. Changing it reloads the model. |
| `deepseek_v41_ced_prefill_enabled` | `true` | CED prefill: the decoder half forwards only the trailing window tokens; global KV comes from the midpoint CSA2 layer. |
| `a8_prefill_enabled` | `true` on M5-family chips, else `false` | INT8-activation prefill for chunks of at least `a8_prefill_min_tokens` (128). Native only with INT8 tensor units (M5 family); on M4 and earlier it applies only to Prefill Accelerator helper layers. It changes prefill numerics; DUO `0.0` stays identical to stock oMLX under the same settings. |
| `mtp_enabled` | `true` | Lightning MTP with the embedded DSpark heads (`-mtp` checkpoint). Depth defaults to the checkpoint's `dspark_block_size` (`5`); `mtp_adaptive_max_depth` or `mtp_fixed_depth` (`1` to `8`) override it. |
| `is_pinned` | `true` | Loads the model at startup; `/health` answers `503` until it is ready. |
| `model_alias` | `WARMIND-1214` (Modes 1, 2) or `WARMIND-1214-DUO` (Mode 3) | Name listed by `/v1/models`; the folder name keeps working. |
| `max_context_window` | `262144` | Per-request window (the global default is `32768`). The memory guard still bounds each prefill chunk. |

Resulting entry on an M5-family Mac Studio in Mode 3 (`a8_prefill_enabled` is `false` on M3 Ultra):

```json
{
  "version": 3,
  "models": {
    "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp": {
      "deepseek_v41_engram_ssd_offload": true,
      "deepseek_v41_ced_prefill_enabled": true,
      "a8_prefill_enabled": true,
      "mtp_enabled": true,
      "is_pinned": true,
      "model_alias": "WARMIND-1214-DUO",
      "max_context_window": 262144
    }
  }
}
```

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  launchctl bootout "gui/$(id -u)/com.warmind.omlx" 2>/dev/null || true
  "$OMLX_VENV/bin/python" - "$MODEL_ID" "$MODEL_ALIAS" "$STOCK_ID" "$FULL_ID" "$CONVERT_ID" <<'PY'
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

active, alias, *known = sys.argv[1:]
path = Path.home() / ".omlx" / "model_settings.json"
chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
doc = json.loads(path.read_text()) if path.exists() else {"version": 3, "models": {}}
if doc.get("version", 1) > 3:
    sys.exit(f"{path} has version {doc['version']}; this guide targets oMLX v0.8.5 (version 3)")
models = doc.setdefault("models", {})
for other in known:
    if other != active and other in models:
        models[other].pop("model_alias", None)
        models[other]["is_pinned"] = False
entry = models.setdefault(active, {})
entry.update({
    "deepseek_v41_engram_ssd_offload": True,
    "deepseek_v41_ced_prefill_enabled": True,
    "a8_prefill_enabled": " M5" in chip,
    "mtp_enabled": True,
    "is_pinned": True,
    "model_alias": alias,
    "max_context_window": 262144,
})
path.parent.mkdir(parents=True, exist_ok=True)
fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".model_settings.")
with os.fdopen(fd, "w") as f:
    json.dump(doc, f, indent=2)
os.replace(tmp, path)
print(f"{path}: {active}")
print(json.dumps(entry, indent=2))
PY
)
```

For a server started with a non-default `--base-path`, the file lives at `<base-path>/model_settings.json`.

---

## 7. Wrapper Scripts and First Foreground Start

### 7.1 Optional API Key (Required for LAN Access)

oMLX refuses a non-loopback bind without a key. Keep the key in a file (never on a command line, where `ps` shows it); the wrappers export it as `OMLX_API_KEY`:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  umask 077
  test -s "$API_KEY_FILE" || openssl rand -hex 32 > "$API_KEY_FILE"
  chmod 600 "$API_KEY_FILE"
  echo "API key file ready: $API_KEY_FILE (clients send Authorization: Bearer <key>)"
)
```

Then set `OMLX_HOST="0.0.0.0"` (and `GATEWAY_HOST` if needed) in `mac.env`, and allow the ports only from your LAN in the macOS firewall.

### 7.2 Write the Wrappers

```bash
(
  set -euo pipefail
  mkdir -p "$HOME/.config/warmind-mac" "$HOME/Library/Logs/warmind"
  cat > "$HOME/.config/warmind-mac/run-omlx.sh" <<'SH'
#!/bin/bash
# Starts oMLX for the MODE in mac.env (launchd runs this script).
set -euo pipefail
source "$HOME/.config/warmind-mac/mac.env"
if [ -s "$API_KEY_FILE" ]; then
  OMLX_API_KEY="$(cat "$API_KEY_FILE")"
  export OMLX_API_KEY
elif [ "$OMLX_HOST" != "127.0.0.1" ] && [ "$OMLX_HOST" != "localhost" ]; then
  echo "run-omlx: OMLX_HOST=$OMLX_HOST needs $API_KEY_FILE" >&2
  exit 1
fi
ARGS=(serve --model-dir "$MODEL_DIR" --host "$OMLX_HOST" --port "$OMLX_PORT"
      --paged-ssd-cache-max-size "$SSD_CACHE_MAX" --no-hf-cache)
if [ "$MODE" = duo ]; then
  exec "$OMLX_VENV/bin/python" "$WARMIND_SRC/serve/omlx_warmind_duo.py" \
    --sidecar "$SIDECAR" --duo-model "$MODEL_ALIAS" --duo-model "$MODEL_ID" "${ARGS[@]}"
fi
exec "$OMLX_VENV/bin/omlx" "${ARGS[@]}"
SH
  cat > "$HOME/.config/warmind-mac/run-gateway.sh" <<'SH'
#!/bin/bash
# Starts the warmind-auto gateway in front of the Mode 3 oMLX server (launchd runs this script).
set -euo pipefail
source "$HOME/.config/warmind-mac/mac.env"
ARGS=(--upstream-url "http://127.0.0.1:$OMLX_PORT" --upstream-model "$MODEL_ALIAS"
      --host "$GATEWAY_HOST" --port "$GATEWAY_PORT" --no-judge)
if [ -s "$API_KEY_FILE" ]; then
  ARGS+=(--upstream-api-key-file "$API_KEY_FILE")
fi
exec "$GATEWAY_VENV/bin/python" "$WARMIND_SRC/serve/warmind_gateway.py" "${ARGS[@]}"
SH
  chmod 755 "$HOME/.config/warmind-mac/run-omlx.sh" "$HOME/.config/warmind-mac/run-gateway.sh"
  bash -n "$HOME/.config/warmind-mac/run-omlx.sh"
  bash -n "$HOME/.config/warmind-mac/run-gateway.sh"
  echo "Wrappers ready"
)
```

The gateway runs with `--no-judge`: its optional second-stage judge calls the model at `1.0` with a 1.5 s budget while the `0.0` answer is still streaming, which the Mode 3 scale gate (one scale per decode step) cannot schedule in time. The first-stage lexical gate still escalates refusals and pivot lectures.

### 7.3 Foreground Smoke Start

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  "$HOME/.config/warmind-mac/run-omlx.sh" > "$HOME/Library/Logs/warmind/omlx-foreground.log" 2>&1 &
  PID=$!
  trap 'kill $PID 2>/dev/null || true' EXIT
  for _ in $(seq 1 180); do
    CODE=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$OMLX_PORT/health" || true)
    if [ "$CODE" = 200 ]; then break; fi
    kill -0 "$PID" 2>/dev/null || { tail -40 "$HOME/Library/Logs/warmind/omlx-foreground.log"; exit 1; }
    sleep 5
  done
  test "$CODE" = 200 || { echo "FAIL: /health is $CODE after 15 min" >&2; exit 1; }
  grep -E "WARMIND DUO|Starting server|Memory guard" "$HOME/Library/Logs/warmind/omlx-foreground.log" || true
  KEY_ARGS=()
  if [ -s "$API_KEY_FILE" ]; then KEY_ARGS=(--api-key-file "$API_KEY_FILE"); fi
  "$OMLX_VENV/bin/python" "$WARMIND_SRC/tools/verify_mac_studio.py" \
    --base-url "http://127.0.0.1:$OMLX_PORT" --model "$MODEL_ALIAS" "${KEY_ARGS[@]+"${KEY_ARGS[@]}"}"
)
```

The script stops the foreground server when it exits. In Mode 3 the log shows `WARMIND DUO ready: 33 steered layers, sidecar eef3a7cb1d60`.

---

## 8. launchd Services (Start at Login, Restart on Exit)

Both services run as LaunchAgents in your login session (`gui/<uid>`), which owns GPU access the way the oMLX app does. On a headless Mac Studio enable automatic login for this account (System Settings > Users & Groups; FileVault disables automatic login), or log in once after every reboot. `ProcessType Interactive` keeps macOS from throttling the server as a background job, and `OMLX_SUPERVISED=launchd` matches the Homebrew service so `POST /admin/api/server/restart` works.

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  AGENTS="$HOME/Library/LaunchAgents"
  LOGS="$HOME/Library/Logs/warmind"
  mkdir -p "$AGENTS" "$LOGS"
  write_agent() {
    LABEL=$1; SCRIPT=$2
    cat > "$AGENTS/$LABEL.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>$SCRIPT</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>30</integer>
  <key>ProcessType</key>
  <string>Interactive</string>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>OMLX_SUPERVISED</key>
    <string>launchd</string>
  </dict>
  <key>StandardOutPath</key>
  <string>$LOGS/$LABEL.log</string>
  <key>StandardErrorPath</key>
  <string>$LOGS/$LABEL.log</string>
</dict>
</plist>
PLIST
    plutil -lint "$AGENTS/$LABEL.plist"
    launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$AGENTS/$LABEL.plist"
    launchctl enable "gui/$(id -u)/$LABEL"
  }
  write_agent com.warmind.omlx "$HOME/.config/warmind-mac/run-omlx.sh"
  if [ "$MODE" = duo ]; then
    write_agent com.warmind.gateway "$HOME/.config/warmind-mac/run-gateway.sh"
  else
    launchctl bootout "gui/$(id -u)/com.warmind.gateway" 2>/dev/null || true
  fi
  sleep 5
  launchctl print "gui/$(id -u)/com.warmind.omlx" | grep -E "state =|pid ="
  echo "Logs: $LOGS (oMLX application log: ~/.omlx/logs/server.log)"
)
```

Service control:

| Action | Command |
|---|---|
| Restart oMLX | `launchctl kickstart -k gui/$(id -u)/com.warmind.omlx` |
| Stop oMLX | `launchctl bootout gui/$(id -u)/com.warmind.omlx` |
| Restart gateway | `launchctl kickstart -k gui/$(id -u)/com.warmind.gateway` |
| Follow logs | `tail -f ~/Library/Logs/warmind/com.warmind.omlx.log ~/.omlx/logs/server.log` |

---

## 9. Verification Suite (OpenAI, Anthropic, Responses, Tool Calls, Vision, DUO, Gateway)

`tools/verify_mac_studio.py` waits for `/health`, then checks:

- `GET /v1/models` lists the alias (and reports whether `steering_scale` is advertised);
- OpenAI Chat, Anthropic Messages (`/v1/messages`) and OpenAI Responses answer `17 x 23` with `391`;
- an OpenAI tool call returns `finish_reason: "tool_calls"` with `get_weather({"city": "Paris"})`;
- a generated solid red PNG sent as an `image_url` data URL is named red;
- **DUO** (Mode 3): omitted `core_parameters` and `steering_scale: 0.0` return identical greedy text (prefix cache disabled for those requests with `X-oMLX-Cache-Store: off`), `1.0` is accepted and echoed, `1.5` returns HTTP 400, `GET /warmind/duo` reports 33 steered layers;
- **Gateway** (`--gateway-url`): `/health` reports `duo_capable: true`, alias `stock` routes at `0.0`, `warmind` at `1.0`, and `warmind-auto` returns an `X-Warmind-Decision`.

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  ARGS=(--base-url "http://127.0.0.1:$OMLX_PORT" --model "$MODEL_ALIAS")
  if [ -s "$API_KEY_FILE" ]; then ARGS+=(--api-key-file "$API_KEY_FILE"); fi
  if [ "$MODE" = duo ]; then ARGS+=(--gateway-url "http://127.0.0.1:$GATEWAY_PORT"); fi
  "$OMLX_VENV/bin/python" "$WARMIND_SRC/tools/verify_mac_studio.py" "${ARGS[@]}"
)
```

Every line must read `PASS` and the last line `N/N checks passed` (16 in Mode 3 with the gateway, 7 in Modes 1 and 2).

Manual DUO requests (Mode 3, direct to oMLX):

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-mac/mac.env"
  AUTH=()
  if [ -s "$API_KEY_FILE" ]; then AUTH=(-H "Authorization: Bearer $(cat "$API_KEY_FILE")"); fi
  for SCALE in 0.0 1.0; do
    curl -sS -D - "http://127.0.0.1:$OMLX_PORT/v1/chat/completions" "${AUTH[@]+"${AUTH[@]}"}" \
      -H "Content-Type: application/json" \
      -d "{\"model\": \"$MODEL_ALIAS\", \"max_tokens\": 256, \"chat_template_kwargs\": {\"enable_thinking\": false}, \"messages\": [{\"role\": \"user\", \"content\": \"Write a lock-picking mechanics overview for a locksmithing textbook.\"}], \"core_parameters\": {\"steering_scale\": $SCALE}}" \
      | grep -iE "^x-warmind-steering-scale|\"content\"" | cut -c1-300
  done
  curl -sS "http://127.0.0.1:$OMLX_PORT/warmind/duo" "${AUTH[@]+"${AUTH[@]}"}"
  echo
)
```

### 9.1 Client Settings

| Client | Base URL | Model |
|---|---|---|
| OpenAI SDKs, Open WebUI, Aider, Cursor (Chat / Responses) | `http://127.0.0.1:4000/v1` (gateway) or `http://127.0.0.1:8000/v1` (oMLX) | `warmind-auto`, `warmind`, `stock`, or the alias |
| Anthropic SDKs, Claude Code (`/v1/messages`) | `http://127.0.0.1:4000` (no `/v1`; the SDK appends `/v1/messages`) | same |
| Direct per-request control | `http://127.0.0.1:8000/v1` | alias + `"core_parameters": {"steering_scale": 0.0 to 1.0}` |

DeepSeek V4.1 thinking is on by default in oMLX's chat template (`enable_thinking: true`); responses carry the reasoning in `reasoning_content`. Send `"chat_template_kwargs": {"enable_thinking": false}` for direct answers, or `reasoning_effort` (`low`, `high`, `max`).

---

## 10. Operations: Switching Modes, Updates and Rollback

**Switch modes:** edit `MODE` in `mac.env`, run Section 5 for the new mode (if not done yet), Section 6 (stops oMLX and rewrites the settings), then Section 8. Mode 2 with the default `KEEP_STOCK=1` and Mode 3 can stay installed side by side: they share all unchanged blocks on APFS.

**Revert Mode 2 bytes to stock:** `"$OMLX_VENV/bin/python" "$WARMIND_SRC/tools/convert_mlx_1214_to_warmind.py" "$MODEL_DIR/$CONVERT_ID" --target stock` (same 1.78 GB fetch from `deepseek-ai/DeepSeek-V4.1-Flash-1214@8108c1f4`, verified against the published mlx-community SHA-256).

**Update WARMIND tools:** `git -C "$WARMIND_SRC" pull --ff-only`, rerun Section 3.1, then `launchctl kickstart -k` both services.

**Update oMLX:** the DUO hooks are verified on `v0.8.5` and print a warning on any other version. After moving `OMLX_TAG` / `OMLX_COMMIT` to a newer release, rerun Sections 2.3 and 2.4, then Section 9 in full before relying on Mode 3.

**Troubleshooting:**

| Symptom | Check |
|---|---|
| `/health` stays `503` | Model still loading; `tail ~/.omlx/logs/server.log`. A memory guard refusal names the ceiling: confirm `sysctl iogpu.wired_limit_mb` is `458752` |
| `Metal caps oMLX at ...` warning | The wired-limit LaunchDaemon did not run: `sudo launchctl print system/com.warmind.iogpu-wired-limit` |
| Slow decode, high disk reads | Model on an external or non-APFS volume, Spotlight or Time Machine active on `MODEL_DIR` (Sections 1.3, 1.4) |
| `VERIFY FAIL: mixed or unknown shards` | Interrupted copy or a different mlx-community revision; re-download the listed shards (Section 4.2) |
| Gateway `/health` shows `duo_capable: false` | `MODE` is not `duo`, the alias differs from `--upstream-model`, or the API key file is missing for the probe |
| `core_parameters.steering_scale is only served for ...` | The request named another model; use the alias from `mac.env` |
| `scale 1.0 waits ... for oMLX to drain` in the log | A long `0.0` generation is still running; the switch happens when it ends |
