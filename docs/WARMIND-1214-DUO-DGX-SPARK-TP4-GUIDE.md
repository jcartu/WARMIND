# WARMIND 1214 CSF DUO + Auto on DGX Spark (TP4) - Agent Runbook

This runbook lets an autonomous coding agent (or operator) either **upgrade the existing Dec 6 `WARMIND-1017` 4-Spark install in place** or perform a **clean fresh install** to build, export, verify, and serve **WARMIND 1214 CSF DUO** (`DeepSeek-V4.1-Flash-1214` with per-request runtime steering `core_parameters.steering_scale` in `[0.0, 1.0]`) plus **Auto mode** (`warmind-auto`) or the **Rust static proxy** (`warmind-proxy`) on a **4x NVIDIA DGX Spark (`GB10` / `sm_121`, 128 GB unified memory per node) TP4 cluster** on a 200 Gb/s ConnectX-7 RoCEv2 fabric, using [Hyperflare](https://github.com/NVIDIA/hyperflare-inference).

All code repositories are pinned to verified commits, the base checkpoint is pinned to the recipe's own Hugging Face revision, and the sidecar is SHA-256 verified so all 4 Sparks run matching builds:

- **Flare runtime (`NVIDIA/hyperflare-inference` + PR `#1233` fix for `#1232`):** `126b8d0c1f31ca40eaf5f6ea0a29aef2b767d992` (`jcartu:fix/selene-eviction-backlog-1232` on `main` `f8be69c0a6`), backward-compatible with `c9c0c364` / `v0.7.5` cores (**Execution ABI `6`, RoCE Proxy ABI `15`**) and fixing the multi-host `--prefix-cache-disk` serving eviction 64-frame backlog stop (`NVIDIA/hyperflare-inference#1232`).
- **Recipes + `ignition` Python env (`local-inference-lab/hyperflare-blackwell-recipes`, formerly `hyperflare-recipes`):** `8b3f1bccb15081df973e6d62da1f382de5937c57` (`main`, just before `#283`), resolved against `local-inference-lab/flashinfer@4d616af20c564c4516a2355927221e2f7d1f3091` (includes `local-inference-lab/flashinfer#540` `prefill_mg` v24 fixing the SM121 `prefill6144` idle-IO-warp `mbarrier` deadlock in `NVIDIA/hyperflare-inference#1134`) and `nvidia-cutlass-dsl==4.8.1` (pinned by `ignition[prepare]`). Avoid `5baddad9`, which breaks `--row-shard-prefill` over RoCE (`local-inference-lab/hyperflare-blackwell-recipes#477`; `#483` also hits `engram.py:2876`).
- **Unmodified base checkpoint:** `deepseek-ai/DeepSeek-V4.1-Flash-1214`, revision `8108c1f477ea07125394e8be834696f6f9b13cfe` (MIT, 48 indexed shards, `510,286,023,000` bytes / ~475 GiB). Recipe alias: `deepseek-v4.1-flash-1214`.
- **Steering Sidecar Note:** Standalone WARMIND steering sidecars are no longer distributed publicly. Use the pre-built community 4x DGX Spark DUO core below, or supply your own compatible `--steering-sidecar` file when self-exporting.
- **Auto gateway & Rust static proxy (`jcartu/WARMIND`):** `040328d9ccbae237b0c380de56fd4f688efc3145` (`serve/warmind_gateway.py` and `serve/warmind-proxy/`).
- **Pre-built community 4x DGX Spark (`GB10 TP4`) DUO core (recommended shortcut to skip local compilation):** [`JMNI-Labs/DeepSeek-V4.1-Flash-1214-WARMIND-DUO-FLARE-GB10`](https://huggingface.co/JMNI-Labs/DeepSeek-V4.1-Flash-1214-WARMIND-DUO-FLARE-GB10) (exported by `kyozel` and `nero` on 4x GB10 dual-rail ConnectX-7 RoCEv2).

> **Field Verification & Runbook Changelog (Credit: Ilya):** End-to-end verified on a 4x DGX Spark (`GB10` / `sm_121`) TP4 cluster (2 rails/peer at TC 106, `~2 h 25 min` clean exit-0 export, `12.66M` KV/rank, zero swap, `steering_scale` `0.0` / `1.0` verified; field reference telemetry up to `13.4K tok/s` `128K` prefill and `~300 tok/s` aggregate at `1K x 32`). Thanks to **Ilya** for field-testing and reporting four critical fixes folded into this runbook:
> 1. Pinned `RECIPES_REV` to `8b3f1bcc` (`main` before `#283`) paired with `flashinfer@4d616af2` and Flare `126b8d0c`, avoiding `5baddad9`'s `--row-shard-prefill` RoCE regression (`hyperflare-blackwell-recipes#477`; `#483` hits `engram.py:2876`). Note: `local-inference-lab/hyperflare-blackwell-recipes#492` is unverified on multi-host RoCEv2 clusters, so keep `8b3f1bcc` pinned unless you explicitly validate newer commits on 4x Spark RoCE.
> 2. Updated Section 5.1 serving flags for `NVIDIA/hyperflare-inference#1178` (`51b76bad` in `126b8d0c`): removed `--mtp-max-verification-token-budget`, `--mtp-adaptive-verification-alpha`, and `--scheduler-*` CLI flags (budget `256` and alpha `1.0` are now defaults; `--scheduler-checkpoint-extra-work-fraction` moved to `[server] scheduler_checkpoint_extra_work_fraction` in `config.toml`).
> 3. Added `--tensor-parallel 4` to every rank in manual `--rank` serving (Section 5 Option C) for builds prior to `NVIDIA/hyperflare-inference#1255` (fixing `#1253`).
> 4. Switched optional disk prefix-cache KV compression on GB10 from `--lossless-kv-compression gpu` to `--lossless-kv-compression cpu` (`NVIDIA/hyperflare-inference#1262`: export tuning picks RoCE grids using all 48 GB10 SMs, leaving `46 < 48` SMs if the GPU codec reserves 2 SMs).

---

## What Changed Since the Dec 6 `WARMIND-1017` Guide (Why Re-Export Is Needed)

- **Flare runtime `>= v0.7.4` / `c9c0c364` (RoCE Proxy ABI `15`):**
  - RoCE collective sequences, readiness flags, and credits are widened from 32-bit to 64-bit over an 8 KiB control page (`helios/src/execution/roce_proxy/abi.rs`: `ROCE_ABI_VERSION = 15`). Runtimes `<= v0.7.3` top out at proxy ABI `14` and **refuse** a core whose RoCE kernels record ABI `15` (`core RoCE kernels use proxy ABI 15, this runtime supports ...`). Every Spark (and any separate Orbit controller) must run `>= v0.7.4` **before** serving the 1214 core.
  - The `>= v0.7.4` runtime still accepts proxy ABI `9`, `10`, `11`, and `14` cores (`docs/multi-host.md`), so your retained 1017 core stays servable for rollback after the runtime upgrade.
  - Your work is merged in `main`: `HF#803` (per-host RoCE device and traffic-class selection), `HF#832`, and the GB10 `WFET` doorbell parking for the RoCE proxy's idle wait (`HF#931`). The execution manifest ABI is `6`.
  - **Dual-HCA RoCE `TP4` export issue `HF#957` is resolved in the pinned stack (`c9c0c364` + `flashinfer@03328b4a`):** all three failures surfaced during Dec 11-12 dual-rail exports are now merged upstream (`local-inference-lab/flashinfer#356` `86fa5adce1` fixing `comm.roce.scatter_gather` `gather_shards` planning-vs-compilation `ProgramKey` drift, `local-inference-lab/flashinfer#437` adding `_FusedMoeState.__b12x_dependencies__` for `prefill4096.layer0.experts`, and `HF#948` `7108f181d4` routing RoCE alignment/gather scratch into `retained_storage()` and clearing pre-capture cuBLAS workspaces on `CoreStorage.transient()` exit). Custom local path-source overrides in `pyproject.toml` or cherry-pick branches from Dec 11-12 (`HF#954` / `flashinfer#355`) are no longer needed; Sections 1 and 2.1 automatically stash any leftover tracked worktree edits before checking out the pinned commits, and Section 2.3 verifies dual-HCA `compile_roce` key parity (`5/5` programs, `0` unloaded carriers) across all 4 Sparks in 2 seconds before export.
- **Recipes moved back to upstream:** the `--steering-sidecar` DUO path is part of `local-inference-lab/hyperflare-blackwell-recipes` `main` (DeepSeek-V4.1 recipe), so `origin` moves from `jcartu/hyperflare-recipes.git` (`pr/low-rank-steering-sidecars`) to `https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git`.
  - Upstream ignores `uv.lock` in git, so bare `uv sync` resolves `ignition` and `flashinfer-python` from their `main` branches. Rank 0 now resolves `uv.lock` **once**, verifies the pins, and copies that exact lock to the 3 peers, then all 4 run `uv sync --locked` (Section 2). A stale untracked `uv.lock` from the Dec branch would otherwise pin `ignition dc1ec3fa` / `FlashInfer 20081509` without any warning, so Section 2.2 deletes it first.
  - `58c86ad8` dropped the `candidate_inputs` import from `hyperflare_recipes/components/attention_output.py` while the prequantized benchmark path still calls it (`NameError` during kernel tuning). Section 2.3 applies an idempotent one-line fix on all 4 Sparks. The function lives in `hyperflare_recipes.fixtures.resources` (`ignition.preparation.tuning` does **not** export it), which is the same import the upstream fix restores.
- **New TP4 SM121 export profile:** 8192-token prefill chunks, 256-row speculative capacity, 80 packed speculative graphs, NVFP4 draft head + FP8 Markov head, vocabulary-parallel DSpark sampling, row-sharded prefill + attention, and packed prefill (Section 4.2).
- **New 128 GiB unified-memory zero-swap serving profile:** `balanced` scheduler, adaptive MTP verification bounded to 256 rows, 16 GiB Engram row cache with resident scales and 4 disk workers, a 10 GiB free-memory reserve, and memory-sized KV (Section 5.1).
- **Cluster settings moved** to `~/.config/warmind-spark/cluster.env` (the Operator Configuration block below migrates an existing `~/warmind-tp4.env`).

### Dec 6 Flag Audit (Checked Against `flare-cli` / `ignition` Sources and `--help` at `c9c0c364`-Era `main`, Recipes `58c86ad8`)

| Dec 6 usage | 1214 status |
|---|---|
| `flare doctor`, `flare inspect CORE --tensor-parallel 4 --all --json` | Valid, unchanged (`flare doctor` exits `0` only when every verified check passes) |
| `flare agent install [--listen IP:PORT]`, `flare agent pair HOST --code CODE` | Valid, unchanged (`flare-agent` user unit) |
| `flare orbit run CORE` / `NODE:/abs/path` `--cluster --name --host --port` | Valid, unchanged; `flare orbit stop GROUP --cluster NAME` valid |
| `flare run --hosts H1,H2,H3`, `flare run --rank N --tensor-parallel 4 --rendezvous HOST:PORT` | Valid; pass `--tensor-parallel 4` on every manual `--rank` for builds before `#1255` (fixes `#1253`) |
| `--dangerously-accept-publisher NS --dangerously-approve-key FP` | Valid, unchanged |
| `--mtp-draft-tokens`, `--mtp-adaptive-verification`, `--embedding-table-storage disk`, `--prefix-cache-memory 0` | Valid, unchanged |
| `--scheduler-policy throughput`, `--mtp-max-verification-token-budget`, `--mtp-adaptive-verification-alpha` | **Removed** from `flare run` in `#1178` (`51b76bad` in `126b8d0c`); budget `256`, alpha `1.0`, and balanced scheduling are defaults (`scheduler_checkpoint_extra_work_fraction` lives under `[server]` in `config.toml`) |
| `ignition export ... --ranks --rendezvous --gpus --steering-sidecar --max-concurrency --autotune-effort --verbose` | Valid, unchanged |
| `ignition join ADDR:PORT --rank R --ranks 4 --gpu 0` | Valid, unchanged |
| `ignition export deepseek-ai/DeepSeek-V4.1-Flash-1017` | **Replaced** by `deepseek-ai/DeepSeek-V4.1-Flash-1214` (alias `deepseek-v4.1-flash-1214`) |
| `git fetch .../jcartu/hyperflare-recipes.git pr/low-rank-steering-sidecars` + `uv sync --locked` on a tracked lock | **Replaced** by upstream `origin` + Rank 0 `uv lock` + distributed `uv sync --locked` |
| `ignition keygen --directory --name --namespace`, `ignition sign --output --official-source` | Valid, unchanged |

> **Note:** The 1214 core must be re-exported: the base weights changed, the sidecar changed, and `c9c0c364` ignition captures proxy ABI `15` RoCE kernels.

---

## Operator Configuration File (Persist Across Shells on All 4 Sparks)

All blocks source `~/.config/warmind-spark/cluster.env`, so variables survive separate agent commands and `tmux` shells. Run this on **each Spark** (and on a separate Orbit controller if you use one). If a Dec 6 `~/warmind-tp4.env` exists, it is migrated (dropping the old `CORE`, `PUB_NS`, `PUB_FP`, and `GROUP_NAME`); otherwise a template is written. Then edit every `REPLACE_WITH_*` value and set `RANK="0"` on Rank 0 and distinct `RANK="1"`, `"2"`, `"3"` on the three worker Sparks:

```bash
(
  set -euo pipefail
  ENV_DIR="$HOME/.config/warmind-spark"
  ENV_FILE="$ENV_DIR/cluster.env"
  mkdir -p "$ENV_DIR"
  chmod 700 "$ENV_DIR"
  if [ -f "$ENV_FILE" ]; then
    echo "Keeping existing $ENV_FILE"
  elif [ -f "$HOME/warmind-tp4.env" ]; then
    grep -Ev '^export (CORE|PUB_NS|PUB_FP|GROUP_NAME|FLARE_BIN|ROCE_TOPOLOGY_FLAG|ROCE_SERVE_FLAGS|RECIPES_REV|OLD_GROUP_NAME)=' "$HOME/warmind-tp4.env" > "$ENV_FILE.tmp"
    cat <<'EOF' >> "$ENV_FILE.tmp"
export GROUP_NAME="warmind-1214-duo"
export OLD_GROUP_NAME="warmind-1017-duo"
export FLARE_BIN="/usr/local/bin/flare"
export RECIPES_REV="8b3f1bccb15081df973e6d62da1f382de5937c57"
export ROCE_TOPOLOGY_FLAG=""
export ROCE_SERVE_FLAGS=""
EOF
    mv "$ENV_FILE.tmp" "$ENV_FILE"
    echo "Migrated ~/warmind-tp4.env to $ENV_FILE"
  else
    cat <<'EOF' > "$ENV_FILE"
export PATH="/usr/local/bin:/usr/local/cuda/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export RANK0_IP="REPLACE_WITH_RANK0_IPV4"
export PEER1_IP="REPLACE_WITH_RANK1_IPV4"
export PEER2_IP="REPLACE_WITH_RANK2_IPV4"
export PEER3_IP="REPLACE_WITH_RANK3_IPV4"
export RANK="0"
export CLUSTER="REPLACE_WITH_ORBIT_CLUSTER"
export GROUP_NAME="warmind-1214-duo"
export OLD_GROUP_NAME="warmind-1017-duo"
# Optional: if your Orbit controller is NOT Rank 0, set RANK0_NODE to Rank 0's paired Orbit node name:
export RANK0_NODE=""
# Optional: if flare-agent uses a custom listener (e.g. "--listen HOST_IP:29900"), set it here:
export EXTRA_AGENT_ARGS=""
# Section 1 sets this to /usr/bin/flare (apt) or /usr/local/bin/flare (source build):
export FLARE_BIN="/usr/local/bin/flare"
# Recipes commit used on all 4 Sparks (Section 2); change only to one agreed newer origin/main SHA:
export RECIPES_REV="8b3f1bccb15081df973e6d62da1f382de5937c57"
# Empty on a QSFP switch. Direct-cabled ring/chain only: see Section 4.2 and Section 5.1.
export ROCE_TOPOLOGY_FLAG=""
export ROCE_SERVE_FLAGS=""
EOF
    echo "Wrote template $ENV_FILE; edit every REPLACE_WITH_* value now"
  fi
  chmod 600 "$ENV_FILE"
)
```

All verification blocks run inside subshells `( set -euo pipefail; ... )` so a failing check never closes an interactive `tmux` shell, and all mandatory Python checks use explicit `sys.exit(...)` failures rather than `assert` (so `PYTHONOPTIMIZE=1` cannot disable them).

---

## 0. Preflight Checks, Preparation Token, Base Checkpoint & Stopping Old Services (All 4 Sparks)

Run Sections 0.1, 0.2, and 0.3 **before** stopping the running 1017 service so missing tools, bad placeholders, SSH issues, insufficient disk space, or a missing base checkpoint are resolved before downtime.

### 0.1 Verify GPU, Toolchain, Python/Rust Versions, RDMA, Config, 4-Node SSH & Disk Space (All 4 Sparks)
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"

  # Reject unedited placeholders and invalid ranks
  for VAR in RANK0_IP PEER1_IP PEER2_IP PEER3_IP; do
    VAL="${!VAR:-}"
    if [ -z "$VAL" ] || [[ "$VAL" == REPLACE_WITH_* ]]; then
      echo "Set $VAR in ~/.config/warmind-spark/cluster.env" >&2
      exit 1
    fi
  done
  case "${RANK:-}" in
    0|1|2|3) ;;
    *) echo "RANK must be 0, 1, 2, or 3 (got '${RANK:-}')" >&2; exit 1 ;;
  esac

  for tool in uv cargo rustc git curl sha256sum python3 nvcc ss tmux ssh scp base64; do
    command -v "$tool" >/dev/null || { echo "MISSING REQUIRED TOOL: $tool" >&2; exit 1; }
  done

  GPU_INFO=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)
  RUSTC_VER=$(rustc --version)

  # Enforce distinct IPs, Python >= 3.11, rustc >= 1.88, GB10/12.1 GPU, and cache-aware per-mount free space
  # against Ignition's effective [paths] hub_cache and core_cache from ~/.config/flare/config.toml:
  python3 - "$RANK" "$RANK0_IP" "$PEER1_IP" "$PEER2_IP" "$PEER3_IP" "$GPU_INFO" "$RUSTC_VER" <<'PY'
import json, os, pathlib, re, shutil, sys, tomllib

rank, r0, p1, p2, p3, gpu_info, rustc_ver = sys.argv[1:]
ips = [r0, p1, p2, p3]
if len(set(ips)) != 4:
    sys.exit(f"FAIL: all 4 Spark IP addresses must be distinct: {ips}")
if sys.version_info < (3, 11):
    sys.exit(f"FAIL: Python 3.11+ required for tomllib, got {sys.version}")
m = re.search(r"rustc\s+(\d+)\.(\d+)", rustc_ver)
if not m or (int(m.group(1)), int(m.group(2))) < (1, 88):
    sys.exit(f"FAIL: rustc >= 1.88 required, got {rustc_ver!r}")
if "12.1" not in gpu_info:
    sys.exit(f"FAIL: expected SM 12.1 (GB10) GPU, got {gpu_info!r}")

cfg_path = pathlib.Path.home() / ".config/flare/config.toml"
paths_cfg = {}
if cfg_path.is_file():
    paths_cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8")).get("paths", {})

hub_cache = pathlib.Path(paths_cfg.get("hub_cache") or "~/.cache/huggingface/hub").expanduser()
core_val = paths_cfg.get("core_cache") or paths_cfg.get("package_cache")
if core_val:
    core_cache = pathlib.Path(core_val).expanduser()
else:
    canonical = pathlib.Path.home() / ".cache/flare/cores"
    legacy = canonical.with_name("packages")
    core_cache = legacy if (not canonical.exists() and legacy.is_dir()) else canonical

def existing_anchor(p: pathlib.Path) -> pathlib.Path:
    cur = p
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur

GB = 1e9
GIB = 1 << 30
hub_anchor = existing_anchor(hub_cache)
core_anchor = existing_anchor(core_cache)
hub_free = shutil.disk_usage(hub_anchor).free
core_free = shutil.disk_usage(core_anchor).free
same_mount = os.stat(hub_anchor).st_dev == os.stat(core_anchor).st_dev

# Match ignition's snapshot check for the recipe-pinned 1214 revision:
snap = hub_cache / "models--deepseek-ai--DeepSeek-V4.1-Flash-1214" / "snapshots" / "8108c1f477ea07125394e8be834696f6f9b13cfe"
cached = False
idx_path = snap / "model.safetensors.index.json"
if idx_path.is_file():
    try:
        wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        shards = set(wm.values())
        cached = bool(shards) and all(s.endswith(".safetensors") and (snap / s).is_file() for s in shards)
    except (OSError, ValueError, AttributeError):
        cached = False

print(f"GPU: {gpu_info.strip()} | Python: {sys.version.split()[0]} | {rustc_ver}")
print(f"Effective paths: hub_cache={hub_cache} ({hub_free / GB:.1f} GB free), core_cache={core_cache} ({core_free / GB:.1f} GB free), same_mount={same_mount}")
if rank == "0":
    print(f"Rank 0 base checkpoint (rev 8108c1f4) fully cached: {cached}")
    if same_mount:
        need = 550 * GB if cached else 1050 * GB
        if core_free < need:
            sys.exit(f"FAIL: Rank 0 shared cache mount has {core_free / GB:.1f} GB free (< {need / GB:.0f} GB; checkpoint cached={cached})")
    else:
        if core_free < 550 * GB:
            sys.exit(f"FAIL: Rank 0 core_cache mount has {core_free / GB:.1f} GB free (< 550 GB for the ~523 GB TP4 core)")
        if not cached and hub_free < 550 * GB:
            sys.exit(f"FAIL: Rank 0 hub_cache mount has {hub_free / GB:.1f} GB free (< 550 GB for the ~510 GB base checkpoint)")
else:
    if core_free < 150 * GIB:
        sys.exit(f"FAIL: Worker rank {rank} core_cache mount has {core_free / GIB:.1f} GiB free (< 150 GiB)")
print("Preflight version, GPU, and disk check PASS")
PY

  # Avoid grep -q under pipefail (grep -q early exit triggers SIGPIPE on ldconfig)
  ldconfig -p | grep -F "libibverbs.so.1" >/dev/null || {
    echo "MISSING libibverbs.so.1 (install rdma-core / libibverbs1)" >&2
    exit 1
  }

  # On Rank 0, verify passwordless SSH to all 3 peers and that each peer's RANK matches its address:
  if [ "$RANK" = "0" ]; then
    EXPECTED=1
    for PEER in "$PEER1_IP" "$PEER2_IP" "$PEER3_IP"; do
      ssh -o BatchMode=yes "$PEER" true || { echo "FAIL: passwordless SSH from Rank 0 to $PEER failed (add key & known_hosts)" >&2; exit 1; }
      PEER_RANK=$(ssh -o BatchMode=yes "$PEER" 'source "$HOME/.config/warmind-spark/cluster.env" && printf "%s" "$RANK"')
      test "$PEER_RANK" = "$EXPECTED" || { echo "FAIL: $PEER has RANK=$PEER_RANK, expected $EXPECTED" >&2; exit 1; }
      EXPECTED=$((EXPECTED + 1))
    done
    echo "Rank 0 -> 3 peer SSH and RANK mapping check PASS"
  fi
  echo "All Section 0.1 preflight checks PASS"
)
```

- **Host prerequisites:**
  - `sudo` access on all 4 Sparks (used to install `flare`, and flush Linux page cache; verify `sudo -n true` if running unattended).
  - Passwordless key-based SSH (`ssh -o BatchMode=yes`, peer host keys in `known_hosts`) from Rank 0 to `PEER1_IP`, `PEER2_IP`, `PEER3_IP` as the same service account.
  - Each Spark's `RANK` must match its physical role (`0` on `RANK0_IP`, `1` on `PEER1_IP`, `2` on `PEER2_IP`, `3` on `PEER3_IP`); Rank 0 checks this over SSH above.
  - For Orbit / `--hosts` agent modes: user systemd (`systemctl --user`) must be active.
- **Disk space guidelines:**
  - DeepSeek-V4.1-Flash CSF weights (~298 GiB across TP4, ~75 GiB per Spark) plus Engram tables total ~487 GiB (~523 GB) in Rank 0's core cache; Rank 0 distributes each peer only its own rank's files.
  - **Rank 0:** about **1.05 TB free** when `hub_cache` and `core_cache` share one mount and revision `8108c1f4` is not yet cached (~510 GB checkpoint + ~523 GB core), or **550 GB** on `core_cache` once the checkpoint is cached.
  - **Ranks 1..3:** at least **150 GiB free** on `core_cache`.
  - If the retained 1017 checkpoint and core leave too little room on Rank 0, list them with `flare models list` and remove an old version with `flare models remove MODEL@VERSION` after cutover (keep the 1017 core if space allows; it is your rollback).
- **Network & QSFP switch firewall requirements (`docs/multi-host.md`):**
  - On a **QSFP switch**, all 4 Sparks need configured ConnectX-7 IPv4 subnets and unrestricted peer-to-peer reachability on the trusted cluster fabric (leave `ROCE_TOPOLOGY_FLAG` empty).
  - Required ports on the trusted fabric: TCP `29500` (preparation rendezvous), TCP `29800` (serving rendezvous), TCP `29900` (Orbit / `--hosts` agent control), plus dynamically allocated TCP ports on the CX7 interfaces for TCPStore/Gloo coordination, per-rank core payload distribution, and the host prefix record service.
- **Hugging Face authentication (only if needed):** if your environment requires an HF token, run `uvx --from huggingface-hub hf auth login` on Rank 0 before Section 0.3.

### 0.2 Inventory, Provision & Verify the Shared Preparation Token (All 4 Sparks)
Multi-host `ignition export` / `ignition join` requires an identical preparation token (`>= 32` non-whitespace bytes after `.strip()`, mode `0600`) at each host's effective path configured by `[preparation] checkpoint_token_file` in `~/.config/flare/config.toml` (or the default `~/.config/flare/agent.token` when unset) on **all 4 Sparks**. This token is separate from Orbit agent keys. A Dec 6 install already has one; the inventory below confirms it.

#### Step 0.2a: Inventory Existing Token Across All 4 Sparks First
Run on **all 4 Sparks** before creating or copying anything:

```bash
(
  set -euo pipefail
  python3 - <<'PY'
import hashlib, pathlib, stat, sys, tomllib
cfg = pathlib.Path.home() / ".config/flare/config.toml"
target = pathlib.Path.home() / ".config/flare/agent.token"
if cfg.is_file():
    val = tomllib.loads(cfg.read_text(encoding="utf-8")).get("preparation", {}).get("checkpoint_token_file")
    if val:
        target = pathlib.Path(val).expanduser()
if not target.is_file():
    print(f"STATUS=MISSING path={target}")
    sys.exit(0)
raw = target.read_bytes()
stripped = raw.strip()
if len(stripped) < 32:
    sys.exit(f"FAIL: token at {target} has < 32 bytes after .strip() ({len(stripped)} bytes; raw={len(raw)})")
if stat.S_IMODE(target.stat().st_mode) != 0o600:
    target.chmod(0o600)
print(f"STATUS=PRESENT path={target} stripped_bytes={len(stripped)} sha256={hashlib.sha256(stripped).hexdigest()}")
PY
)
```

Decide based on the 4-host inventory:
- **All 4 Sparks print `STATUS=PRESENT` with the exact same `sha256`:** skip Step 0.2b and continue to Section 0.3.
- **Conflicting `sha256` digests across existing tokens:** stop and resolve manually (copy the agreed token to the mismatched host(s) rather than blindly overwriting).
- **Some hosts are `STATUS=MISSING` while others share one valid token:** copy that existing valid token to the missing host(s) with mode `0600` (do not overwrite the existing hosts).
- **All 4 Sparks are `STATUS=MISSING` (fresh install):** run Step 0.2b once on Rank 0, then re-run Step 0.2a on all 4 Sparks to confirm all 4 `sha256` digests match.

#### Step 0.2b: Create on Rank 0 & Distribute to Peers (Only When All 4 Are `STATUS=MISSING`)
Run **only on Rank 0** (`RANK=0`). Generates 32 random bytes encoded as 64 ASCII hex characters, creates the token atomically with mode `0600`, resolves each peer's effective destination path on that peer via `ssh -o BatchMode=yes`, and stages it atomically with mode `0600` without modifying permissions on any existing parent directory:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run token creation on Rank 0 only" >&2; exit 1; }
  TOKEN_PATH=$(python3 - <<'PY'
import os, pathlib, secrets, sys, tomllib
cfg = pathlib.Path.home() / ".config/flare/config.toml"
target = pathlib.Path.home() / ".config/flare/agent.token"
if cfg.is_file():
    val = tomllib.loads(cfg.read_text(encoding="utf-8")).get("preparation", {}).get("checkpoint_token_file")
    if val:
        target = pathlib.Path(val).expanduser()
target.parent.mkdir(parents=True, exist_ok=True)
if not target.exists():
    token_bytes = secrets.token_hex(32).encode("ascii")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, token_bytes)
    finally:
        os.close(fd)
else:
    os.chmod(target, 0o600)
    if len(target.read_bytes().strip()) < 32:
        sys.exit(f"FAIL: existing token at {target} has < 32 bytes after .strip()")
print(target)
PY
  )
  echo "Rank 0 preparation token ready at: $TOKEN_PATH"
  REMOTE_SCRIPT_B64=$(base64 -w0 <<'PY'
import os, pathlib, sys, tomllib
raw = sys.stdin.buffer.read()
if len(raw.strip()) < 32:
    sys.exit(f"FAIL: token has < 32 bytes after .strip(): {len(raw.strip())}")
cfg = pathlib.Path.home() / ".config/flare/config.toml"
target = pathlib.Path.home() / ".config/flare/agent.token"
if cfg.is_file():
    val = tomllib.loads(cfg.read_text(encoding="utf-8")).get("preparation", {}).get("checkpoint_token_file")
    if val:
        target = pathlib.Path(val).expanduser()
target.parent.mkdir(parents=True, exist_ok=True)
tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
try:
    os.write(fd, raw)
finally:
    os.close(fd)
os.replace(tmp, target)
os.chmod(target, 0o600)
print(f"Installed token on peer at {target}")
PY
  )
  for PEER in "$PEER1_IP" "$PEER2_IP" "$PEER3_IP"; do
    ssh -o BatchMode=yes "$PEER" "python3 -c 'import base64, sys; exec(base64.b64decode(sys.argv[1]))' $REMOTE_SCRIPT_B64" < "$TOKEN_PATH"
  done
)
```

Re-run **Step 0.2a** on all 4 Sparks and confirm all 4 print `STATUS=PRESENT` with the **exact same `sha256`**.

### 0.3 Pre-Stage & Verify the 1214 Base Checkpoint on Rank 0 (Before Downtime)
Multi-host `ignition export --ranks 4` requires the base checkpoint to already be cached on Rank 0 and **does not download it**. Worker Sparks do **not** need local copies; Rank 0 serves checkpoint metadata and byte ranges to them over the authenticated ConnectX-7 fabric during export.

Run **only on Rank 0** (`RANK=0`) **while 1017 is still serving** (resumable; fast no-op if revision `8108c1f4` is already completely cached in Ignition's effective `[paths] hub_cache`):

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run base checkpoint pre-staging on Rank 0 only" >&2; exit 1; }
  uv run --no-project --with huggingface-hub python3 - <<'PY'
import json, pathlib, sys, tomllib
from huggingface_hub import snapshot_download

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REV = "8108c1f477ea07125394e8be834696f6f9b13cfe"
EXPECTED_SHARDS = 48

cfg_path = pathlib.Path.home() / ".config/flare/config.toml"
hub_cache = pathlib.Path.home() / ".cache/huggingface/hub"
if cfg_path.is_file():
    val = tomllib.loads(cfg_path.read_text(encoding="utf-8")).get("paths", {}).get("hub_cache")
    if val:
        hub_cache = pathlib.Path(val).expanduser()
hub_cache.mkdir(parents=True, exist_ok=True)

snap = pathlib.Path(snapshot_download(REPO, revision=REV, cache_dir=str(hub_cache)))
idx_path = snap / "model.safetensors.index.json"
if not idx_path.is_file():
    sys.exit(f"FAIL: missing {idx_path}")
wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
shards = sorted(set(wm.values()))
if len(shards) != EXPECTED_SHARDS:
    sys.exit(f"FAIL: expected {EXPECTED_SHARDS} indexed shards, found {len(shards)}")
missing = [s for s in shards if not (snap / s).is_file() or (snap / s).stat().st_size <= 0]
if missing:
    sys.exit(f"FAIL: missing or empty indexed shards ({len(missing)}): {missing[:5]}")
total = sum((snap / s).stat().st_size for s in shards)
print(f"Base checkpoint PASS: {len(shards)} indexed shards ({total:,} bytes) verified at {snap}")
PY
)
```

### 0.4 Stop the Running 1017 Flare / Orbit / Gateway Services (In-Place Upgrade Only)
Expect serving downtime while upgrading, syncing, and re-exporting (plan ~2.5 to 3.5 hours total, including ~2 to 3 hours for the TP4 re-export; planning estimate only):
- If running under **Orbit** (run on the Orbit controller; `OLD_GROUP_NAME` defaults to `warmind-1017-duo`; set it in `cluster.env` if your Dec 6 group used another name):
  ```bash
  (
    set -euo pipefail
    source "$HOME/.config/warmind-spark/cluster.env"
    "$FLARE_BIN" orbit stop "${OLD_GROUP_NAME:-warmind-1017-duo}" --cluster "$CLUSTER"
  )
  ```
- On each Spark, stop any manually started `flare`, `warmind_gateway.py`, or `warmind-proxy` processes (or their systemd units), then confirm no GPU compute processes remain on any of the 4 Sparks:
  ```bash
  (
    set -euo pipefail
    GPU_APPS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
    test -z "$GPU_APPS" || { echo "GPU still busy:" >&2; echo "$GPU_APPS" >&2; exit 1; }
    echo "GPU idle PASS"
  )
  ```

---

## 1. Upgrade the Flare Runtime (`126b8d0c1f` = `main` `f8be69c0` + PR `#1233` Fix for `#1232`, RoCE Proxy ABI 15)

Pick **one** option and use it on **all 4 Sparks** (and any separate Orbit controller) so every rank runs the same runtime. Option A installs `/usr/bin/flare`; Option B installs `/usr/local/bin/flare`. Each option records its path as `FLARE_BIN` in `cluster.env`, and every later block calls `"$FLARE_BIN"`.

### Option A: Debian Package Upgrade (`flare-inference >= 0.7.4` From Your Configured apt Repository / PPA)
The `flare-inference` package installs `/usr/bin/flare` (ARM64 includes RoCE for DGX Spark). Because a Dec 6 source build at `/usr/local/bin/flare` comes first in `PATH`, this block moves it aside (`/usr/local/bin/flare.pre-1214`, not deleted):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  sudo apt-get update
  sudo apt-get install -y flare-inference
  PKG_VER=$(dpkg-query -W -f='${Version}' flare-inference)
  dpkg --compare-versions "$PKG_VER" ge 0.7.4 || { echo "FAIL: flare-inference $PKG_VER < 0.7.4 (apt repository not updated yet? use Option B)" >&2; exit 1; }
  if [ -e /usr/local/bin/flare ]; then
    sudo mv /usr/local/bin/flare /usr/local/bin/flare.pre-1214
    echo "Moved shadowing /usr/local/bin/flare to /usr/local/bin/flare.pre-1214"
  fi
  hash -r
  test "$(command -v flare)" = "/usr/bin/flare" || { echo "PATH resolves flare to $(command -v flare), not /usr/bin/flare" >&2; exit 1; }
  ENV_FILE="$HOME/.config/warmind-spark/cluster.env"
  grep -v '^export FLARE_BIN=' "$ENV_FILE" > "$ENV_FILE.tmp"
  printf 'export FLARE_BIN=%q\n' /usr/bin/flare >> "$ENV_FILE.tmp"
  mv "$ENV_FILE.tmp" "$ENV_FILE"
  echo "flare-inference $PKG_VER installed; FLARE_BIN=/usr/bin/flare"
)
```

### Option B: In-Place Source Upgrade (Existing Clone at `~/src/hyperflare-inference`; Clones It on a Fresh Install)
`flare-cli/Cargo.toml` defines one binary, `flare` (`src/main.rs`). On Linux `aarch64` (DGX Spark), the target-specific dependency enables `flare-helios` feature `roce` automatically, so no `--features` flag is needed; the optional `roce` feature exists for Linux `x86_64`, and `rdma` (prefix-cache pool data channel) is experimental and not used here. `rust-version` is `1.88`.
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  RUNTIME_REV="126b8d0c1f31ca40eaf5f6ea0a29aef2b767d992"
  test "$(uname -m)" = "aarch64" || { echo "Expected aarch64 DGX Spark host (RoCE is enabled by target on aarch64)" >&2; exit 1; }
  mkdir -p "$HOME/src"
  if [ ! -e "$HOME/src/hyperflare-inference/.git" ]; then
    git clone https://github.com/NVIDIA/hyperflare-inference.git "$HOME/src/hyperflare-inference"
  fi
  cd "$HOME/src/hyperflare-inference"
  STATUS=$(git status --porcelain --untracked-files=no)
  if [ -n "$STATUS" ]; then
    STASH_TAG="warmind-1214-preupgrade-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "Stashing existing tracked edits in ~/src/hyperflare-inference as $STASH_TAG"
    git stash push -m "$STASH_TAG"
  fi
  git fetch https://github.com/NVIDIA/hyperflare-inference.git main
  git fetch https://github.com/jcartu/hyperflare-inference.git fix/selene-eviction-backlog-1232
  git checkout --detach "$RUNTIME_REV"
  test "$(git rev-parse HEAD)" = "$RUNTIME_REV"
  cargo build --release --locked --manifest-path flare-cli/Cargo.toml --bin flare
  sudo install -m 0755 flare-cli/target/release/flare /usr/local/bin/flare
  hash -r
  test "$(command -v flare)" = "/usr/local/bin/flare" || { echo "PATH resolves flare to $(command -v flare), not /usr/local/bin/flare" >&2; exit 1; }
  ENV_FILE="$HOME/.config/warmind-spark/cluster.env"
  grep -v '^export FLARE_BIN=' "$ENV_FILE" > "$ENV_FILE.tmp"
  printf 'export FLARE_BIN=%q\n' /usr/local/bin/flare >> "$ENV_FILE.tmp"
  mv "$ENV_FILE.tmp" "$ENV_FILE"
  echo "Built flare at $RUNTIME_REV; FLARE_BIN=/usr/local/bin/flare"
)
```

### 1.1 `flare doctor`, ConnectX-7 Links & IPv4 RoCEv2 GIDs (All 4 Sparks)
`flare doctor` exits `0` only when every verified host check passes. The sysfs check below independently requires at least one `ACTIVE` RDMA port with a `RoCE v2` GID mapped to an IPv4 address (the GID type Flare's RoCE transport selects):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  "$FLARE_BIN" --version
  "$FLARE_BIN" doctor
  python3 - <<'PY'
import ipaddress, pathlib, sys

found = []
for port in sorted(pathlib.Path("/sys/class/infiniband").glob("*/ports/*")):
    try:
        state = (port / "state").read_text().strip()
        rate = (port / "rate").read_text().strip()
    except OSError:
        continue
    for gid_file in sorted((port / "gids").glob("*"), key=lambda p: int(p.name)):
        idx = gid_file.name
        try:
            gid = gid_file.read_text().strip()
            gid_type = (port / "gid_attrs" / "types" / idx).read_text().strip()
            ndev = (port / "gid_attrs" / "ndevs" / idx).read_text().strip()
        except OSError:
            continue
        if gid_type != "RoCE v2" or not gid.startswith("0000:0000:0000:0000:0000:ffff:"):
            continue
        hexpart = gid.replace(":", "")[-8:]
        ipv4 = str(ipaddress.IPv4Address(bytes.fromhex(hexpart)))
        found.append((port.parent.parent.name, port.name, idx, ndev, ipv4, state, rate))
for dev, prt, idx, ndev, ipv4, state, rate in found:
    print(f"{dev} port {prt} gid {idx} ndev={ndev} ipv4={ipv4} state={state} rate={rate}")
if not any("ACTIVE" in f[5] for f in found):
    sys.exit("FAIL: no ACTIVE RDMA port exposes an IPv4-mapped RoCE v2 GID; check CX7 links and IPv4 addresses")
print("IPv4 RoCEv2 GID check PASS")
PY
)
```
(`flare doctor` checks each node's local NICs, not every pairwise switch route; Orbit users can additionally run Section 1.3's `flare orbit check`.)

### 1.2 Update Installed `flare-agent` Services (Orbit / `--hosts` Only, Each Agent Host)
Replacing the system binary does **not** update the agent's private copy (`~/.local/lib/flare-agent/flare`). Re-run `agent install` from the new binary as the agent service account on **each agent host** (set `EXTRA_AGENT_ARGS="--listen HOST_IP:29900"` in `cluster.env` first if your agent uses a custom listener; existing controller identities and caches are preserved; on fresh installs, record the one-time pairing code and fingerprint for Section 5 Option B):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  # shellcheck disable=SC2086
  "$FLARE_BIN" agent install ${EXTRA_AGENT_ARGS:-}
  systemctl --user is-active flare-agent
)
```
Manual mode (Section 5 Option C) runs `"$FLARE_BIN"` directly, so the Section 1 install suffices there.

### 1.3 Cluster-Wide Runtime Consistency (Rank 0) & Orbit Fabric Check
Run on **Rank 0**. Requires that all 4 Sparks report the identical runtime identity (`apt:VERSION` or `src:COMMIT`):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run on Rank 0 only" >&2; exit 1; }
  IDENT_CMD='source "$HOME/.config/warmind-spark/cluster.env"; if [ "$FLARE_BIN" = /usr/bin/flare ]; then printf "apt:%s" "$(dpkg-query -W -f="\${Version}" flare-inference)"; else printf "src:%s" "$(git -C "$HOME/src/hyperflare-inference" rev-parse HEAD)"; fi'
  LOCAL_ID=$(bash -c "$IDENT_CMD")
  echo "rank0 $LOCAL_ID"
  for PEER in "$PEER1_IP" "$PEER2_IP" "$PEER3_IP"; do
    PEER_ID=$(ssh -o BatchMode=yes "$PEER" "$IDENT_CMD")
    echo "$PEER $PEER_ID"
    test "$PEER_ID" = "$LOCAL_ID" || { echo "FAIL: runtime mismatch on $PEER" >&2; exit 1; }
  done
  echo "All 4 Sparks run the same Flare runtime PASS"
)
```

If you use Orbit, run this on the Orbit controller to confirm the nodes report in and exercise RoCE rails over the switch (do not add `--roce-ring` / `--roce-chain` on a switch):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  "$FLARE_BIN" orbit status --cluster "$CLUSTER"
  "$FLARE_BIN" orbit check --cluster "$CLUSTER"
)
```

---

## 2. Recipes + `ignition` Python Env (`local-inference-lab/hyperflare-blackwell-recipes@8b3f1bcc` + `flashinfer@4d616af2` `#540`)

### 2.1 Reset `origin` to Upstream & Check Out the Pinned Commit (All 4 Sparks)
Moves `origin` from `jcartu/hyperflare-recipes.git` to upstream, keeps your local `pr/low-rank-steering-sidecars` branch untouched, and uses a detached checkout. On a fresh install it clones upstream. If a previous run of Section 2.3 inserted the `candidate_inputs` import line, that one line is reverted first so the clean-worktree check passes:
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  UPSTREAM="https://github.com/local-inference-lab/hyperflare-blackwell-recipes.git"
  : "${RECIPES_REV:?Set RECIPES_REV in cluster.env}"
  mkdir -p "$HOME/src"
  if [ ! -e "$HOME/src/hyperflare-recipes/.git" ]; then
    git clone "$UPSTREAM" "$HOME/src/hyperflare-recipes"
  fi
  cd "$HOME/src/hyperflare-recipes"
  AO="hyperflare_recipes/components/attention_output.py"
  if [ -n "$(git diff --name-only -- "$AO")" ]; then
    CHANGED=$(git diff -U0 -- "$AO" | grep -E '^[+-]' | grep -Ev '^(\+\+\+|---) ' || true)
    if [ "$CHANGED" = "+from hyperflare_recipes.fixtures.resources import candidate_inputs" ]; then
      git checkout -- "$AO"
    fi
  fi
  STATUS=$(git status --porcelain --untracked-files=no)
  if [ -n "$STATUS" ]; then
    STASH_TAG="warmind-1214-recipes-preupgrade-$(date -u +%Y%m%dT%H%M%SZ)"
    echo "Stashing existing tracked edits (e.g. Dec #957 pyproject.toml path overrides) as $STASH_TAG"
    git stash push -m "$STASH_TAG"
  fi
  if git remote get-url origin >/dev/null 2>&1; then
    git remote set-url origin "$UPSTREAM"
  else
    git remote add origin "$UPSTREAM"
  fi
  git fetch --prune origin
  git checkout --detach "$RECIPES_REV"
  test "$(git rev-parse HEAD)" = "$RECIPES_REV"
  echo "origin=$(git remote get-url origin) HEAD=$(git rev-parse HEAD) origin/main=$(git rev-parse origin/main)"
)
```
To take a newer `origin/main` instead, pick its SHA once (the printed `origin/main`), set `RECIPES_REV` to that same SHA in `cluster.env` on **all 4 Sparks**, and re-run this block everywhere.

### 2.2 Resolve `uv.lock` Once on Rank 0, Verify Pins & Distribute (Rank 0)
Deletes any stale untracked `uv.lock` (critical so an older lockfile cannot retain pre-`#540` `flashinfer@03328b4a`), resolves a fresh lock on Rank 0, verifies `flashinfer-python` is at `4d616af20c` (`flashinfer#540` `prefill_mg` v24 fix for `#1134`) or newer, checks that the locked `ignition` commit contains `c9c0c364` when a runtime clone is present, and copies the exact lock to the 3 peers:
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Resolve uv.lock on Rank 0 only" >&2; exit 1; }
  cd "$HOME/src/hyperflare-recipes"
  test "$(git rev-parse HEAD)" = "$RECIPES_REV"
  rm -f uv.lock
  uv lock
  PINS=$(python3 - uv.lock <<'PY'
import pathlib, shlex, sys, tomllib
lock = tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
revs = {}
for pkg in lock.get("package", []):
    git = (pkg.get("source") or {}).get("git")
    if pkg.get("name") in ("flashinfer-python", "ignition") and git and "#" in git:
        revs[pkg["name"]] = git.rsplit("#", 1)[1]
for name in ("flashinfer-python", "ignition"):
    if name not in revs:
        sys.exit(f"FAIL: uv.lock has no git-pinned {name}")
print(f"FLASHINFER_REV={shlex.quote(revs['flashinfer-python'])}")
print(f"IGNITION_REV={shlex.quote(revs['ignition'])}")
PY
  )
  test -n "$PINS" || { echo "Lock pin extraction produced empty output" >&2; exit 1; }
  eval "$PINS"
  echo "Locked flashinfer-python=$FLASHINFER_REV ignition=$IGNITION_REV"
  if [ "$FLASHINFER_REV" = "03328b4a663864ef233962fa633f28043ef5acdd" ] || [ "$FLASHINFER_REV" = "39819486e19a8f10d431083d3989205944522567" ]; then
    echo "FAIL: uv.lock resolved pre-#540 flashinfer ($FLASHINFER_REV), which lacks the SM121 prefill6144 fix (#1134)" >&2
    exit 1
  fi
  if [ "$FLASHINFER_REV" != "4d616af20c564c4516a2355927221e2f7d1f3091" ]; then
    echo "NOTE: flashinfer main resolved to $FLASHINFER_REV (newer than #540 baseline 4d616af20c); Section 2.3 verifies cutlass 4.8.1 and dual-HCA RoCE #957 ProgramKey parity"
  fi
  if [ -e "$HOME/src/hyperflare-inference/.git" ]; then
    git -C "$HOME/src/hyperflare-inference" fetch -q https://github.com/NVIDIA/hyperflare-inference.git main
    git -C "$HOME/src/hyperflare-inference" merge-base --is-ancestor c9c0c36410adef787062a47f178e0089035dab3e "$IGNITION_REV" || { echo "FAIL: locked ignition $IGNITION_REV does not contain c9c0c364 (ABI 15)" >&2; exit 1; }
    echo "Locked ignition contains c9c0c364 PASS"
  fi
  for PEER in "$PEER1_IP" "$PEER2_IP" "$PEER3_IP"; do
    scp -q -o BatchMode=yes uv.lock "$PEER:src/hyperflare-recipes/uv.lock"
  done
  sha256sum uv.lock
  echo "uv.lock distributed to all 3 peers"
)
```

### 2.3 `uv sync`, Automatic `attention_output` Import Fix & Verification on All 4 Sparks (Run Once on Rank 0)
Runs the same idempotent script locally and on the 3 peers over SSH. On each Spark it recreates `.venv` from the distributed lock (`uv sync --locked`), inserts `from hyperflare_recipes.fixtures.resources import candidate_inputs` into `hyperflare_recipes/components/attention_output.py` only if no import of `candidate_inputs` exists (a no-op on a newer `origin/main` that already has the fix), verifies `hasattr(ao, "candidate_inputs")`, verifies `nvidia-cutlass-dsl==4.8.1` and the installed `flashinfer-python` / `ignition` commits against `uv.lock`, and confirms the `--steering-sidecar` CLI registration:
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run the 4-Spark env sync from Rank 0 only" >&2; exit 1; }
  HOST_SCRIPT=$(cat <<'SH'
set -euo pipefail
source "$HOME/.config/warmind-spark/cluster.env"
cd "$HOME/src/hyperflare-recipes"
test "$(git rev-parse HEAD)" = "$RECIPES_REV" || { echo "FAIL: recipes HEAD is not $RECIPES_REV" >&2; exit 1; }
test -f uv.lock || { echo "FAIL: uv.lock missing; re-run Section 2.2" >&2; exit 1; }
rm -rf .venv
uv sync --locked
python3 -c 'import pathlib, re, sys; p = pathlib.Path("hyperflare_recipes/components/attention_output.py"); s = p.read_text(encoding="utf-8"); imp = "from hyperflare_recipes.fixtures.resources import candidate_inputs"; has = re.search(r"^from\s+\S+\s+import\s+[^\n]*\bcandidate_inputs\b", s, re.M) is not None; new = s if has else re.sub(r"^(from ignition\.)", imp + "\n" + r"\1", s, count=1, flags=re.M); has or new != s or sys.exit("FAIL: no import anchor in " + str(p)); has or p.write_text(new, encoding="utf-8"); print("candidate_inputs import " + ("already present" if has else "inserted"))'
uv run --locked python -c 'import sys; import hyperflare_recipes.components.attention_output as ao; hasattr(ao, "candidate_inputs") or sys.exit("FAIL: attention_output.candidate_inputs missing"); print("hasattr(ao, candidate_inputs) PASS")'
uv run --locked python - <<'PY'
import importlib.metadata as m, json, pathlib, sys, tomllib
lock = tomllib.loads(pathlib.Path("uv.lock").read_text(encoding="utf-8"))
locked = {}
for pkg in lock.get("package", []):
    git = (pkg.get("source") or {}).get("git") or ""
    if pkg.get("name") in ("flashinfer-python", "ignition") and "#" in git:
        locked[pkg["name"]] = git.rsplit("#", 1)[1]
cutlass = m.version("nvidia-cutlass-dsl")
if cutlass != "4.8.1":
    sys.exit(f"FAIL: expected nvidia-cutlass-dsl==4.8.1, got {cutlass}")
for name in ("flashinfer-python", "ignition"):
    raw = m.distribution(name).read_text("direct_url.json")
    commit = json.loads(raw).get("vcs_info", {}).get("commit_id") if raw else None
    if commit is not None and commit != locked.get(name):
        sys.exit(f"FAIL: installed {name} commit {commit} != uv.lock {locked.get(name)}")
    print(f"{name} installed={commit or 'unrecorded'} locked={locked.get(name)}")
print(f"nvidia-cutlass-dsl={cutlass}")
print("Locked environment verification PASS")
PY
uv run --locked python - <<'PY'
import json, subprocess, sys
sub = """
import json, sys, torch
from b12x._lib.compile_pool import CompileJob, describe_compilation
from b12x._lib.compile_plan import load_materialized_programs, observe_programs, retain_compiled_programs, unloaded_retained_programs
from b12x.preparation import FrozenMapping
from ignition.components.roce._tuning import RoceQuery, TUNING
from ignition.components.roce._preparation import _PreparedRoce, _ring_scatter_gather_operations, _scatter_gather_operations, compile_roce

query = RoceQuery(
    topology="roce_rdma",
    surface="AllReduce.all_reduce",
    setup=FrozenMapping({"flag_stride": 128, "hca_count": 2, "pipe_chunks": 64, "ring2": False, "slots": 2, "threads": 512, "varlen_chunks": 0}),
    world_size=4,
    rank=0,
    peer_hosts=("n0", "n1", "n2", "n3"),
    hca_names=("roceP2p1s0f1", "rocep1s0f1"),
    call=FrozenMapping({"dtypes": ("bfloat16",)}),
)
payload = TUNING.encode_query(query)
if sys.argv[1] == "plan":
    plan = describe_compilation(CompileJob.create("ignition.components.roce._preparation:compile_roce", payload, 0))
    print(json.dumps(sorted(f"{p.dialect}:{p.name}:{p.key}" for p in plan.programs)))
else:
    with observe_programs() as used, retain_compiled_programs() as retained:
        programs = compile_roce(payload, 0)
        state = _PreparedRoce(
            object(),
            {k: v for k, v in programs.items() if isinstance(k, torch.dtype)},
            programs["gather"],
            {k[1]: v for k, v in programs.items() if isinstance(k, tuple) and k[0] == "twoshot"},
            programs.get("varlen"),
            {k: v for k, v in programs.items() if isinstance(k, tuple) and k[0] in _scatter_gather_operations()},
            {k[1]: v for k, v in programs.items() if isinstance(k, tuple) and k[0] == "ring2"},
            {k: v for k, v in programs.items() if isinstance(k, tuple) and k[0] in _ring_scatter_gather_operations(include_rsag=True)},
        )
        load_materialized_programs(state)
        unloaded = unloaded_retained_programs(retained, programs=used, require_resident=True)
    print(json.dumps({"compiled": sorted(f"{p.dialect}:{p.name}:{p.key}" for p in used), "unloaded": list(unloaded)}))
"""
planned = json.loads(subprocess.check_output([sys.executable, "-c", sub, "plan"], text=True))
comp = json.loads(subprocess.check_output([sys.executable, "-c", sub, "compile"], text=True))
if planned != comp["compiled"] or comp["unloaded"]:
    sys.exit(f"FAIL: dual-HCA RoCE #957 check failed: match={planned == comp['compiled']} unloaded={comp['unloaded']}")
print(f"Dual-HCA RoCE #957 compile_roce precheck PASS ({len(planned)}/5 ProgramKeys matched, 0 unloaded carriers)")
PY
uv run --locked ignition export deepseek-v4.1-flash --help | grep -F -- "--steering-sidecar"
printf 'uv.lock sha256 %s\n' "$(sha256sum uv.lock | cut -d' ' -f1)"
echo "Recipes env PASS on $(hostname)"
SH
  )
  HOST_SCRIPT_B64=$(printf '%s\n' "$HOST_SCRIPT" | base64 -w0)
  echo "=== Rank 0 (local) ==="
  bash -c "$HOST_SCRIPT"
  for PEER in "$PEER1_IP" "$PEER2_IP" "$PEER3_IP"; do
    echo "=== $PEER ==="
    ssh -o BatchMode=yes "$PEER" "bash -c \"\$(printf %s $HOST_SCRIPT_B64 | base64 -d)\"" < /dev/null
  done
  echo "All 4 Sparks: recipes env, attention_output fix, and --steering-sidecar PASS"
)
```
Confirm all 4 Sparks print the **same `uv.lock sha256`**. Do not proceed if any Spark fails.

*(Note: the inserted line makes `attention_output.py` show as modified in `git status`; Section 2.1 reverts exactly that line before any future checkout. `58c86ad8`'s DeepSeek-V4.1 sampling defaults (`top_p=1`, `top_k=-1`) do not enable the vocabulary-filter path touched by the same upstream fix, so `--vocabulary-parallel-sampling` is unaffected.)*

---

## 3. Verify Your Local Steering Sidecar on All 4 Sparks

> **Note:** Standalone WARMIND steering sidecar downloads are now private. For a turnkey 4x DGX Spark install, use the pre-built community DUO core [`JMNI-Labs/DeepSeek-V4.1-Flash-1214-WARMIND-DUO-FLARE-GB10`](https://huggingface.co/JMNI-Labs/DeepSeek-V4.1-Flash-1214-WARMIND-DUO-FLARE-GB10) or supply your own compatible sidecar file at `$HOME/warmind-sidecar/warmind-1214-steering.safetensors` across all 4 Sparks.

Verify the SHA-256 digest, safetensors header, and parsed layer span on all 4 Sparks so every rank exports with the exact same sidecar (pass `EXPECTED_SIDECAR_SHA256=<hex>` to enforce a custom sidecar digest across ranks, or `VERIFY_ORIGINAL_WARMIND_SIDECAR=1` if you retained an original WARMIND sidecar copy):

```bash
(
  set -euo pipefail
  SIDECAR="$HOME/warmind-sidecar/warmind-1214-steering.safetensors"
  test -f "$SIDECAR"
  ACTUAL_SHA256=$(sha256sum "$SIDECAR" | awk '{print $1}')
  echo "Sidecar sha256: $ACTUAL_SHA256  $SIDECAR"
  if [ "${VERIFY_ORIGINAL_WARMIND_SIDECAR:-0}" = "1" ]; then
    EXPECTED_SIDECAR_SHA256="eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f"
  fi
  if [ -n "${EXPECTED_SIDECAR_SHA256:-}" ]; then
    echo "${EXPECTED_SIDECAR_SHA256}  ${SIDECAR}" | sha256sum -c -
  fi
  python3 - "$SIDECAR" "${VERIFY_ORIGINAL_WARMIND_SIDECAR:-0}" <<'PY'
import json, os, re, struct, sys
path, strict_orig = sys.argv[1], sys.argv[2] == "1"
size = os.path.getsize(path)
if strict_orig and size != 684164:
    sys.exit(f"FAIL: original sidecar is {size} bytes, expected 684164")
with open(path, "rb") as f:
    (header_len,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(header_len))
names = [k for k in header if k != "__metadata__"]
if not names:
    sys.exit("FAIL: sidecar contains 0 tensors")
if strict_orig and len(names) != 99:
    sys.exit(f"FAIL: original sidecar has {len(names)} tensors, expected 99")
layers = sorted({int(m.group(1)) for k in names for m in [re.search(r"(?:^|[._])(?:layers?|l)[._]?(\d+)(?:[._]|$)", k, re.I)] if m})
if not layers:
    sys.exit("FAIL: could not parse decoder layer indices from sidecar tensor names")
if strict_orig and (layers[0], layers[-1]) != (4, 36):
    sys.exit(f"FAIL: original sidecar layer span L{layers[0]}..{layers[-1]}, expected L4..36")
print(f"Sidecar PASS: {size} bytes, {len(names)} tensors, layer span L{layers[0]}..{layers[-1]}")
PY
)
```
Confirm all 4 Sparks print the **identical `Sidecar sha256`** before starting export.

Do not proceed if any check fails. The sidecar is compiled into the exported core, so the standalone file is not needed at serve time.

---

## 4. Export the CSF DUO Flare Core on the 4-Spark TP4 Cluster

### 4.1 Verify the Pre-Staged Checkpoint via Ignition (Rank 0) & Flush Page Cache (All 4 Sparks)
On **Rank 0**, verify through `ignition`'s own resolver that the pinned 1214 checkpoint is complete in `hub_cache`:
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run Ignition checkpoint check on Rank 0 only" >&2; exit 1; }
  cd "$HOME/src/hyperflare-recipes"
  uv run --locked python - <<'PY'
import sys
from ignition.cli.config import Configuration
from ignition.cli.preparation import resolve_model
from hyperflare_recipes.recipes import recipes

cfg = Configuration.load()
hub_cache = cfg.directory("hub_cache")
model = resolve_model(cfg, "deepseek-ai/DeepSeek-V4.1-Flash-1214", recipes=recipes())
if model.checkpoint.revision != "8108c1f477ea07125394e8be834696f6f9b13cfe":
    sys.exit(f"FAIL: recipe resolved revision {model.checkpoint.revision}, expected 8108c1f4")
if not model.cached(hub_cache):
    sys.exit(f"FAIL: {model.checkpoint.repository}@{model.checkpoint.revision} is not cached in {hub_cache}; run Section 0.3 first")
model.verify(hub_cache, complete=True)
print(f"Ignition checkpoint check PASS: {model.snapshot(hub_cache)}")
PY
)
```

Building and syncing refill Linux page cache, which CUDA free-memory queries exclude on GB10. Run on **all 4 Sparks** right before starting export:
```bash
(
  set -euo pipefail
  sync
  printf '3\n' | sudo tee /proc/sys/vm/drop_caches >/dev/null
  free -h
)
```

### 4.2 Launch the Rank 0 Export & 3 Worker Joins Concurrently
`ignition export` on Rank 0 blocks until all 3 `ignition join` processes connect. Start Rank 0 and Ranks 1, 2, 3 **concurrently** in separate `tmux` sessions. Both blocks use `set -euo pipefail` so `tee` cannot mask a failed `ignition` exit code.

**RoCE topology note:** on a **QSFP switch**, leave `ROCE_TOPOLOGY_FLAG=""` (no `--roce-ring` / `--roce-chain`). Only for hosts **direct-cabled** as a ring (or open chain) with no switch, set `ROCE_TOPOLOGY_FLAG="--roce-ring"` (or `"--roce-chain"`) so warmup and capture use the cabled topology, and set the matching serving flags in `ROCE_SERVE_FLAGS` (Section 5.1).

What the 4x GB10 SM121 profile does:
- `--prefill-chunk-size 8192` + `--row-shard-prefill --row-shard-attention` + `--packed-prefill`: larger prefill steps, row-sharded residual mixing and attention across the 4 ranks, and packed multi-request prefill graphs for concurrent short/prefix-warmed bursts.
- `--mtp-draft-tokens 7 --speculative-token-capacity 256 --speculative-graph-budget 80`: full 7-token DSpark drafts with 256 packed verification rows and 80 captured packed round graphs (the recipe defaults are 128 and 64).
- `--draft-head-quantization nvfp4 --markov-head-quantization fp8` + `--vocabulary-parallel-sampling`: NVFP4 proposal head, row-scaled FP8 Markov head (vocabulary-parallel sampling rejects an NVFP4 Markov head), and vocabulary-sharded DSpark proposals with block rejection sampling on TP4.
- `--expert-scale-compression csf --mla-compute-mode bf16 --image-concurrency 4 --max-concurrency 32 --autotune-effort default`: the recipe's CSF and BF16 MLA defaults made explicit, 4 image slots, 32 request slots, and the pruned kernel race.

**On Rank 0 Spark** (in a `tmux` session):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run ignition export on Rank 0 only" >&2; exit 1; }
  touch "$HOME/.warmind-export-start"
  cd "$HOME/src/hyperflare-recipes"
  # shellcheck disable=SC2086
  uv run --locked ignition export deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --ranks 4 \
    --rendezvous "${RANK0_IP}:29500" \
    --gpus 0 \
    --max-concurrency 32 \
    --prefill-chunk-size 8192 \
    --mtp-draft-tokens 7 \
    --speculative-token-capacity 256 \
    --speculative-graph-budget 80 \
    --image-concurrency 4 \
    --expert-scale-compression csf \
    --draft-head-quantization nvfp4 \
    --markov-head-quantization fp8 \
    --mla-compute-mode bf16 \
    --vocabulary-parallel-sampling \
    --row-shard-prefill \
    --row-shard-attention \
    --packed-prefill \
    --autotune-effort default \
    --steering-sidecar "$HOME/warmind-sidecar/warmind-1214-steering.safetensors" \
    ${ROCE_TOPOLOGY_FLAG:-} \
    --verbose 2>&1 | tee "$HOME/warmind-1214-tp4-export-rank0.log"
)
```

**On Worker Sparks 1, 2, 3** (in parallel `tmux` sessions):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  case "${RANK:-}" in
    1|2|3) ;;
    *) echo "Worker RANK must be 1, 2, or 3 (got '${RANK:-}')" >&2; exit 1 ;;
  esac
  cd "$HOME/src/hyperflare-recipes"
  uv run --locked ignition join "${RANK0_IP}:29500" --rank "$RANK" --ranks 4 --gpu 0 \
    2>&1 | tee "$HOME/warmind-1214-tp4-export-rank${RANK}.log"
)
```

**Planning estimate:** ~2 to 3 hours for the TP4 export (excluding any Section 0.3 download; field-verified at **~2 h 25 min** clean exit-0 on 4x DGX Sparks by Ilya at `8b3f1bcc` + `flashinfer@4d616af2` + `126b8d0c`). Verify **all 4 processes exited 0** before proceeding.

### 4.3 Mandatory Pre-Serve Verification (`flare inspect`) & Persist `CORE`
Run on **Rank 0** after all 4 export processes exit 0. To supply the path explicitly from `~/warmind-1214-tp4-export-rank0.log`, run `export NEW_CORE="/abs/path/to/model.safetensors"` in the same shell first. Otherwise discovery succeeds **only** if exactly one `model.safetensors` newer than `~/.warmind-export-start` exists. `CORE` is persisted to `cluster.env` **only after** signature, TP4, and `steering_scale` checks pass:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  ENV_FILE="$HOME/.config/warmind-spark/cluster.env"
  CANDIDATE="${NEW_CORE:-}"
  if [ -z "$CANDIDATE" ]; then
    CORE_CACHE_DIR=$(python3 - <<'PY'
import pathlib, tomllib
cfg = pathlib.Path.home() / ".config/flare/config.toml"
paths = tomllib.loads(cfg.read_text(encoding="utf-8")).get("paths", {}) if cfg.is_file() else {}
val = paths.get("core_cache") or paths.get("package_cache")
if val:
    print(pathlib.Path(val).expanduser())
else:
    canonical = pathlib.Path.home() / ".cache/flare/cores"
    legacy = canonical.with_name("packages")
    print(legacy if (not canonical.exists() and legacy.is_dir()) else canonical)
PY
    )
    mapfile -t FOUND < <(find "$CORE_CACHE_DIR" -name model.safetensors -newer "$HOME/.warmind-export-start" -print)
    if [ "${#FOUND[@]}" -ne 1 ]; then
      echo "Expected exactly 1 newly exported model.safetensors under $CORE_CACHE_DIR, found ${#FOUND[@]}; set export NEW_CORE=/path/to/model.safetensors from ~/warmind-1214-tp4-export-rank0.log" >&2
      if [ "${#FOUND[@]}" -gt 0 ]; then
        printf '  %s\n' "${FOUND[@]}" >&2
      fi
      exit 1
    fi
    CANDIDATE="${FOUND[0]}"
  fi
  test -f "$CANDIDATE" || { echo "Core file not found: $CANDIDATE" >&2; exit 1; }
  echo "Inspecting core: $CANDIDATE"

  "$FLARE_BIN" inspect "$CANDIDATE" --tensor-parallel 4 --all --json > "$HOME/warmind-1214-core-inspect.json"
  python3 - "$HOME/warmind-1214-core-inspect.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    doc = json.load(f)
if doc.get("core", {}).get("signatures_verified") is not True:
    sys.exit("FAIL: core signatures NOT verified!")
if doc.get("core", {}).get("ranks") != 4:
    sys.exit(f"FAIL: expected 4 ranks, got {doc.get('core', {}).get('ranks')}")
params = doc.get("contract", {}).get("model_contract", {}).get("core_parameters", [])
matches = [p for p in params if p.get("name") == "steering_scale"]
if len(matches) != 1:
    sys.exit(f"FAIL: steering_scale missing from core_parameters: {params}")
p = matches[0]
if p.get("default_value") != 0.0 or p.get("range") != {"min": 0.0, "max": 1.0}:
    sys.exit(f"FAIL: unexpected steering_scale contract: {p}")
pub = doc["core"].get("publisher")
print("OK: signatures verified, TP4, steering_scale declared:", p)
if isinstance(pub, dict):
    print("Core publisher namespace:", pub.get("namespace"), "fingerprint:", pub.get("fingerprint"))
PY

  grep -v '^export CORE=' "$ENV_FILE" > "$ENV_FILE.tmp"
  printf 'export CORE=%q\n' "$CANDIDATE" >> "$ENV_FILE.tmp"
  mv "$ENV_FILE.tmp" "$ENV_FILE"
  echo "Validated and persisted CORE=$CANDIDATE"
)
```

Do not serve the core if this check fails.

### 4.4 Publisher Trust Setup (All Serving Modes + Separate Orbit Controller + Optional Production Signing)
`ignition export` signs the exported core with Rank 0's local development publisher profile (`~/.config/flare/development-publisher.json`, public entries only, never a private key). Installing a public profile enables signature verification, while **first-use execution trust** needs interactive acceptance or `--dangerously-accept-publisher "$PUB_NS" --dangerously-approve-key "$PUB_FP"` on unattended launches (used in every Section 5 mode). Run this block on **Rank 0** after Section 4.3: it (1) computes `PUB_NS` / `PUB_FP` from Rank 0's `development-publisher.json` and cross-checks them against the inspect JSON, (2) sends **only that matched public entry** to each peer (verifying its fingerprint and deduplicating by `(namespace, fingerprint)` so each peer's own `local-development` key is preserved), and (3) persists `PUB_NS` / `PUB_FP` in `cluster.env` on all 4 Sparks:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  ENV_FILE="$HOME/.config/warmind-spark/cluster.env"
  test "$RANK" = "0" || { echo "Run publisher profile distribution on Rank 0 only" >&2; exit 1; }
  DEV_PUB="$HOME/.config/flare/development-publisher.json"
  test -f "$DEV_PUB" || { echo "Missing $DEV_PUB on Rank 0" >&2; exit 1; }

  # Standalone assignment ensures a failed Python check aborts under set -e before eval:
  PUB_ENV=$(python3 - "$DEV_PUB" "$HOME/warmind-1214-core-inspect.json" "$HOME/warmind-matched-publisher.json" <<'PY'
import hashlib, json, pathlib, shlex, sys
profiles = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
inspect_doc = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
core_pub = inspect_doc.get("core", {}).get("publisher")
if not isinstance(core_pub, dict):
    sys.exit(f"FAIL: missing publisher object in inspect output: {core_pub}")
matched = []
for entry in profiles:
    fp = hashlib.sha256(bytes(entry["public_key"])).hexdigest()
    if entry.get("namespace") == core_pub.get("namespace") and fp == core_pub.get("fingerprint"):
        matched.append((entry, entry["namespace"], fp))
if len(matched) != 1:
    sys.exit(f"FAIL: local development-publisher.json does not uniquely match core publisher {core_pub}")
entry, ns, fp = matched[0]
pathlib.Path(sys.argv[3]).write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
print(f"PUB_NS={shlex.quote(ns)}")
print(f"PUB_FP={shlex.quote(fp)}")
PY
  )
  test -n "$PUB_ENV" || { echo "Publisher cross-check produced empty output" >&2; exit 1; }
  eval "$PUB_ENV"
  echo "Verified publisher namespace=$PUB_NS fingerprint=$PUB_FP"

  grep -Ev '^export (PUB_NS|PUB_FP)=' "$ENV_FILE" > "$ENV_FILE.tmp"
  printf 'export PUB_NS=%q\nexport PUB_FP=%q\n' "$PUB_NS" "$PUB_FP" >> "$ENV_FILE.tmp"
  mv "$ENV_FILE.tmp" "$ENV_FILE"

  REMOTE_MERGE_B64=$(base64 -w0 <<'PY'
import hashlib, json, pathlib, shlex, sys
ns, fp = sys.argv[2], sys.argv[3]
entry = json.loads(sys.stdin.read())
actual_fp = hashlib.sha256(bytes(entry["public_key"])).hexdigest()
if entry.get("namespace") != ns or actual_fp != fp:
    sys.exit(f"FAIL: peer received profile mismatch ({entry.get('namespace')}, {actual_fp}) != ({ns}, {fp})")
dst = pathlib.Path.home() / ".config/flare/development-publisher.json"
dst.parent.mkdir(parents=True, exist_ok=True)
existing = json.loads(dst.read_text(encoding="utf-8")) if dst.is_file() else []
found_exact = False
for e in existing:
    e_fp = hashlib.sha256(bytes(e["public_key"])).hexdigest()
    if e.get("namespace") == ns and e_fp == fp:
        if e.get("name") != entry.get("name"):
            sys.exit(f"FAIL: peer has conflicting display name for ({ns}, {fp}): {e.get('name')!r} != {entry.get('name')!r}")
        found_exact = True
if not found_exact:
    existing.append(entry)
    dst.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
env_path = pathlib.Path.home() / ".config/warmind-spark/cluster.env"
if not env_path.is_file():
    sys.exit(f"FAIL: {env_path} missing on peer; create it first per Operator Configuration File")
lines = [l for l in env_path.read_text(encoding="utf-8").splitlines() if not l.startswith(("export PUB_NS=", "export PUB_FP="))]
lines.append(f"export PUB_NS={shlex.quote(ns)}")
lines.append(f"export PUB_FP={shlex.quote(fp)}")
env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("Merged verified public profile and persisted PUB_NS/PUB_FP on peer")
PY
  )
  for PEER in "$PEER1_IP" "$PEER2_IP" "$PEER3_IP"; do
    ssh -o BatchMode=yes "$PEER" "python3 -c 'import base64, sys; exec(base64.b64decode(sys.argv[1]))' $REMOTE_MERGE_B64 $(printf '%q' "$PUB_NS") $(printf '%q' "$PUB_FP")" < "$HOME/warmind-matched-publisher.json"
  done
)
```

- **Separate Orbit controller (Section 5 Option A2):** the controller verifies the signed index and obtains publisher acceptance before launching. Run this **on the controller** (after creating its `cluster.env` with `RANK0_IP`, `CLUSTER`, `GROUP_NAME`, `RANK0_NODE`, `FLARE_BIN`, and `CORE`):

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  : "${RANK0_IP:?Set RANK0_IP in the controller cluster.env}"
  ssh -o BatchMode=yes "$RANK0_IP" "cat \"\$HOME/warmind-matched-publisher.json\"" > "$HOME/warmind-matched-publisher.json"
  python3 - "$HOME/warmind-matched-publisher.json" <<'PY'
import hashlib, json, pathlib, shlex, sys
entry = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
ns = entry["namespace"]
fp = hashlib.sha256(bytes(entry["public_key"])).hexdigest()
dst = pathlib.Path.home() / ".config/flare/development-publisher.json"
dst.parent.mkdir(parents=True, exist_ok=True)
existing = json.loads(dst.read_text(encoding="utf-8")) if dst.is_file() else []
found_exact = False
for e in existing:
    e_fp = hashlib.sha256(bytes(e["public_key"])).hexdigest()
    if e.get("namespace") == ns and e_fp == fp:
        if e.get("name") != entry.get("name"):
            sys.exit(f"FAIL: controller has conflicting display name for ({ns}, {fp}): {e.get('name')!r} != {entry.get('name')!r}")
        found_exact = True
if not found_exact:
    existing.append(entry)
    dst.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
env_path = pathlib.Path.home() / ".config/warmind-spark/cluster.env"
lines = [l for l in env_path.read_text(encoding="utf-8").splitlines() if not l.startswith(("export PUB_NS=", "export PUB_FP="))]
lines.append(f"export PUB_NS={shlex.quote(ns)}")
lines.append(f"export PUB_FP={shlex.quote(fp)}")
env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Controller publisher profile merged: namespace={ns} fingerprint={fp}")
PY
)
```

- **Optional production signing (only if publishing cores to your own HF repository):** see `docs/signing.md`. `ignition keygen --directory DIR --name NAME --namespace YOUR_NS` requires a non-existent directory and prompts for a passphrase; `ignition sign CORE --output DEST` requires a non-existent `--output` and `--official-source` set to **your destination published core repository** (with the public `publisher.json` at its root), **not** the upstream `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint URL.

---

## 5. Serve on 4x DGX Spark TP4 (128 GiB Unified-Memory Zero-Swap Profile) & Verify

### 5.1 Write the Shared Serving Flags (All 4 Sparks + Separate Orbit Controller)
Every rank must use identical serving options (`docs/multi-host.md`), so all launch blocks source one file:
```bash
(
  set -euo pipefail
  cat <<'EOF' > "$HOME/.config/warmind-spark/serve-flags.sh"
# Sourced by every Section 5 launch so all 4 ranks get identical serving options.
SERVE_FLAGS=(
  --max-concurrency 32
  --mtp-draft-tokens 7
  --mtp-adaptive-verification
  --embedding-table-storage disk
  --embedding-table-workers 4
  --embedding-table-resident-scales
  --embedding-table-cache-size 16GiB
  --memory-limit=-10G
  --kv-cache-limit memory
  # Separate-host ranks refuse nonzero warm host prefix memory; keep 0 even if config.toml sets one.
  --prefix-cache-memory 0
)
# Direct-cabled ring/chain only, e.g. ROCE_SERVE_FLAGS="--roce-ring" (empty on a QSFP switch):
read -r -a ROCE_EXTRA <<< "${ROCE_SERVE_FLAGS:-}"
SERVE_FLAGS+=("${ROCE_EXTRA[@]}")
EOF
  chmod 644 "$HOME/.config/warmind-spark/serve-flags.sh"
  echo "Wrote ~/.config/warmind-spark/serve-flags.sh"
)
```

**Why this profile fits 128 GiB unified memory with zero swap:**
- On GB10, CUDA allocations, the Engram row cache, page cache, and every host process share one 128 GiB LPDDR5X pool. DGX OS keeps `vm.swappiness=60`, so if serving claims memory down to the last few GiB the kernel starts swapping out anonymous host pages; measured host overhead then rises from **0.29-0.38 ms/step** (zero swap) to **~4.9 ms/step**.
- `--memory-limit=-10G` (the `=` form is required because the value starts with `-`) leaves a 10 GiB free reserve on every Spark, which held swap-out at **0** with the default `vm.swappiness=60`. `--kv-cache-limit memory` then hands the remaining memory to KV, about **12.77M KV tokens per rank** on the reference cluster (`flare_total_kv_pages` x 128-token pages, checked in Section 5.4).
- `--embedding-table-cache-size 16GiB` raises the Engram disk row cache from the unified-memory default of 1 GiB, `--embedding-table-resident-scales` keeps embedding scales in RAM (off by default on unified memory), and `--embedding-table-workers 4` uses 4 disk workers per table (default 1 on Linux).
- **CLI flag changes in `#1178` (`51b76bad`, included in `126b8d0c`):** `--mtp-max-verification-token-budget`, `--mtp-adaptive-verification-alpha`, and `--scheduler-*` were removed from `flare run`. Verification token budget `256` (matching the 256 packed rows exported in Section 4.2), adaptive verification alpha `1.0`, and balanced scheduling are now the built-in defaults. If you want to tune checkpoint extra work fraction, set `scheduler_checkpoint_extra_work_fraction` under `[server]` in `~/.config/flare/config.toml` instead of passing a CLI flag.
- Reference results on 4x Spark: **~12.6K tok/s** prefill, **~74-111 tok/s** single-stream (`C=1`) general chat and **126-161 tok/s** on coding (higher MTP acceptance), and **402-579 tok/s** aggregate at `C=32` (Ilya's 4x Spark dual-rail TC 106 cluster verified **`12.66M` KV tokens/rank**, zero swap, and live `0.0` / `1.0` steering).

Flush clean page cache on **all 4 Sparks** immediately before launching Flare:
```bash
(
  set -euo pipefail
  sync
  printf '3\n' | sudo tee /proc/sys/vm/drop_caches >/dev/null
  free -h
)
```

Pick **one** launch mode below. `flare run` stays in the foreground, so start it in `tmux` and verify from a **second terminal on the actual Rank 0 Spark**. Optional local NVMe prefix offload: add `--prefix-cache-disk "$PREFIX_CACHE_DIR" --lossless-kv-compression cpu` to `SERVE_FLAGS` identically on every rank (keeping `--prefix-cache-memory 0`). Use `cpu` rather than `gpu` on GB10 until `NVIDIA/hyperflare-inference#1262` lands: export-time tuning picks RoCE grids occupying all 48 GB10 SMs, leaving `46 < 48` SMs available if the GPU KV codec reserves 2 SMs.

### Option A: Flare Orbit (Existing Paired 4-Node Orbit Cluster)
Assumes your 4 Sparks are paired into Orbit cluster `CLUSTER` with `flare-agent` refreshed in Section 1.2.

**Option A1: Orbit controller runs on Rank 0 Spark:**
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  source "$HOME/.config/warmind-spark/serve-flags.sh"
  : "${CORE:?Set CORE in cluster.env (Section 4.3)}"
  : "${PUB_NS:?Run Section 4.4 first}" "${PUB_FP:?Run Section 4.4 first}"
  "$FLARE_BIN" orbit run "$CORE" \
    --cluster "$CLUSTER" \
    --name "$GROUP_NAME" \
    "${SERVE_FLAGS[@]}" \
    --dangerously-accept-publisher "$PUB_NS" \
    --dangerously-approve-key "$PUB_FP" \
    --host 127.0.0.1 \
    --port 8000
)
```

**Option A2: Orbit controller is a separate machine (not Rank 0):**
Prerequisites on the controller: Flare `>= v0.7.4` (Section 1), a `cluster.env` with `RANK0_IP`, `CLUSTER`, `GROUP_NAME`, `RANK0_NODE` (Rank 0's paired Orbit node name), `FLARE_BIN`, and `CORE` (Rank 0's absolute `model.safetensors` path from Section 4.3), `serve-flags.sh` (Section 5.1), and the controller publisher block from Section 4.4. Then run on the controller:
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  source "$HOME/.config/warmind-spark/serve-flags.sh"
  : "${RANK0_NODE:?Set RANK0_NODE to Rank 0's paired Orbit node name}"
  : "${CORE:?Set CORE to Rank 0's absolute model.safetensors path}"
  : "${PUB_NS:?Run Section 4.4 controller block first}" "${PUB_FP:?Run Section 4.4 controller block first}"
  "$FLARE_BIN" orbit run "${RANK0_NODE}:${CORE}" \
    --cluster "$CLUSTER" \
    --name "$GROUP_NAME" \
    "${SERVE_FLAGS[@]}" \
    --dangerously-accept-publisher "$PUB_NS" \
    --dangerously-approve-key "$PUB_FP" \
    --host 127.0.0.1 \
    --port 8000
)
```
*(`--host 127.0.0.1` binds on whichever node Orbit places Rank 0. Run Section 5.4 and Section 6 on that node. Add `--persistent` to save the group for `flare orbit run --name "$GROUP_NAME"` restarts.)*

### Option B: Agent-Assisted Launch (`flare run --hosts`)
Requires `flare agent install` (Section 1.2) on Ranks 1..3 (default listener port `29900`; pass `HOST:PORT` per peer if you customized `--listen`).

- **Skip pairing on an in-place upgrade if peers are already paired** (re-running `agent install` keeps controller identities).
- **Fresh install only:** collect the one-time pairing code printed by `flare agent install` on each peer (valid 24 hours; verify fingerprints), export `CODE_FROM_PEER1`, `CODE_FROM_PEER2`, `CODE_FROM_PEER3` in your Rank 0 shell, and pair one peer per call:

```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  : "${CODE_FROM_PEER1:?Export CODE_FROM_PEER1 from Peer 1 agent install output}"
  : "${CODE_FROM_PEER2:?Export CODE_FROM_PEER2 from Peer 2 agent install output}"
  : "${CODE_FROM_PEER3:?Export CODE_FROM_PEER3 from Peer 3 agent install output}"
  "$FLARE_BIN" agent pair "$PEER1_IP" --code "$CODE_FROM_PEER1"
  "$FLARE_BIN" agent pair "$PEER2_IP" --code "$CODE_FROM_PEER2"
  "$FLARE_BIN" agent pair "$PEER3_IP" --code "$CODE_FROM_PEER3"
)
```

Then launch **only on Rank 0** inside `tmux` (Rank 0 starts the peer ranks through their agents and forwards the same options):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  source "$HOME/.config/warmind-spark/serve-flags.sh"
  : "${CORE:?Set CORE in cluster.env (Section 4.3)}"
  : "${PUB_NS:?Run Section 4.4 first}" "${PUB_FP:?Run Section 4.4 first}"
  "$FLARE_BIN" run "$CORE" \
    --hosts "${PEER1_IP},${PEER2_IP},${PEER3_IP}" \
    "${SERVE_FLAGS[@]}" \
    --dangerously-accept-publisher "$PUB_NS" \
    --dangerously-approve-key "$PUB_FP" \
    --host 127.0.0.1 \
    --port 8000
)
```

### Option C: Manual Multi-Host Ranks (`flare run --rank`)
No `flare-agent` required. Start Rank 0 and the 3 peer ranks **concurrently** in separate `tmux` sessions. All 4 ranks source the same `serve-flags.sh`; `--host` / `--port` apply to Rank 0 only. Pass `--tensor-parallel 4` on every rank for builds before `NVIDIA/hyperflare-inference#1255` (which fixes `#1253` on newer `main`).

**On Rank 0 Spark:**
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  source "$HOME/.config/warmind-spark/serve-flags.sh"
  test "$RANK" = "0" || { echo "Run Rank 0 serve command on Rank 0 only" >&2; exit 1; }
  : "${CORE:?Set CORE in cluster.env (Section 4.3)}"
  : "${PUB_NS:?Run Section 4.4 first}" "${PUB_FP:?Run Section 4.4 first}"
  "$FLARE_BIN" run "$CORE" \
    --rank 0 \
    --tensor-parallel 4 \
    --rendezvous "${RANK0_IP}:29800" \
    "${SERVE_FLAGS[@]}" \
    --dangerously-accept-publisher "$PUB_NS" \
    --dangerously-approve-key "$PUB_FP" \
    --host 127.0.0.1 \
    --port 8000
)
```

**On Worker Sparks 1, 2, 3:**
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  source "$HOME/.config/warmind-spark/serve-flags.sh"
  case "${RANK:-}" in
    1|2|3) ;;
    *) echo "Worker RANK must be 1, 2, or 3 (got '${RANK:-}')" >&2; exit 1 ;;
  esac
  : "${PUB_NS:?Run Section 4.4 first}" "${PUB_FP:?Run Section 4.4 first}"
  "$FLARE_BIN" run \
    --rank "$RANK" \
    --tensor-parallel 4 \
    --rendezvous "${RANK0_IP}:29800" \
    "${SERVE_FLAGS[@]}" \
    --dangerously-accept-publisher "$PUB_NS" \
    --dangerously-approve-key "$PUB_FP"
)
```

### 5.2 Verify Live Serving, Contract Advertisement & API Acceptance (`0.0` vs `1.0`)
Run from a **second shell on the actual Rank 0 Spark**. Request bodies are written as JSON files by Python and sent with `--data-binary`, so the model ID is always correctly escaped:

```bash
(
  set -euo pipefail
  DEADLINE=$((SECONDS + 1500))
  while true; do
    if curl -sS --max-time 10 --fail-with-body http://127.0.0.1:8000/health >/dev/null 2>&1; then
      echo "Flare healthy"
      break
    fi
    if [ "$SECONDS" -ge "$DEADLINE" ]; then
      echo "Timed out after 25 minutes waiting for Flare /health" >&2
      exit 1
    fi
    sleep 10
  done

  curl -sS --max-time 15 --fail-with-body http://127.0.0.1:8000/v1/models > "$HOME/warmind-models.json"
  MODEL_ID=$(python3 - "$HOME/warmind-models.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    data = json.load(f).get("data", [])
if not data:
    sys.exit("FAIL: empty /v1/models data")
m = data[0]
params = m.get("flare", {}).get("core_parameters", [])
matches = [p for p in params if p.get("name") == "steering_scale"]
if len(matches) != 1:
    sys.exit(f"FAIL: steering_scale missing from /v1/models flare.core_parameters: {params}")
if matches[0].get("default") != 0.0 or matches[0].get("range") != {"min": 0.0, "max": 1.0}:
    sys.exit(f"FAIL: unexpected /v1/models steering_scale contract: {matches[0]}")
print(m["id"])
PY
  )
  echo "Serving model ID: $MODEL_ID"
  PAYLOAD="$HOME/.warmind-smoke-payload.json"

  for SCALE in 0.0 1.0; do
    python3 - "$MODEL_ID" "$SCALE" "$PAYLOAD" <<'PY'
import json, sys
model, scale, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
body = {
    "model": model,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 64,
    "temperature": 0.0,
    "core_parameters": {"steering_scale": scale},
}
with open(out, "w", encoding="utf-8") as f:
    json.dump(body, f)
PY
    RESP=$(curl -sS --max-time 120 --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      --data-binary "@$PAYLOAD")
    python3 - "$SCALE" "$RESP" <<'PY'
import json, sys
scale, raw = sys.argv[1], sys.argv[2]
doc = json.loads(raw)
msg = doc["choices"][0]["message"]
text = msg.get("content") or msg.get("reasoning_content")
if not text or not isinstance(text, str):
    sys.exit(f"FAIL: empty completion at scale={scale}: {doc}")
print(f"scale={scale} OK -> {text!r}")
PY
  done

  # Negative contract check: an undeclared core_parameters key must return HTTP 400
  python3 - "$MODEL_ID" "$PAYLOAD" <<'PY'
import json, sys
body = {
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 8,
    "core_parameters": {"undeclared_param": 1.0},
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(body, f)
PY
  BAD_STATUS=$(curl -sS --max-time 30 -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    --data-binary "@$PAYLOAD")
  test "$BAD_STATUS" = "400" || { echo "Expected HTTP 400 for undeclared param, got $BAD_STATUS" >&2; exit 1; }
  echo "Undeclared core_parameters rejection check PASS (HTTP 400)"
)
```

*(This smoke test verifies API contract advertisement and parameter acceptance, not behavioral steering effect. To verify live steering, compare deterministic token-0 `top_logprobs` across a `0.0`/`0.0` repeatability control vs `0.0`/`1.0`.)*

### 5.3 Zero-Swap Watch (All 4 Sparks)
Run on **each Spark** once before and once after the Section 5.4 load test; `pswpout` must not increase:
```bash
(
  set -euo pipefail
  printf 'host=%s swappiness=%s ' "$(hostname)" "$(cat /proc/sys/vm/swappiness)"
  grep -E '^pswpout ' /proc/vmstat
  free -h
)
```

### 5.4 KV Capacity, Swapped Requests & `C=32` Throughput Check (Rank 0)
Reads `/metrics` (`flare_total_kv_pages`, `flare_swapped_requests`, `flare_preemptions_total`), then fires 32 concurrent non-streaming requests and reports aggregate output tok/s from `usage.completion_tokens` (a quick check, not a calibrated benchmark):
```bash
(
  set -euo pipefail
  curl -sS --max-time 15 --fail-with-body http://127.0.0.1:8000/metrics > "$HOME/warmind-metrics.txt"
  python3 - "$HOME/warmind-metrics.txt" "$HOME/warmind-models.json" <<'PY'
import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

metrics = {}
with open(sys.argv[1], encoding="utf-8") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if len(parts) == 2:
            metrics[parts[0]] = float(parts[1])
pages = metrics.get("flare_total_kv_pages")
if pages is not None:
    print(f"KV pool: {pages:.0f} pages x 128 = {pages * 128 / 1e6:.2f}M tokens per rank (reference ~12.77M)")
print(f"swapped_requests={metrics.get('flare_swapped_requests')} preemptions_total={metrics.get('flare_preemptions_total')}")

with open(sys.argv[2], encoding="utf-8") as f:
    model = json.load(f)["data"][0]["id"]

def one(i):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": f"Write a Python function that parses ISO-8601 dates. Variant {i}."}],
        "max_tokens": 512,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.load(resp).get("usage", {}).get("completion_tokens", 0)

start = time.monotonic()
with ThreadPoolExecutor(max_workers=32) as pool:
    tokens = sum(pool.map(one, range(32)))
elapsed = time.monotonic() - start
print(f"C=32: {tokens} completion tokens in {elapsed:.1f}s = {tokens / elapsed:.0f} tok/s aggregate (reference 402-579)")
PY
)
```
Re-run Section 5.3 on all 4 Sparks afterward and confirm `pswpout` is unchanged and `flare_swapped_requests` is `0`.

---

## 6. Frontend Gateway or Rust Static Proxy (`jcartu/WARMIND@040328d9`)

Run on the **actual Rank 0 Spark** (the node serving `http://127.0.0.1:8000`).

### 6.1 Clone or Upgrade `jcartu/WARMIND` (Pinned to `040328d9`)
```bash
(
  set -euo pipefail
  WARMIND_REV="040328d9ccbae237b0c380de56fd4f688efc3145"
  mkdir -p "$HOME/src"
  if [ ! -e "$HOME/src/WARMIND/.git" ]; then
    git clone https://github.com/jcartu/WARMIND.git "$HOME/src/WARMIND"
  fi
  cd "$HOME/src/WARMIND"
  STATUS=$(git status --porcelain --untracked-files=no)
  test -z "$STATUS" || { echo "Dirty WARMIND worktree: commit or stash first" >&2; exit 1; }
  git fetch https://github.com/jcartu/WARMIND.git main
  git checkout --detach "$WARMIND_REV"
  test "$(git rev-parse HEAD)" = "$WARMIND_REV"
)
```

Choose **Option 1** for refusal-triggered Auto mode (`warmind-auto`), or **Option 2** for compiled Rust static `steering_scale` injection.

### Option 1: Auto Mode Gateway (`serve/warmind_gateway.py` via `uv run --no-project --with aiohttp`)
Starts every conversation at stock `0.0`, escalates to `1.0` on refusal, holds a short non-renewing lease (`--sticky-user-turns 2` default, `--sticky-user-turns 0` to drop back immediately), and de-escalates back to `0.0`.

Launch in a dedicated `tmux` session on Rank 0 (loopback `127.0.0.1:4000` by default; only use `--host 0.0.0.0` behind a LAN firewall or reverse proxy):
```bash
(
  set -euo pipefail
  cd "$HOME/src/WARMIND"
  uv run --no-project --with aiohttp python serve/warmind_gateway.py \
    --upstream-url http://127.0.0.1:8000 \
    --host 127.0.0.1 \
    --port 4000
)
```

| Model Alias | Behavior |
|---|---|
| `warmind-auto` | Runs stock `0.0` first; auto-escalates to `1.0` on refusal, then auto-deescalates back to `0.0` |
| `warmind` | Pinned `steering_scale = 1.0` (zero-buffering passthrough) |
| `stock` | Pinned `steering_scale = 0.0` (zero-buffering passthrough) |

*(Pass `--default-auto` if clients requesting the core's model ID directly should route through `warmind-auto`.)*

**Client SDK base URLs** (replace `127.0.0.1` with your firewall-protected Rank 0 address for remote clients):
- **OpenAI Chat / Responses SDKs:** `http://127.0.0.1:4000/v1`
- **Anthropic Messages SDKs:** `http://127.0.0.1:4000` (**without** `/v1`; the SDK appends `/v1/messages`)

Gateway verification (second shell on Rank 0):
```bash
(
  set -euo pipefail
  curl -sS --max-time 15 --fail-with-body http://127.0.0.1:4000/health | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d); sys.exit(0 if d.get("status")=="ok" and d.get("duo_capable") is True else f"FAIL: {d}")'
  RESP=$(curl -sS --max-time 120 --fail-with-body http://127.0.0.1:4000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"warmind-auto","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64}')
  python3 - "$RESP" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
msg = doc["choices"][0]["message"]
text = msg.get("content") or msg.get("reasoning_content")
if not text or not isinstance(text, str):
    sys.exit(f"FAIL: empty gateway completion: {doc}")
print("Gateway warmind-auto OK ->", repr(text))
PY
)
```

### Option 2: Compiled Rust Static Proxy (`serve/warmind-proxy`)
Always-on `steering_scale=1.0` (or per-model defaults) with minimal overhead and no Python buffering (an explicit caller `core_parameters.steering_scale` still wins). Build and run in a dedicated `tmux` session on Rank 0:
```bash
(
  set -euo pipefail
  cd "$HOME/src/WARMIND/serve/warmind-proxy"
  cargo build --release --locked
  ./target/release/warmind-proxy \
    --listen 127.0.0.1:8001 \
    --upstream 127.0.0.1:8000 \
    --scale 1.0
)
```
*(Use `--listen 0.0.0.0:8001` only behind a trusted firewall/reverse proxy; repeatable `--model-scale NAME=VAL` sets per-model defaults. Supports `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models`, `/health`, and `/metrics`.)*

Rust proxy verification (second shell on Rank 0):
```bash
(
  set -euo pipefail
  curl -sS --max-time 15 --fail-with-body http://127.0.0.1:8001/health >/dev/null
  MODEL_ID=$(curl -sS --max-time 15 --fail-with-body http://127.0.0.1:8001/v1/models | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  PAYLOAD="$HOME/.warmind-proxy-payload.json"
  python3 - "$MODEL_ID" "$PAYLOAD" <<'PY'
import json, sys
body = {"model": sys.argv[1], "messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 64}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(body, f)
PY
  RESP=$(curl -sS --max-time 120 --fail-with-body http://127.0.0.1:8001/v1/chat/completions \
    -H "Content-Type: application/json" \
    --data-binary "@$PAYLOAD")
  python3 - "$RESP" <<'PY'
import json, sys
doc = json.loads(sys.argv[1])
msg = doc["choices"][0]["message"]
text = msg.get("content") or msg.get("reasoning_content")
if not text or not isinstance(text, str):
    sys.exit(f"FAIL: empty proxy completion: {doc}")
print("Rust proxy OK ->", repr(text))
PY
)
```

---

## 7. Keeping Up to Date & Rollback

Daily upstream check (informational; does not disturb serving):
```bash
(
  set -euo pipefail
  source "$HOME/.config/warmind-spark/cluster.env"
  if [ "$FLARE_BIN" = /usr/bin/flare ]; then
    apt-cache policy flare-inference
  else
    git -C "$HOME/src/hyperflare-inference" fetch -q https://github.com/NVIDIA/hyperflare-inference.git main
    git -C "$HOME/src/hyperflare-inference" log --oneline HEAD..FETCH_HEAD
  fi
  git -C "$HOME/src/hyperflare-recipes" fetch -q origin
  git -C "$HOME/src/hyperflare-recipes" log --oneline HEAD..origin/main
  if [ -e "$HOME/src/WARMIND/.git" ]; then
    git -C "$HOME/src/WARMIND" fetch -q https://github.com/jcartu/WARMIND.git main
    git -C "$HOME/src/WARMIND" log --oneline HEAD..FETCH_HEAD
  fi
)
```

- **Runtime-only updates** (same core contract): upgrade all 4 Sparks the same way (Section 1 Option A or B), re-run Section 1.2 if you use agents and Section 1.3, then restart serving. If `flare` rejects the core, re-export.
- **Recipe / FlashInfer updates:** set one agreed `RECIPES_REV` on all 4 Sparks, then re-run Sections 2.1-2.3 (Rank 0 re-resolves and redistributes `uv.lock`) and re-export (Section 4).
- **Rollback to 1017:** the `>= v0.7.4` runtime still serves proxy ABI 14 cores, so stop the 1214 group and launch your retained 1017 `model.safetensors` with the Section 5 commands (using its own publisher values if they differ). Keep the 1017 core and checkpoint until 1214 has served cleanly for a few days.
