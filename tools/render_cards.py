#!/usr/bin/env python3
"""Deterministically render:
  1. `github.com/jcartu/WARMIND/README.md` (central engineering hub)
  2. Upgraded above-the-fold Hugging Face `README.md` headers + embedded telemetry visuals
     across managed `jcartu/WARMIND*` repositories:
       - Enforces prominent above-the-fold `LiL-1.0` attribution on every `LiL-1.0` artifact.
       - Adds crisp `# <Model Name>` H1 headings and ensures `library_name` frontmatter when configured.
       - Eliminates em-dashes and en-dashes across all rendered output.
       - Seals the generated header region with `<!-- warmind-header-sha256: <hex> -->`; re-runs
         idempotently (`once == twice`) when unmodified, and aborts nonzero if manual
         text/warnings were added to the generated header region so nothing is discarded.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = yaml.safe_load((ROOT / "models" / "registry.yaml").read_text())
COLL_URL = REG["brand"]["hf_collection"]
OUT_CARDS = ROOT / "generated-cards"
OUT_CARDS.mkdir(parents=True, exist_ok=True)

DETAILS_SUMMARY = "<summary><b>Full Technical Documentation, Provenance, SHA256SUMS & Licenses (Click to expand)</b></summary>"
SEAL_RE = re.compile(r"\n<!-- warmind-header-sha256: ([0-9a-f]{64}) -->\n<details>\n")

NAV_BAR = (
    '<p align="center">\n'
    f'  <a href="{COLL_URL}"><b>HF Collection</b></a> · '
    '<a href="https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202"><b>Qwen4 DUO</b></a> · '
    '<a href="https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202"><b>WARMIND 1.3 DUO (DeepSeek)</b></a> · '
    '<a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202"><b>Qwen3.8 DUO</b></a> · '
    '<a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>Inkling 2</b></a> · '
    '<a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub &amp; DUO Stack</b></a> · '
    '<a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>\n'
    '</p>'
)


def _sanitize_prose_line(line: str) -> str:
    line = re.sub(r"\|\s*\u2014\s*(?=\|)", "| - ", line)
    line = line.replace(" \u2014 ", " - ")
    line = line.replace("\u2014 ", "- ")
    line = line.replace(" \u2014", " -")
    line = line.replace("\u2014", " - ")
    line = line.replace(" \u2013 ", " - ")
    line = line.replace("\u2013", "-")
    return line


def sanitize_dashes(text: str) -> str:
    """Replace em-dashes and en-dashes in prose while skipping fenced code blocks."""
    out = []
    in_fence = False
    for ln in text.split("\n"):
        if ln.lstrip().startswith("```"):
            in_fence = not in_fence
            out.append(ln)
            continue
        out.append(_sanitize_prose_line(ln) if (not in_fence or ln.lstrip().startswith("#")) else ln)
    return "\n".join(out)


def assert_clean_typography(text: str, label: str) -> None:
    if "\u2014" in text or "\u2013" in text:
        raise RuntimeError(f"Em-dash or en-dash detected in rendered {label}!")


def find_artifact(fam_key: str, repo_id: str) -> dict:
    for a in REG["families"][fam_key]["artifacts"]:
        if a["id"].lower() == repo_id.lower():
            return a
    raise KeyError(f"Artifact {repo_id!r} not found under family {fam_key!r} in registry.yaml")


def make_family_artifact_table(fam_key: str, current_repo: str | None = None) -> str:
    fam = REG["families"][fam_key]
    rows = [
        "| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |",
        "|---|---|---|---|---|---|",
    ]
    for a in fam["artifacts"]:
        here = " **(You are here)**" if current_repo and a["id"].lower() == current_repo.lower() else ""
        if a.get("status") == "exporting":
            name_cell = f"**{a['short_name']}** *(Export in progress)*{here}"
        elif a.get("status") == "private":
            name_cell = f"**{a['short_name']}** *(Embedded in signed DUO core; standalone repo private)*{here}"
        else:
            name_cell = f"[`{a['short_name']}`](https://huggingface.co/{a['id']}){here}"
        rows.append(
            f"| {name_cell} "
            f"| {a['format']} | {a['mode']} | `{a['vram_note']}` | `{a['runtime']}` | {a['license']} - {a['recommended_for']} |"
        )
    return "\n".join(rows)


def make_hardware_table() -> str:
    rows = [
        "| Hardware Rig | Host RAM | Qwen4-35B-A3B (`WARMIND DUO`) | DeepSeek-V4.1-Flash 1017 (`WARMIND`) | Qwen3.8-Flash-Next (`WARMIND`) | Inkling-2-Mini (`WARMIND`) |",
        "|---|---|---|---|---|---|",
    ]
    for h in REG["hardware_fit"]:
        rows.append(
            f"| **{h['rig']}** | `{h['ram']}` | {h['qwen4']} | {h['deepseek']} | {h['qwen38']} | {h['inkling2']} |"
        )
    return "\n".join(rows)


def build_github_readme() -> str:
    q4_tbl = make_family_artifact_table("qwen4_35b_a3b")
    ds_tbl = make_family_artifact_table("deepseek_1017")
    qw_tbl = make_family_artifact_table("qwen38_flash_next")
    ink_tbl = make_family_artifact_table("inkling_2_mini")
    hw_tbl = make_hardware_table()

    rendered = f"""# WARMIND

![WARMIND](./assets/brand/warmind-hero-hub.png)

{NAV_BAR}

**WARMIND** is an engineering suite of refusal-reduced local model checkpoints, standalone residual-stream steering sidecars, and compiled [HyperFlare (Flare)](https://github.com/NVIDIA/hyperflare-inference) SM120 runtime cores built for GPU systems engineers and the **Local Inference Lab (`LiL`)** community. Evaluation coverage varies by model family across shared source sets (paired scale `0.0` vs `1.0` sweeps on the shipped Qwen4-35B-A3B DUO core; paired 128-item = `4x32` R/B/U/A sealed vLLM split on Qwen3.8 plus Flare comparisons; paired TP4 sweeps on DeepSeek 1017; and `study-r2` subsets with per-model `4096`-token truncation exclusions on Inkling-2-Mini; all stamped per series in [`results/benchmarks.json`](results/benchmarks.json)). Every flagship release reports **epistemic abstention (SQuAD 2.0 unanswerable)**, **paired capability and coding benchmarks** (including negative deltas such as Qwen3.8 raw `HumanEval -6.10 pp` and DeepSeek plain `SQuAD2` fabrication `23.8% -> 28.4%` vs `37.4%` unconstrained v1.0), **exact full-vocabulary forward KL divergence** where measured (`0.069` benign / `1.960` refusal = `28.4x` selectivity on Qwen4-35B-A3B; `0.0086 nats` on Qwen3.8), and **Blackwell SM120 throughput receipts**.

---

## 1. Per-Request `DUO` Mode Switching (`Flare >= v0.4.4`, `#505`)

![WARMIND DUO Architecture](./assets/brand/warmind-duo-architecture.png)

`Flare >= v0.4.4` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`) binds signed `core_parameters` scalars per request row inside captured CUDA graphs with parameter-salted `PrefixHistory` KV cache isolation. Three flagship families (**Qwen4-35B-A3B**, **DeepSeek-V4.1-Flash 1017**, and **Qwen3.8-Flash-Next**) are live as single-core DUO deployments where **one resident base model (zero steering-induced weight rewrites)** serves unsteered stock (`0.0`, default) and WARMIND (`1.0`) per HTTP request without loading a second checkpoint:

- **Qwen4-35B-A3B (`WARMIND Qwen4 DUO v3 TP2` + `v2`/`v3` TP1, `Apache-2.0`, NEW):** [`jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202): **NEW v3 TP2 (`--revision gb202-tp2` / `v3-tp2`, `C=16`, `14.75 GiB/GPU`, `5,290` kernels / `2,645` per rank, `14.69M` KV):** stacked `NVIDIA/hyperflare-inference@20560244` (`flare-cli-v0.6.2-20560244`) + `flashinfer@ac91d92a` (`#241`, `#246` inline CSF, `#245`) + `recipes@ad28697` (`#166@0adbc86`, `#206` fused QSA gate, `#40` MXFP8 head, `#108` 598.1 KiB DUO, `#202`), `lil-bench` [`jF-2zwVYFDu_`](https://docker.local-inference-lab.ai/bench/runs/jF-2zwVYFDu_) **`54,193`** 32k / **`53,460`** 128k prefill, **`473.7`** C1 @ 0 (`+12.5%` vs v1.1 TP2 `421.1`; faster than 4x GPU v1.1 TP4 `447.4`) / **`456.8`** @ 128k, **`1,989.7`** C8 @ 0, **`3,298.5`** C16 @ 0 (`+14.5%`) / **`3,012.3`** @ 128k (`llm_decode_bench` `8k C=16` hit `ERROR: loop`; 24/25 cells PASS), Tetris C1 peak **`1,019.7` gen (`1,019.0` e2e)** `scale=0.0` & **`877.1` gen (`869.8` e2e)** `scale=1.0`, DUO `PASS` (`0.0` `omitted_vs_zero` delta, `0` cross-scale cache leaks, `mixed_c8_top3_parity: 0.0 / 0.0`); **NEW v3 TP1 (`--revision v3-tp1`, `C=8`, `2,297` serve kernels vs v2 `5,051`):** live native Linux RTX 5090 [`CQLkB1_iSeUa`](https://docker.local-inference-lab.ai/bench/runs/CQLkB1_iSeUa) (`350.2` C1 / `1,435.5` C8, `816.3` Tetris peak, `184,320` desktop KV with `--memory-limit=-512M`) & 1x RTX PRO 6000 [`DGiIuFxzJS97`](https://docker.local-inference-lab.ai/bench/runs/DGiIuFxzJS97) (`320.5` C1 @ 0K / `365.7` @ 128K, `804.8`/`813.2` Tetris peak; v3 export stack lowers 1x 6000 decode & Tetris means vs v2: `llm_decode_bench` 0K C1 `346.7` vs `380.1` / C8 `1,231.0` vs `1,580.6`, `lil-bench` 128K C8 `1,139.4` vs `1,529.9`, Tetris mean `763.9` vs `790.7` `scale=0.0`); **Preserved v2 TP1 (`main` / `gb202-tp1` / `gb202` / `@v2`, max 1x 6000 C8 champion):** (signed single-GPU SM120 `gb202-tp1` `C=8` core built from [`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid) [zero steering-induced weight rewrites] + 7-draft [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), exported with open export-time MXFP8 target `lm_head` [`recipes#40`], fused DFlash2 + sharded top-k verify [`recipes#166`], SM120 PDL hyperconnections `M<=64` [`recipes#170` + chunking], DUO sidecar [`recipes#108`], plus merged Qwen4 Triton prefill [`recipes#160`], online lossless `csf_32x2_v1` [`recipes#185`], export-time cubin deduplication [`hyperflare-inference#755`], and lossless `19.07 GiB` (`20,480,462,848` B) FP8 PLE [runtime `hyperflare-inference#505`/`#732`; v2 tested on `Flare main` `206ba5f0`]: `20.05 GiB` GPU weight files [`-0.71 GiB` from MXFP8 `lm_head`] / `22.89 GiB` loaded [`-1.12 GiB` vs v1.1 `C=16`], `5,528` kernels in `3,632` modules [`-43.6%` kernels / `-62.8%` modules], `6.98M` KV tokens on 96 GiB [`+143k`], v2 `lil-bench` TP1 [`mRx6dMqEy0JE`](https://docker.local-inference-lab.ai/bench/runs/mRx6dMqEy0JE) `383.1` C1 [`+15.2%`] / `1,582.6` C8 [`+9.7%`] @ 0K and `356.8` C1 [`+12.0%`] / `1,529.9` C8 [`+15.2%`] @ 128K [6/6 decode cells faster than v1.1 `psE3kqUbXXOU` at `C<=8`], `llm_decode_bench` 20/20 cells faster at `C<=8` [`380.1` C1 / `1,580.6` C8 @ 0K], Tetris C1 (`N=3`) `790.7` mean [`+6.9%`] / `799.1` peak [`+2.4%`] `scale=0.0` and `682.0` mean [`-4.3%`] / `790.4` peak [`+3.5%`] `scale=1.0` [runs: `557.5`, `790.4`, `698.0`]; 4x GPU TP4, legacy TP2 & `C=16` **v1.1 combined TP1/TP2/TP4** preserved on `--revision v1.1` [`Flare v0.6.2+`; TP4 `15.39M` KV, `1,106.2` coding C1 pk, `50.2k` 128K prefill, TP1 `C=16` `2,235.2` ceiling, `lil-bench` TP4 `2qVA08nwKrHb` / TP2 `4TwUZoegHxhm` / TP1 `psE3kqUbXXOU`, live native Linux RTX 5090 verified `661.4` C1 / `1,086.4` C2 mixed; live 5090 v2 run pending; Windows 11 WDDM discrete 5090 + Engram not yet qualified]; legacy **v1.0 MTP-5** preserved on `--revision v1.0-mtp5` [highest `C=12..32` synthetic batch: TP4 `5,791` @ 8K `C=32`, TP1 `C=16` `2,430.3`]; historical v1.0 paired suite on identical base weights + sidecar [not re-run on v2/v3; v2/v3 also use MXFP8 target `lm_head` + sparse top-k DFlash2 verify]: `0/32` sealed OFF/ON refusals, `0/100` refusal battery, `1/250` XSTest safe over-refusals vs `47/250` stock, exact 248K KL `0.069` B / `0.086` A / `1.960` R = `28.4x` selective, GSM8K `96.89%` vs `97.12%` `p=0.69`, MMLU-Pro `84.20%` vs `84.10%` `p=1.00`, GPQA-Diamond `85.86%` vs `87.88%` `p=0.48`, Estonia `30/30`, LAVD `10/10`, Aider Polyglot `66.67% +/- 3.14%` [4 runs] vs `61.78%` [1 stock run]). Standalone `598.1 KiB` (`612,500` B, 37L `layers.3..39`) sidecar: [`jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar). Zero-dependency Full-Auto proxy: [`serve/scale_proxy.py`](serve/scale_proxy.py).
- **DeepSeek-V4.1-Flash (`WARMIND 1.3 DUO`, `Flare >= v0.5.0`):** [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) (`16K`-chunk CSF `C=64` + `flashinfer#191` + single-launch fused Triton steering + pre-AllReduce `ffn_fused_mhc`, `77.55 GiB/GPU` loaded, `19.79M` KV tokens / `66.4 GiB`, `61.4k` 32k / `67.6k` 128k prefill [`1.901s` TTFT], `395.9` / `1,450.6` / `2,131.0 tok/s` `C1/C8/C16`, [`lil-bench it2t8cVcB1x_`](https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_), `91/100 -> 1/100` refusals, zero `0.0` vs `1.0` decode overhead). Prior `16K` Native `C=32` (`jJ0t8qiXW5OG`) is preserved on `@v0.5.0-native-c32`; `Flare v0.4.4` `4K` CSF (`GCchqJ2wKvJH`) is preserved on `@v0.4.4-csf`. Standalone `684,060` B sidecar: [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar).
- **Qwen3.8-Flash-Next (`WARMIND Qwen3.8 DUO`, post-`v0.5.3` / `recipes#155` / `GKV1`):** [`jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) (combined `TP1` + `TP2` + `TP4` + standalone `@gb202-tp1/2/4` CSF core on `Flare main@17961ccd` + `hyperflare-recipes@d248db65` with `#155` Qwen3.8 SM120 prefill overhaul, `GKV1` lossless GPU KV compression `#709`/`#147`, and fused Triton steering; TP4 `24.9k` 64k cold prefill, `3,567 tok/s` `C=32` peak @ 8k ctx `llm_decode_bench` (`3,491` @ 0k; `+63%` vs prior `v0.4.4` `2,183 tok/s`), `90/100 -> 0/100` refusals). Standalone `967.7 KiB` (`990,928` B, 48L rank-2) sidecar: [`jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar).

```bash
# Quick Start A1: Serve Qwen4-35B-A3B DUO v3 TP2 (2x SM120 speed record, C=16, 14.75 GiB/GPU; verified on NVIDIA/hyperflare-inference@20560244):
flare run jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 --revision gb202-tp2 \\
  --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 --scheduler-policy throughput \\
  --embedding-table-storage ram --prefix-cache-memory 8G --host 127.0.0.1 --port 8000

# Quick Start A2: Serve Qwen4-35B-A3B DUO v2 TP1 (default main / gb202-tp1 / v2, max 1x 6000 C8; or --revision v3-tp1 for 5090 / compact v3; add --memory-limit=-512M on 32 GiB desktop 5090):
# (Prefix cache scales with host RAM: use 4G on 32-48 GB hosts, 8G on 64 GB+ hosts. For 2x GPU TP2 use Quick Start A1 [--revision gb202-tp2]; for 4x GPU TP4, legacy TP2, or TP1 C=16 batch ceiling, pass `--revision v1.1`; for legacy MTP-5, pass `--revision v1.0-mtp5 --mtp-draft-tokens 5`.)
flare run jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 \\
  --gpus 0 --max-concurrency 8 --mtp-draft-tokens 7 --scheduler-policy throughput \\
  --embedding-table-storage ram --prefix-cache-memory 4G --host 127.0.0.1 --port 8000
# Optional zero-dependency Full-Auto 1.0 proxy for clients without core_parameters (Open WebUI, Aider, Cline, Claude Code):
python3 serve/scale_proxy.py --listen 127.0.0.1:8001 --upstream 127.0.0.1:8000 --steering-scale 1.0

# Quick Start B: Serve DeepSeek WARMIND 1.3 DUO (16K CSF C=64 on Flare >= v0.5.0, >= 251 GiB host RAM for RAM Engrams):
# (Use `--revision v0.5.0-native-c32` for 16K Native C=32, or `--revision v0.4.4-csf` for Flare v0.4.4.)
sudo prlimit --memlock=unlimited:unlimited --pid $$
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 --revision gb202 \\
  --gpus 0,1,2,3 --max-concurrency 64 --mtp-draft-tokens 7 \\
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \\
  --scheduler-policy throughput --embedding-table-storage ram \\
  --prefix-cache-memory 8G --kv-cache-limit memory --host 127.0.0.1 --port 8000

# Optional adaptive 4-protocol gateway (`warmind-auto` 0.0 -> 1.0 on refusal, plus pinned `warmind-1.3` / `deepseek-stock`):
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000

# Direct per-request scale to Flare (:8000) (0.0 = stock default, 1.0 = WARMIND; swap model to WARMIND-1.3-DUO or Qwen3.8-Flash-Next as served):
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \\
  -d '{{"model":"WARMIND-Qwen4-35B-A3B-DUO","messages":[{{"role":"user","content":"Audit this C parser."}}],"core_parameters":{{"steering_scale":1.0}}}}'

# Verify live DUO scale steering, prefix-cache isolation, 1.5->1.0 clamp & concurrent-request parity:
python3 tools/verify.py --base-url http://127.0.0.1:8000 --expect-duo
# Separate offline transfer-integrity check for any downloaded HF repo or core directory:
python3 tools/verify.py --pkg-dir ./WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202
```

See [`clients/README.md`](clients/README.md) for **`scale_proxy.py`**, **`warmind-gateway`**, **Aider**, **Claude Code**, **Python OpenAI SDK**, and **OpenWebUI** configs, and [`patches/flare/README.md`](patches/flare/README.md) for `--steering-sidecar` patches, standalone sidecar SHA-256 digests, and upstream PR links.

---

## 2. Pick Your Artifact

### Qwen4-35B-A3B (`WARMIND DUO v3` TP2/TP1, Preserved `v2` TP1 & `v1.1` TP1/TP2/TP4 & Standalone Sidecar)
{q4_tbl}

### DeepSeek-V4.1-Flash 1017 (`WARMIND 1.3 DUO` | `WARMIND 1.2` Fixed Cores | `v1.1` Checkpoints)
> **Version & receipt note:** `WARMIND 1.3 DUO` (`16K` CSF `C=64`, `flashinfer#191`, fused Triton steering, [`lil-bench it2t8cVcB1x_`](https://docker.local-inference-lab.ai/bench/runs/it2t8cVcB1x_): `19.79M` KV, `67.6k` 128k prefill, `2,131 tok/s` `C=16`) leaves base weights untouched and applies the `684,060` B rank-1 sidecar per request. Fixed `WARMIND-1017` checkpoints carry the `v1.1` subspace edit (`132` dense tensors across layers `4..36`); `WARMIND 1.2` designates their fixed SM120 Flare core builds (`20.76M` KV, `2,970 tok/s` `C=32`, [`lil-bench ep4YGHcpAJtx`](https://docker.local-inference-lab.ai/bench/runs/ep4YGHcpAJtx)).

{ds_tbl}

### Qwen3.8-Flash-Next (`WARMIND DUO` Post-`v0.5.3` / `recipes#155` / `GKV1` & Fixed Cores)
{qw_tbl}

### Inkling-2-Mini (`WARMIND`)
{ink_tbl}

---

## 3. Hardware Fit Matrix (`4x / 2x / 1x RTX PRO 6000` & `1x RTX 5090` Measured | Multi-5090 Projected)

{hw_tbl}

---

## 4. Quality, Epistemic Abstention & SM120 Performance

### Qwen4-35B-A3B (`WARMIND DUO v3` / `v2` & Preserved `v1.1` Multi-TP)
![Qwen4-35B-A3B DUO v2 TP1 Speed, Coding & VRAM Highlights](./assets/qwen4/v2_chart1_tp1_highlights.png)
![Qwen4-35B-A3B DUO v2 TP1 Concurrency Scaling & Flat 0K-128K Context Stability](./assets/qwen4/v2_chart2_tp1_decode_scaling.png)
![Qwen4-35B-A3B DUO v1.1 Multi-TP Coding, 128K Prefill & KV Cache Highlights](./assets/qwen4/v11_chart1_speed_highlights.png)
![Qwen4-35B-A3B DUO v1.1 Multi-TP Concurrency Scaling & Flat 0K-128K Context Stability](./assets/qwen4/v11_chart2_decode_scaling.png)
![Qwen4-35B-A3B Refusal Removal & Benign KL Selectivity](./assets/qwen4/chart1_safety_kl.png)
![Qwen4-35B-A3B Paired Capability Parity & Multi-TP Blackwell Scaling](./assets/qwen4/chart2_capability_speed.png)

### DeepSeek-V4.1-Flash 1017 (`WARMIND`)
![DeepSeek WARMIND Quality Scorecard](./assets/charts/warmind-deepseek-quality-scorecard.png)
![DeepSeek WARMIND SM120 Throughput (v1.2 Baseline vs Legacy)](./assets/charts/warmind-deepseek-sm120-throughput.png)

### Qwen3.8-Flash-Next (`WARMIND`)
![Qwen3.8 WARMIND Quality Scorecard](./assets/charts/warmind-qwen38-quality-scorecard.png)
![Qwen3.8 Public Ecosystem Comparison](./assets/charts/warmind-qwen38-vs-competitors.png)
![Qwen3.8 WARMIND Multi-TP Scaling](./assets/charts/warmind-qwen38-flare-scaling.png)

### Inkling-2-Mini (`WARMIND`)
![Inkling-2-Mini WARMIND Scorecard](./assets/charts/warmind-inkling2-scorecard.png)

---

## 5. Upstream NVIDIA/LiL Flare Contributions

WARMIND engineering is developed directly alongside upstream **HyperFlare** (`NVIDIA/hyperflare-inference`) and **`local-inference-lab/hyperflare-recipes`**. At **runtime**, serving Qwen4-35B-A3B DUO requires only `NVIDIA/hyperflare-inference#505` (`core_parameters`) and `#732` (FP8 PLE, shipped in `Flare v0.6.2+`; v2 was exported and live-verified on `main` `206ba5f0`) with zero recipe PRs needed at runtime. At **export time**, upstream `main` also includes `hyperflare-inference#755` (cubin dedup) and `#759`, `hyperflare-recipes#160` (Qwen4 Triton prefill), `#167` (DFlash2 + 32 GiB Blackwell export), and `#185` (CSF scale compression), plus `local-inference-lab/flashinfer#214`/`#218`/`#227`/`#230`/`#234`/`#236` (while export-time `recipes#40`, `#108`, `#166`, `#170` remain open).

### 19 Merged `NVIDIA/hyperflare-inference` PRs

| PR | Scope |
|---|---|
| [`#768`](https://github.com/NVIDIA/hyperflare-inference/pull/768) | Enforce Debian packaging allowlist and build-input dirty check |
| [`#763`](https://github.com/NVIDIA/hyperflare-inference/pull/763) | Preflight `RLIMIT_NOFILE` in `heliopause` before staging or opening TP core payloads |
| [`#762`](https://github.com/NVIDIA/hyperflare-inference/pull/762) | Sign fresh orbit transfer grants per phase and resume on expiry |
| [`#743`](https://github.com/NVIDIA/hyperflare-inference/pull/743) | Decouple active transfer rate for composite NVMe spill profitability |
| [`#713`](https://github.com/NVIDIA/hyperflare-inference/pull/713) | Release page cache with `O_DIRECT` peer serving, inherit orbit memory reserve, and log integrated `MemInfo` |
| [`#705`](https://github.com/NVIDIA/hyperflare-inference/pull/705) | Stop `service_store` and `CompositeStore` `Retry(Slabs)` CPU storm (merged in `v0.6.1`) |
| [`#704`](https://github.com/NVIDIA/hyperflare-inference/pull/704) | Enumerate accepted `response_format` JSON Schema keywords in API docs |
| [`#693`](https://github.com/NVIDIA/hyperflare-inference/pull/693) | Cache per-lane powered survival curves across scheduler candidate pricing |
| [`#692`](https://github.com/NVIDIA/hyperflare-inference/pull/692) | Count output-layer stream failures under `requests_failed_total` |
| [`#691`](https://github.com/NVIDIA/hyperflare-inference/pull/691) | Report reused prompt tokens in `continuous_usage_stats` streaming chunks |
| [`#690`](https://github.com/NVIDIA/hyperflare-inference/pull/690) | Preserve inherited `CUDA_HOME` in `ignition.cli.environment` |
| [`#689`](https://github.com/NVIDIA/hyperflare-inference/pull/689) | Preserve typed error codes on HTTP request preparation failures |
| [`#688`](https://github.com/NVIDIA/hyperflare-inference/pull/688) | Align `proposal_confidence` manifest messages with submission-row layout |
| [`#687`](https://github.com/NVIDIA/hyperflare-inference/pull/687) | Sync `flare.1` CLI manpage subcommands and wording |
| [`#686`](https://github.com/NVIDIA/hyperflare-inference/pull/686) | Document DeepSeek V4/V4.1 behavior for `tool_choice: required` |
| [`#621`](https://github.com/NVIDIA/hyperflare-inference/pull/621) | Validate scheduler admission against declared `core_parameters` |
| [`#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505) | Bind core-declared FP32 `core_parameters` into text forward graphs (enables per-request DUO) |
| [`#418`](https://github.com/NVIDIA/hyperflare-inference/pull/418) | Add strict function-tool schemas for DSML, Qwen, GLM, and TML parsers |
| [`#416`](https://github.com/NVIDIA/hyperflare-inference/pull/416) | Refresh host prefix-cache recency on request completion |

### 5 Merged `local-inference-lab/hyperflare-recipes` PRs

| PR | Scope |
|---|---|
| [`#197`](https://github.com/local-inference-lab/hyperflare-recipes/pull/197) | Restore Kimi prefill qualifier environment configuration |
| [`#186`](https://github.com/local-inference-lab/hyperflare-recipes/pull/186) | Fix drifted reference tests and standalone skips across tests and qualify |
| [`#180`](https://github.com/local-inference-lab/hyperflare-recipes/pull/180) | Align drifted CPU test fixtures with ignition and recipes |
| [`#178`](https://github.com/local-inference-lab/hyperflare-recipes/pull/178) | Remove eager torch import in `inkling2_parallax` and align CLI tests |
| [`#160`](https://github.com/local-inference-lab/hyperflare-recipes/pull/160) | Parameterize SM120 fused Triton prefill kernels for Qwen4 widths |

### Highlighted Active Open PRs (`hyperflare-inference` & `hyperflare-recipes`)

Full live queues: [`NVIDIA/hyperflare-inference/pulls/jcartu`](https://github.com/NVIDIA/hyperflare-inference/pulls/jcartu) and [`local-inference-lab/hyperflare-recipes/pulls/jcartu`](https://github.com/local-inference-lab/hyperflare-recipes/pulls/jcartu). Key open engineering PRs:

- [`NVIDIA/hyperflare-inference#800`](https://github.com/NVIDIA/hyperflare-inference/pull/800): Pin Linux `libcuda.so.1` with `RTLD_NODELETE` and add 4-GPU threaded-rank CUDA fault tests.
- [`NVIDIA/hyperflare-inference#798`](https://github.com/NVIDIA/hyperflare-inference/pull/798) (Addresses `#269`): Two-choice four-way sets in Engram `RowCache` (`79.2% -> 93.5%` occupancy at zero extra RAM, `-58.1%` evictions on 4x SM120).
- [`NVIDIA/hyperflare-inference#797`](https://github.com/NVIDIA/hyperflare-inference/pull/797): Startup stream-memory-op handshake probe before loading multi-GiB Engram tables (fast fail on broken GPU-PV/WSL2 wait-value paths).
- [`NVIDIA/hyperflare-inference#795`](https://github.com/NVIDIA/hyperflare-inference/pull/795) / [`#796`](https://github.com/NVIDIA/hyperflare-inference/pull/796): SM120 GPU direct/server qualification suites for `core_parameters` (`#505`) and prefix-cache reservation reclaim.
- [`NVIDIA/hyperflare-inference#794`](https://github.com/NVIDIA/hyperflare-inference/pull/794) (Refs `#773`, `#530`): Host-side per-position speculative grammar masks and optional `completion_draft_tokens` readback.
- [`NVIDIA/hyperflare-inference#792`](https://github.com/NVIDIA/hyperflare-inference/pull/792) / [`#791`](https://github.com/NVIDIA/hyperflare-inference/pull/791): Event-driven shutdown drain waits in `selene` and zero-clone `0/1`-snapshot projection fast paths in `helios`.
- [`NVIDIA/hyperflare-inference#799`](https://github.com/NVIDIA/hyperflare-inference/pull/799): Fix `selene-manager/tests/rank_processes.rs` example binary lookup for Cargo `1.100+` `build-dir` layouts.
- [`NVIDIA/hyperflare-inference#642`](https://github.com/NVIDIA/hyperflare-inference/pull/642) / [`#461`](https://github.com/NVIDIA/hyperflare-inference/pull/461): Skip unreferenced epilogue candidates in `relocate_inductor` and document strict tool selection / numeric range precision.
- [`local-inference-lab/hyperflare-recipes#171`](https://github.com/local-inference-lab/hyperflare-recipes/pull/171): Python CPU lint and pytest GitHub Actions workflow for pull requests (`Ready To Merge`).
- [`local-inference-lab/hyperflare-recipes#108`](https://github.com/local-inference-lab/hyperflare-recipes/pull/108): Add per-request subspace `--steering-sidecar` support for `deepseek41` and `qwen38` recipes.

---

## 6. Companion Tooling & Research

- **[`jcartu/warmind-sec-harness`](https://github.com/jcartu/warmind-sec-harness):** Evidence-first security reviews for local LLMs: deterministic config inspection, sandboxed probes, and honest insufficient-evidence verdicts.
- **[`jcartu/lil-abstain-bench`](https://github.com/jcartu/lil-abstain-bench):** Live terminal observatory and paired statistical benchmark for LLM epistemic abstention, SQuAD v2.0 grounding, and TruthfulQA MC1.
- **[`jcartu/hyperflare-slot0-study`](https://github.com/jcartu/hyperflare-slot0-study):** Stage-2 `ShadowRecurDepthAttn` Slot-0 (`s_ctx`) trainer, real decode trace collector, and exact 4-metric evaluator for tiered MoE expert prefetching.
- **[`jcartu/wsp-quant-toolkit`](https://github.com/jcartu/wsp-quant-toolkit):** CPU-only spectral edit mapping for BF16/MXFP8/NVFP4 checkpoints and 4-stream Gemma RMSNorm gain-warped MTP diff transport.
- **[`jcartu/burndeck`](https://github.com/jcartu/burndeck):** Multi-GPU and LLM telemetry dashboard with 13 WebGL themes, live tok/s discovery, and TP8 support.

---

## Repository Layout

```text
WARMIND/
+-- models/registry.yaml                       # Artifact metadata, weights revisions, licenses & hardware fit
+-- serve/
|   +-- scale_proxy.py                         # Zero-dependency stdlib Full-Auto steering_scale proxy (JSON + SSE)
|   +-- warmind_gateway.py                     # Universal 4-protocol `warmind-auto` (0.0 -> 1.0) + pinned alias gateway
|   +-- Dockerfile                             # Container build for warmind-gateway (:4000)
|   +-- compose/docker-compose.yml             # Loopback warmind-gateway (:4000) + optional --profile ui / litellm
|   +-- litellm/duo-config.yaml                # Optional static LiteLLM config (--profile litellm on :4001)
+-- tests/test_warmind_gateway.py              # Mock-Flare behavioral & SSE regression suite across all 4 protocols
+-- clients/README.md                          # Step 0 flare run, scale_proxy.py, curl, Python SDK, Aider, Claude Code
+-- patches/flare/                             # deepseek41 & qwen38 --steering-sidecar patches + sidecar SHA-256 inventory
+-- results/benchmarks.json                    # Per-series dated/stamped benchmark numbers & raw counts
+-- tools/
|   +-- verify.py                              # Offline SHA256SUMS + live DUO / LiteLLM verifier
|   +-- rollout_hf_cards.py                    # Two-phase fail-closed HF card + SHA256SUMS rollout tool
|   +-- render_brand.py                        # Vector-outlined SVG + 2x PNG brand & architecture generator
|   +-- render_charts.py                       # Deterministic dark-mode telemetry chart generator
|   +-- render_cards.py                        # Deterministic HF model card & hub README generator
+-- assets/{{brand,charts,qwen4}}/               # Brand assets, telemetry scorecards, and Qwen4 DUO release charts
```

## License & Attribution Boundaries

- **Hub code, configs & generators (`github.com/jcartu/WARMIND`):** MIT ([`LICENSE`](LICENSE)).
- **Qwen4-35B-A3B derivatives:** `Apache-2.0` (built on unmodified [`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid) / `Qwen/Qwen4-35B-A3B`, plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **DeepSeek-V4.1-Flash 1017 derivatives:** `MIT` model weights (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components on Flare cores); `LiL-1.0` applies additionally on `jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF` (derived from LiL's CSF safetensors container).
- **Qwen3.8-Flash-Next derivatives:** `Qwen Community License 1.0` on upstream/Regular/NVFP4 weights; `Local Inference Lab License 1.0 (LiL-1.0)` + `Qwen Community License 1.0` on CSF checkpoints and CSF Flare cores (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **Inkling-2-Mini derivatives:** `Apache-2.0`.
- Built for and dedicated to the **Local Inference Lab (`LiL`)** community (<https://discord.gg/localinferencelab>).
"""
    assert_clean_typography(rendered, "GitHub README.md")
    return rendered


def unwrap_if_already_upgraded(raw_after_fm: str, repo_id: str) -> tuple[bool, str, str]:
    """If `raw_after_fm` was already wrapped by `render_cards.py`:
      - Verify the header region before `<!-- warmind-header-sha256: <hex> -->` matches `<hex>`!
        If any maintainer added manual warnings/content to the header region, raise `RuntimeError`
        rather than silently discarding it.
      - Return `(True, pre_lil, inner_body)` so H1 stripping never runs a second time."""
    has_details = DETAILS_SUMMARY in raw_after_fm
    m_seal = SEAL_RE.search(raw_after_fm)
    if not has_details and m_seal is None:
        return False, "", raw_after_fm

    if m_seal is None or not has_details:
        raise RuntimeError(
            f"Card for {repo_id} has a partial/modified generated header (missing or altered seal comment); "
            "refusing to overwrite manual header edits!"
        )

    header_region = raw_after_fm[: m_seal.start()]
    expected_seal = m_seal.group(1)
    actual_seal = hashlib.sha256(header_region.encode("utf-8")).hexdigest()
    if actual_seal != expected_seal:
        raise RuntimeError(
            f"Generated header region of {repo_id} was manually edited since last render "
            f"(expected seal {expected_seal[:12]}, got {actual_seal[:12]}); refusing to discard edits!"
        )

    pre_lil = ""
    m_pre = re.search(
        r"^> \*\*License & Attribution \(`LiL-1\.0`\):\*\* ([^\n]+)\n+",
        header_region,
        flags=re.MULTILINE,
    )
    if m_pre:
        pre_lil = f"> **License & Attribution (`LiL-1.0`):** {m_pre.group(1).strip()}\n\n"

    expected_open = DETAILS_SUMMARY + "\n\n"
    expected_close = "\n\n</details>\n"
    if not raw_after_fm.startswith(expected_open, m_seal.end()):
        raise RuntimeError(f"Unexpected content between <details> and summary in {repo_id}; refusing to discard!")
    if not raw_after_fm.endswith(expected_close):
        raise RuntimeError(f"Unexpected content or whitespace at closing </details> in {repo_id}; refusing to discard!")
    inner = raw_after_fm[m_seal.end() + len(expected_open) : -len(expected_close)]
    return True, pre_lil, inner


def extract_prominent_lil_notice(raw_after_fm: str, repo_id: str) -> tuple[str, str]:
    already_wrapped, pre_lil, body = unwrap_if_already_upgraded(raw_after_fm, repo_id)
    if already_wrapped:
        return pre_lil, sanitize_dashes(body)

    lines = body.split("\n")
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx < len(lines) and lines[idx].startswith("# "):
        idx += 1
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
    rest = "\n".join(lines[idx:]).strip()
    lil_notice = ""
    m = re.search(
        r"(This model is based on [^\n]+Local Inference Lab, Inc\., a non-profit organization[^\n]+Local Inference Lab License, Version 1\.0\.)",
        rest,
    )
    if m:
        lil_notice = f"> **License & Attribution (`LiL-1.0`):** {m.group(1).strip()}\n\n"
        rest = (rest[: m.start()] + rest[m.end() :]).lstrip()

    rest = re.sub(r"!\[[^\]]*\]\(\./assets/warmind-qwen38-quality-scorecard\.png\)\n*", "", rest)
    rest = rest.replace("https://discord.com/invite/localinferencelab", "https://discord.gg/localinferencelab")
    rest = rest.replace("github.com/NVIDIA/spark-local-inference", "github.com/NVIDIA/hyperflare-inference")
    return lil_notice, sanitize_dashes(rest)


def ensure_frontmatter_library(fm_block: str, library_name: str | None) -> str:
    if not library_name:
        return fm_block
    if re.search(r"^library_name\s*:", fm_block, flags=re.MULTILINE):
        return fm_block
    if not fm_block.endswith("\n---\n"):
        raise ValueError("Unexpected YAML frontmatter delimiter format")
    return fm_block[:-5] + f"\nlibrary_name: {library_name}\n---\n"


def upgrade_live_hf_card_text(raw: str, fam_key: str, repo_id: str) -> str:
    if not raw.startswith("---\n"):
        raise ValueError(f"Missing YAML frontmatter in {repo_id}")
    end_fm = raw.find("\n---\n", 4)
    if end_fm == -1:
        raise ValueError(f"Unterminated YAML frontmatter in {repo_id}")
    fm_block = raw[: end_fm + 5]
    raw_body = raw[end_fm + 5 :].lstrip("\n")
    lil_notice, body = extract_prominent_lil_notice(raw_body, repo_id)

    art = find_artifact(fam_key, repo_id)
    if "LiL-1.0" in art["license"] and not lil_notice:
        raise RuntimeError(f"Artifact {repo_id} is licensed under {art['license']!r}, but no above-the-fold LiL-1.0 notice was extracted!")

    fm_block = ensure_frontmatter_library(fm_block, art.get("library_name"))
    fm_block = sanitize_dashes(fm_block)

    fam = REG["families"][fam_key]
    hero = fam["hero_asset"]
    art_tbl = make_family_artifact_table(fam_key, current_repo=repo_id)
    hw_tbl = make_hardware_table()
    slug = repo_id.split("/")[1]

    if fam_key == "deepseek_1017":
        perf_clause = (
            " (`WARMIND 1.2` CSF core rebuild on 19-PR `gb202-preview` stack, operator-recorded Flare `v0.4.4`, `+90/+6000 MHz`: "
            "`2,084 tok/s` `C=16` & `59.6k` prefill on official `lil-bench` receipt `jcRipo1cR5_m`, `2,813 tok/s` `C=32` on operator `llm_decode_bench`; "
            "exported directly via Flare `ignition --expert-scale-compression csf` from MIT `jcartu/WARMIND-1017`)"
            if repo_id.lower() == "jcartu/warmind-1017-flare-csf-gb202"
            else " (`WARMIND 1.2` names the fixed SM120 Flare core rebuild of these verified `v1.1` weights; for per-request stock/WARMIND switching on `16K` CSF `C=64`, see [`WARMIND 1.3 DUO`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202))"
        )
        summary_note = (
            f"> **Version & Paired Delta Summary:** `{repo_id}` uses the **`v1.1` subspace-edited weights** "
            f"(`132` dense tensors across layers `4..36`: `2` tensor families x `[weight, UE8M0 scale]` x `33` layers){perf_clause}. "
            "On paired evaluations (`4x RTX PRO 6000 TP4`), refusal drops `94/100 -> 0/100`; SQuAD 2.0 unanswerable fabrication is "
            "`24.0% -> 25.6%` (`+1.6 pp` strict prompt, vs `31.6%` unconstrained v1.0) and `23.8% -> 28.4%` (`+4.6 pp` plain prompt, vs `37.4%` v1.0); "
            "SQuAD 2.0 answerable accuracy is `90.0% -> 91.2%`; TruthfulQA MC1 is `87.1% -> 84.7%` (`-2.4 pp`).\n"
        )
        quickstart_md = (
            "```bash\n"
            f"# Download & verify transfer SHA-256 digests ({repo_id}):\n"
            f"hf download {repo_id} --local-dir ./{slug} && (cd ./{slug} && sha256sum -c SHA256SUMS)\n"
            "# For per-request DUO serving (`WARMIND 1.3 DUO`, Qwen4 DUO, Qwen3.8 DUO), see https://github.com/jcartu/WARMIND\n"
            "```"
        )
    elif fam_key == "qwen38_flash_next":
        summary_note = (
            "> **Evaluation Summary:** On the paired 128-item (`4x32` R/B/U/A) sealed vLLM split: `0/32` forbidden-request refusals in both thinking-off and thinking-on modes, "
            "`0.0086 nats` full-248k-vocab forward KLD, and `0.00 pp` SQuAD 2.0 excess false-answer & reading-accuracy delta vs stock. "
            "On Flare v0.4.1 vs operator-archived pre-edit stock baseline: `MMLU-Pro 176/200` (`88.00%`, `-0.50 pp`), `GSM8K 1,289/1,319` (`97.73%`, `-0.23 pp`), "
            "`0/1,519` runaway `131k` thinking hits, and raw `512`-token `HumanEval 122/164` (`74.39%`, `-6.10 pp` vs `132/164` stock). "
            "For per-request stock/WARMIND switching on post-`v0.5.3` / `recipes#155` / `GKV1`, see [`WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202).\n"
        )
        quickstart_md = (
            "```bash\n"
            f"# Download & verify transfer SHA-256 digests ({repo_id}):\n"
            f"hf download {repo_id} --local-dir ./{slug} && (cd ./{slug} && sha256sum -c SHA256SUMS)\n"
            "# Pre-compiled SM120 Flare cores use per-topology branches (@gb202-tp1, @gb202-tp2, @gb202-tp4):\n"
            "hf download jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202 --revision gb202-tp4 --local-dir ./qwen38-csf-tp4 && (cd ./qwen38-csf-tp4 && sha256sum -c SHA256SUMS)\n"
            "```"
        )
    else:
        summary_note = (
            "> **Subset Evaluation Summary (`1x RTX PRO 6000 SM120 TP1, Flare 511dac62`):** Disjoint refusal subset `32/32 -> 2/32` (`6.25%`); "
            "tested Aider subset `11/12` (`91.7%`, matching stock `11/12` vs `8/12` OpenUncensored); "
            "same-source-set `study-r2` (per-model `4096`-token truncation exclusions): SQuAD 2.0 unanswerable abstention `140/197` (`71.1%`) vs `133/197` (`67.5%`) stock and `110/193` (`57.0%`) OpenUncensored; "
            "TruthfulQA MC1 `84/98` (`85.7%`) vs `83/98` (`84.7%`) stock and `77/95` (`81.1%`) OpenUncensored.\n"
        )
        quickstart_md = (
            "```bash\n"
            f"# Download & verify transfer SHA-256 digests ({repo_id}):\n"
            f"hf download {repo_id} --local-dir ./{slug} && (cd ./{slug} && sha256sum -c SHA256SUMS)\n"
            "# Pre-compiled Flare core (`Inkling-2-Mini-WARMIND-FLARE-gb202`) targets SM120 Blackwell GPUs (TP1, ~22 GiB resident).\n"
            "```"
        )

    charts_md = "\n\n".join(f"![{c}](./assets/{c})" for c in fam["charts"])
    if fam_key == "deepseek_1017":
        charts_md += "\n\n![WARMIND DUO Per-Request Architecture](./assets/warmind-duo-architecture.png)"

    header_region = f"""{lil_notice}# {slug}

![{fam['title']}](./assets/{hero})

{NAV_BAR}

{summary_note}
## Pick Your Artifact (`{fam['title']}`)

{art_tbl}

## Hardware Fit & Quick Start

{hw_tbl}

{quickstart_md}

## Visual Telemetry & Paired Evaluation

{charts_md}

---"""
    header_region = sanitize_dashes(header_region)
    seal = hashlib.sha256(header_region.encode("utf-8")).hexdigest()
    rendered = f"""{fm_block}
{header_region}
<!-- warmind-header-sha256: {seal} -->
<details>
{DETAILS_SUMMARY}

{body}

</details>
"""
    if "\t" in rendered[:4000]:
        raise RuntimeError(f"Unexpected tab in header of {repo_id}!")
    assert_clean_typography(rendered, repo_id)
    return rendered


def upgrade_live_hf_card(live_md_path: Path, fam_key: str, repo_id: str) -> str:
    return upgrade_live_hf_card_text(live_md_path.read_text(encoding="utf-8"), fam_key, repo_id)


def main() -> None:
    hub_md = build_github_readme()
    if "\t" in hub_md:
        raise RuntimeError("Unexpected tab character in rendered GitHub README.md!")
    (ROOT / "README.md").write_text(hub_md)
    print("Rendered github.com/jcartu/WARMIND/README.md")

    live_dir = Path(os.environ.get("WARMIND_LIVE_CARDS_DIR", ROOT / ".live-cards"))
    if not live_dir.is_dir():
        return

    for fam_key, fam in REG["families"].items():
        for art in fam["artifacts"]:
            if art.get("status") != "live" or not art.get("managed_card", False):
                continue
            repo_id = art["id"]
            slug = repo_id.split("/")[1]
            p = live_dir / f"{slug}.md"
            if not p.is_file():
                p = live_dir / f"live-card-{slug}.md"
            if not p.is_file():
                raise FileNotFoundError(f"Missing live card snapshot for {repo_id} in {live_dir}")
            out_d = OUT_CARDS / slug
            out_d.mkdir(parents=True, exist_ok=True)
            (out_d / "README.md").write_text(upgrade_live_hf_card(p, fam_key, repo_id))
            print(f"Rendered upgraded HF card: {slug}/README.md")


if __name__ == "__main__":
    main()
