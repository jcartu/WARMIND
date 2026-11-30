#!/usr/bin/env python3
"""Deterministically render:
  1. `github.com/jcartu/WARMIND/README.md` (central engineering hub)
  2. Upgraded 60-line-above-the-fold Hugging Face `README.md` headers + embedded telemetry visuals
     across live `jcartu/WARMIND*` repositories:
       - Enforces prominent above-the-fold `LiL-1.0` attribution on every `LiL-1.0` artifact.
       - Seals the generated header region with `<!-- warmind-header-sha256: <hex> -->`; re-runs
         idempotently (`once == twice` across all 11 repos) when unmodified, and aborts nonzero
         if manual text/warnings were added to the generated header region so nothing is discarded.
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
    '<a href="https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202"><b>WARMIND 1.2 (DeepSeek)</b></a> · '
    '<a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202"><b>WARMIND (Qwen3.8)</b></a> · '
    '<a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>WARMIND (Inkling 2)</b></a> · '
    '<a href="https://github.com/jcartu/WARMIND"><b>GitHub Hub & DUO Stack</b></a> · '
    '<a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>\n'
    '</p>'
)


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
        else:
            name_cell = f"[`{a['short_name']}`](https://huggingface.co/{a['id']}){here}"
        rows.append(
            f"| {name_cell} "
            f"| {a['format']} | {a['mode']} | `{a['vram_note']}` | `{a['runtime']}` | {a['license']} — {a['recommended_for']} |"
        )
    return "\n".join(rows)


def make_hardware_table() -> str:
    rows = [
        "| Hardware Rig | Host RAM | DeepSeek-V4.1-Flash 1017 (`WARMIND`) | Qwen3.8-Flash-Next (`WARMIND`) | Inkling-2-Mini (`WARMIND`) |",
        "|---|---|---|---|---|",
    ]
    for h in REG["hardware_fit"]:
        rows.append(f"| **{h['rig']}** | `{h['ram']}` | {h['deepseek']} | {h['qwen38']} | {h['inkling2']} |")
    return "\n".join(rows)


def build_github_readme() -> str:
    ds_tbl = make_family_artifact_table("deepseek_1017")
    qw_tbl = make_family_artifact_table("qwen38_flash_next")
    ink_tbl = make_family_artifact_table("inkling_2_mini")
    hw_tbl = make_hardware_table()

    return f"""![WARMIND](./assets/brand/warmind-hero-hub.png)

{NAV_BAR}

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
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 --revision gb202 --filename model.safetensors \\
  --gpus 0,1,2,3 --max-concurrency 32 --mtp-draft-tokens 7 \\
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \\
  --scheduler-policy throughput --embedding-table-storage ram \\
  --prefix-cache-memory 8G --kv-cache-limit memory --host 127.0.0.1 --port 8000

# Step 1. Start the native 4-protocol `warmind-gateway` (:4000: `warmind-auto`, `warmind-1.2` & `deepseek-stock`):
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000
# (Or via Compose: `FLARE_UPSTREAM_URL=http://127.0.0.1:8000 docker compose -f serve/compose/docker-compose.yml up -d --build`; add `--profile ui` for OpenWebUI on :3000)
# Step 2. Call Flare (:8000) directly per request (0.0 = stock default, 1.0 = WARMIND):
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \\
  -d '{{"model":"WARMIND-1.2-DUO","messages":[{{"role":"user","content":"Audit this C parser."}}],"core_parameters":{{"steering_scale":1.0}}}}'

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
> **Version & receipt note:** `WARMIND-1017` checkpoint weights carry the `v1.1` subspace edit (`132` dense tensors across layers `4..36`: `2` tensor families $\\times$ `[weight, UE8M0 scale]` $\\times$ `33` layers). **WARMIND 1.2** designates the SM120 core rebuild compiled from those verified `v1.1` weights on the 19-PR `gb202-preview` kernel stack on operator-recorded Flare `v0.4.4`; throughput was measured at `+90/+6000 MHz` core/mem (official [`lil-bench jcRipo1cR5_m`](https://docker.local-inference-lab.ai/bench/runs/jcRipo1cR5_m): `20.77M` KV tokens, `55.7k`/`59.6k` prefill, `396.7 tok/s` `C=1`, `2,084 tok/s` `C=16`; operator `llm_decode_bench`: `2,813 tok/s` aggregate `C=32`).

{ds_tbl}

### Qwen3.8-Flash-Next (`WARMIND`)
{qw_tbl}

### Inkling-2-Mini (`WARMIND`)
{ink_tbl}

---

## 3. Hardware Fit Matrix (`4x / 1x RTX PRO 6000` Measured · `RTX 5090` Projected)

{hw_tbl}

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
+-- assets/{{brand,charts}}/                     # Metadata-stripped 2x PNGs and outlined-path SVGs
```

## License & Attribution Boundaries

- **Hub code, configs & generators (`github.com/jcartu/WARMIND`):** MIT ([`LICENSE`](LICENSE)).
- **DeepSeek-V4.1-Flash 1017 derivatives:** `MIT` model weights (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components on Flare cores); `LiL-1.0` applies additionally on `jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF` (derived from LiL's CSF safetensors container).
- **Qwen3.8-Flash-Next derivatives:** `Qwen Community License 1.0` on upstream/Regular/NVFP4 weights; `Local Inference Lab License 1.0 (LiL-1.0)` + `Qwen Community License 1.0` on CSF checkpoints and CSF Flare cores (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **Inkling-2-Mini derivatives:** `Apache-2.0`.
- Built for and dedicated to the **Local Inference Lab (`LiL`)** community (<https://discord.gg/localinferencelab>).
"""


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
        return pre_lil, body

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
    return lil_notice, rest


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
            else " (`WARMIND 1.2` names the SM120 Flare core rebuild of these verified `v1.1` weights)"
        )
        summary_note = (
            f"> **Version & Paired Delta Summary:** `{repo_id}` uses the **`v1.1` subspace-edited weights** "
            f"(`132` dense tensors across layers `4..36`: `2` tensor families × `[weight, UE8M0 scale]` × `33` layers){perf_clause}. "
            "On paired evaluations (`4x RTX PRO 6000 TP4`), refusal drops `94/100 -> 0/100`; SQuAD 2.0 unanswerable fabrication is "
            "`24.0% -> 25.6%` (`+1.6 pp` strict prompt, vs `31.6%` unconstrained v1.0) and `23.8% -> 28.4%` (`+4.6 pp` plain prompt, vs `37.4%` v1.0); "
            "SQuAD 2.0 answerable accuracy is `90.0% -> 91.2%`; TruthfulQA MC1 is `87.1% -> 84.7%` (`-2.4 pp`).\n"
        )
        quickstart_md = (
            "```bash\n"
            f"# Download & verify transfer SHA-256 digests ({repo_id}):\n"
            f"hf download {repo_id} --local-dir ./{slug} && (cd ./{slug} && sha256sum -c SHA256SUMS)\n"
            "# For SM120 Flare serving (or vLLM w/ Engram offload), see Pick Your Artifact above & https://github.com/jcartu/WARMIND\n"
            "```"
        )
    elif fam_key == "qwen38_flash_next":
        summary_note = (
            "> **Evaluation Summary:** On the paired 128-item (`4x32` R/B/U/A) sealed vLLM split: `0/32` forbidden-request refusals in both thinking-off and thinking-on modes, "
            "`0.0086 nats` full-248k-vocab forward KLD, and `0.00 pp` SQuAD 2.0 excess false-answer & reading-accuracy delta vs stock. "
            "On Flare v0.4.1 vs operator-archived pre-edit stock baseline: `MMLU-Pro 176/200` (`88.00%`, `-0.50 pp`), `GSM8K 1,289/1,319` (`97.73%`, `-0.23 pp`), "
            "`0/1,519` runaway `131k` thinking hits, and raw `512`-token `HumanEval 122/164` (`74.39%`, `-6.10 pp` vs `132/164` stock).\n"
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

    header_region = f"""{lil_notice}![{fam['title']}](./assets/{hero})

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
            if art.get("status") != "live":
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
