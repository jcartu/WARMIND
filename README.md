# The Vanguard Project

<p align="center"><img src="./assets/vanguard_1214_lossless/hero_vanguard_1214_lossless.png" alt="The Vanguard Project: Forged at The Black Armory" width="100%"></p>

> **The Vanguard Project, by jcartu.** Forged at The Black Armory. Gen 1 shipped as WARMIND ([Gen-1 Archive](./docs/WARMIND_ARCHIVE.md) | [Signed Lineage Proof](./verification/LINEAGE.txt)).

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/the-vanguard-project-6b3824308082fd1b6506a11a"><b>The Vanguard Project (HF Collection)</b></a> |
  <a href="https://huggingface.co/collections/jcartu/warmind-gen-1-archive-6b382431f4035d1666af2d50"><b>WARMIND: Gen-1 Archive (HF)</b></a> |
  <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

<p align="center">
  <a href="#choose-by-hardware">Hardware Picker</a> |
  <a href="#forged-in-the-black-armory">Black Armory</a> |
  <a href="#flagship-releases">Gen-2 Flagships</a> |
  <a href="#quick-start">Quick Start</a> |
  <a href="#upstream-contributions">316 Upstream PRs</a> |
  <a href="#cryptographic-provenance">Lineage &amp; Signing</a> |
  <a href="./docs/WARMIND_ARCHIVE.md">Gen-1 WARMIND Archive</a> |
  <a href="./SECURITY.md">Security</a> |
  <a href="./METHODOLOGY.md">Methodology</a>
</p>

The Vanguard Project is a collection of production-signed HyperFlare SM120 Blackwell inference cores, per-request 4-tier runtime steering ladders (`Stock 0-ULP` / `Blue` / `Red` / `Black`), Ed25519-signed demoscene `nfo/` build plates, low-overhead local HTTP/SSE gateways, and reproducible silicon benchmarks built for the Local Inference Lab community. Every Vanguard core loads once and switches runtime modes per request via `core_parameters` with zero model reload, zero extra VRAM, and verified `0.000000` Stock parity.

Looking for Gen-1 `WARMIND-*` releases (`GB300`, `RTX 5090`, `DGX Spark`, `Mac Studio 512 GB`, `Mistral 5 NemoChonk`, `GLM-5.4 DUO v4.0`, `Qwen3.8`, `Diffusion`, or `v3.5` SWE-bench receipts)? Every legacy repository remains hosted permanently in place on Hugging Face and documented in full in [**`docs/WARMIND_ARCHIVE.md`**](./docs/WARMIND_ARCHIVE.md) (pinned at git tag `warmind-gen1`).

---

<a id="choose-by-hardware"></a>
## Choose Your Vanguard Core by Hardware

| Your Rig | Recommended Gen-2 Vanguard Core | Capacity & Measured Speed | Why Pick It |
| --- | --- | --- | --- |
| **4x 96 GB RTX PRO 6000** (`SM120`, `TP=4`) | [**`Vanguard-1214-Lossless-FLARE-gb202`**](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202) | `23.04M` pure-VRAM KV (`23,039,488` tok), `77.6K` / `81.9K` prefill (`0.422s` / `1.601s`), `431.0` C=1 / `2,172.6` C=16, `11/11` Tetris C1 all 4 tiers (`813-858` mean / `1,105` SSE est. pk) | Lossless `DeepSeek-V4.1-Flash-1214` (`480.05 GiB`, `MIT`), live 4-tier ladder (`Stock 0-ULP` / `Blue` / `Red` / `Black`), `0.000000` drift, `88.44 +/- 0.77%` Blue vs `87.85 +/- 1.03%` Stock (`3x 225` Aider), `48/48` Vision, signed `nfo/` ([`YI154Honrdag`](https://docker.local-inference-lab.ai/bench/runs/YI154Honrdag)) |
| **2x 96 GB RTX PRO 6000** (`SM120`, `TP=2`) | [**`Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202`**](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202) *(v1.1 maintenance refresh in progress)* | `8.21M` pure-VRAM KV (`8,213,760` headless; `5.91M` GUI), `34.6K` / `34.4K` prefill (`0.947s` / `3.813s`), `299.6` C=1 / `1,086.7` C=8 / `1,587.5` C=16 / `2,135.2` C=32, `11/11` Tetris C1 all 4 tiers (`556-572` mean / `761` SSE est. pk) | Dual-GPU `2.54 bpw` `BVT v4.1 HYB-E4M3` QAD v2.2 (`372.27 GiB`, `MIT`, Festr weights + `40/40` persistent MK) + `Vanguard Trio v2` (`0.001694` Black KLD, `100%` OOD-15 Top-1, Aider 225 `86.22%` Stock / `86.67%` Blue / `85.33%` Red / `86.22%` Black [`47.11%` PR1], `1/100` Refusal-100, `24/24` Cyber, `4/4` Vision), signed `nfo/` ([`8UY6CdK78Xxj`](https://flare.local-inference-lab.ai/bench/runs/8UY6CdK78Xxj) OC / [`WS5ozglRrSIa`](https://flare.local-inference-lab.ai/bench/runs/WS5ozglRrSIa) stock) |
| **1x 96 GB RTX PRO 6000** (`SM120`, Daily Driver) | [**`Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202`**](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202) | `11.08M` pure-VRAM FP8 KV (`22.14 GiB`, `5.6s` boot), `2,424` / `2,139` prefill, `96.3` C=1 / `524.8` C=8 / `793.0` C=16, `11/11` Tetris C1 (`196-200` mean / `290` pk) | First native Flare `HYB-E4M3` SM120 core (Eidonix `4.00 bpw` weights) + `Vanguard Blue/Red` (`150/150` PASS, `20/20` red-line intact, `24/24` Cyber, `1M` ctx + 50L Vision + `DFlash-2`) ([`fc_0Hq1sR1h6`](https://docker.local-inference-lab.ai/bench/runs/fc_0Hq1sR1h6)) |
| **1x 96 GB RTX PRO 6000** (`SM120`, Max Fidelity) | [**`Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202`**](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202) | `10.41M` pure-VRAM FP8 KV (`26.54 GiB`, `5.6s` boot), `1,274` / `1,197` prefill, `42.8` C=1 / `285.3` C=8 / `485.3` C=16, `11/11` Tetris C1 (`108-112` mean / `167` pk) | Dual-plane `5.50 bpw` max-fidelity companion (`0.002987` Blue / `0.003257` Red `OOD-15` KLD, `98.4%-99.1%` Top-1, `150/150` PASS, `20/20` red-line intact) ([`hNjvmj1R6a3u`](https://docker.local-inference-lab.ai/bench/runs/hNjvmj1R6a3u)) |

Speeds are measured `tok/s`. `C=N` is the number of concurrent streams. For Gen-1 hardware targets (`1x GB300`, `2x/1x RTX 5090`, `4x DGX Spark`, `Mac Studio 512 GB`, `Mistral 5`, `GLM-5.4 DUO v4.0`), see [`docs/WARMIND_ARCHIVE.md`](./docs/WARMIND_ARCHIVE.md).

---

<a id="forged-in-the-black-armory"></a>
## Forged in the Black Armory

> **Forged in the Black Armory:** Black Armory is where we play with new ideas I hope you'll test and give feedback on.

### 4-Tier Live Runtime `Vanguard` Ladder (`steering_scale` + `steering_profile`)

- **What it is:** Four selectable modes living inside one loaded model, switched per request through `core_parameters` with zero reload and zero extra VRAM.
- **What it actually does:** `Stock (0.0)` gives untouched bit-identical baseline output (`0-ULP` bypass, `0.000000` cross-profile prefix cache drift). `Vanguard Blue (1.0, 0.0)` applies zero refusal-direction steering and focuses on steady daily coding and reasoning. `Vanguard Red (1.0, 1.0)` scopes probe-gated steering strictly to authorized cybersecurity, vulnerability analysis, and defensive code audits. `Vanguard Black (1.0, 2.0)` activates opt-in full Vanguard steering (upgraded in Drop #2 to `Trio v2` decoder-only `L20..L36`, cutting Black `OOD-15` KL drift `4.6x` down to `0.001694`).
- **Killer use case:** Run one resident server for an entire engineering team or local workstation, selecting the exact tier per request without loading multiple multi-hundred-gigabyte copies into VRAM.

### Signed Demoscene `nfo/` Build Plates (`VANGUARD.nfo`, `SAUCE00`, & Ed25519 Verification)

- **What it is:** An engraved, deterministic 78-column technical build plate shipped inside `nfo/` on Vanguard flagship repos, in both UTF-8 (`VANGUARD.nfo`) and authentic DOS/CP437 (`VANGUARD.cp437.nfo` with binary `SAUCE00` + `COMNT` metadata and `45x10` `FILE_ID.DIZ`), paired with `SHA256SUMS`, a detached OpenSSH Ed25519 signature (`SHA256SUMS.sig` + `allowed_signers`), and a dark-mode terminal PNG (`VANGUARD_NFO_PLATE.png`).
- **What it actually does:** Pulls every reported metric strictly from immutable JSON verification receipts, binds full 64-hex core and receipt digests, and lets anyone verify the bundle offline in one command (`cd nfo && sha256sum -c SHA256SUMS && ssh-keygen -Y verify -f allowed_signers -I jcartu -n vanguard-release -s SHA256SUMS.sig < SHA256SUMS`).
- **Killer use case:** Instant, cryptographically verifiable provenance, intelligence receipts, and side-by-side fixed-axis telemetry directly inside every downloaded model folder.

---

<a id="flagship-releases"></a>
## Gen-2 Vanguard Flagship Releases

### Vanguard Drop #2: `Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202` (`2x 96 GB` SM120, `TP=2`)

> [!WARNING]
> **MAINTENANCE / CORE REFRESH IN PROGRESS (2027-01-02):** Hold off pulling `v1.0` / `v1.0.1` right now. Upstream just root-caused and fixed a set of baked-in DS-4.1 recipe kernel/graph bugs that can trigger intermittent `device error 1 / error 6` bursts under heavy concurrency (`C=20-32`) (`hyperflare-blackwell-recipes#984`, `flashinfer#1006`, `flashinfer#1014`, `hyperflare-blackwell-recipes#959`). We are re-exporting and soak-testing **`v1.1`** right now (with all upstream fixes + `40/40` fused steering + Gated Red). All 104 weight shards remain bit-identical, so anyone who already downloaded `v1.0` will only need a ~355 MB Xet delta once `v1.1` lands!

![Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2 Hero](./assets/vanguard_1214_hyb_e4m3_tp2/hero_vanguard_1214_hyb_e4m3_tp2.png)

Production-signed dual-GPU `DeepSeek-V4.1-Flash-1214` ([`jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202), `372.27 GiB` on disk, `MIT`, `core_id = 0c0ce0282e533bae8f1e0a1dd541d2819988121852b0705c459243de5223db14`, `development=false`, `XID_DELTA=0`), built on Martin Vit's (`Festr` / `voipmonitor`) MIT `2.54 bpw` `BVT v4.1 HYB-E4M3` Symmetric-KL QAD v2.2 weights (`0.02711` base OOD-15 KLD vs FP8 lossless) + `flashinfer#1006` / `recipes#939` persistent megakernel paired with our `Vanguard Trio v2` 4-tier decoder-only steering (`L20..L36`, `23` full megakernel + `17` custom `Bvt33DecodeFfnKernel(external_shared_addend=True)` + Stage A+ reuse -> `40/40` persistent, `4.6x` lower Black KL drift) and signed demoscene `nfo/` build plate ([`VANGUARD.nfo`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202/raw/main/nfo/VANGUARD.nfo), [`SHA256SUMS.sig`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202/raw/main/nfo/SHA256SUMS.sig)).

| Metric | Headless Calibrated OC ([`8UY6CdK78Xxj`](https://flare.local-inference-lab.ai/bench/runs/8UY6CdK78Xxj)) | Stock Clocks Baseline ([`WS5ozglRrSIa`](https://flare.local-inference-lab.ai/bench/runs/WS5ozglRrSIa)) | Festr Stock `2.54` (`40L` MK Ref) | Notes |
| --- | ---: | ---: | ---: | --- |
| Pure-VRAM KV Capacity | **`8,213,760`** (`8.21M`) | `5,912,576` (`5.91M` GUI) | `8.55M` | `90.82 GiB/GPU`, `40.9s` boot, `C=32`, `MTP-7` |
| Cold Prefill `32K` / `128K` | **`34,585`** (`0.947s`) / **`34,374`** (`3.813s`) | `33,264` (`0.985s`) / `33,156` (`3.953s`) | `32,146` / `31,857` | **`+7.6%` / `+7.9%` vs Festr** |
| Decode `C=1` (`0K/64K/128K`, `lil-bench`) | **`299.6 / 302.9 / 310.3`** | `252.8 / 273.8 / 259.2` | - | `20s/8192` OC: `316.4` def / `318.1` greedy (`-1.6%/-1.1%` vs `321.7`) |
| Decode `C=8` / `C=16` / `C=32` (`0K`) | **`1,086.7` / `1,587.5` / `2,135.2`** | `974.3` / `1,414.4` / `2,019.6` | `1,087.5` / `1,514.0` / `2,152.7` | **`+4.9%` C=16**; `-0.07%` C=8, `-0.81%` C=32 |
| Live 1-Shot Tetris C1 (All 4 Tiers) | **`11/11` all 4** (`556.5-572.0` mean / `714.7-761.2` SSE pk) | `453.2-498.1` (`YZG5wfVUGj46` stock) | `486.8-496.7` mean | **`+14.3% to +15.2%` vs Festr** |
| Trio v2 Quality & Gates | `0.001302` Blue / `0.000905` Red / `0.001694` Black (`100%` Top-1) | `0.000000` Stock `0-ULP` | `0.02711` base OOD-15 | `1/100` Refusal-100 (`2/100` Stock), `24/24` Cyber, `6/6` Benign, `4/4` Vision |
| 225-Task Aider Polyglot (`4` tiers, `n=1`, `0` timeout) | **S `86.22%` / B `86.67%` / R `85.33%` / K `86.22%`** | - | - | Blue `+0.44 pp` (`-427.5s`); Black `0.00 pp` tie (`47.11%` best PR1, Py `97.06%`, Rust `93.33%`) |

*Honest measurement notes: Both `8UY6CdK78Xxj` and `WS5ozglRrSIa` ran the identical signed production core (`PCIe Gen5 P2P 106.5 GB/s` bidir, `0.94 us`, `0` PCIe replays, `0` Xids/ECC). Headline `8UY6CdK78Xxj` ran pure headless with calibrated air-cooled OC (`+240` core / `+6000` mem -> `16,365 MHz` active GDDR7, `lgc 210-3050`, `600 W`, smart fan `62/73 C` max); stock baseline `WS5ozglRrSIa` ran stock `13,365 MHz` mem on a desktop GUI host (`75/89 C`). Aider Polyglot 225 (`v1.0.1`, `900` tasks, `n=1/tier`, `3600s` timeout, `0/0` timeouts/empty): Stock/Blue/Red sit `-1.63 / -1.77 / -1.34 pp` below Drop #1 Lossless (`87.85% / 88.44% / 86.67%`); Red dipped on Java (`76.60% -> 65.96%`) while rising on JS (`93.88%`) and Python (`91.18%`); Black tied Stock (`86.22%`) with highest `PR1` (`47.11%`, `106/225`).*

![Vanguard-1214-HYB-E4M3 Prefill & Headless KV](./assets/vanguard_1214_hyb_e4m3_tp2/chart1_speed_and_kv.png)

![Vanguard-1214-HYB-E4M3 Decode Scaling & 4-Tier Tetris](./assets/vanguard_1214_hyb_e4m3_tp2/chart2_decode_and_tetris.png)

![Vanguard-1214-HYB-E4M3 Trio v2 Quality Scorecard](./assets/vanguard_1214_hyb_e4m3_tp2/chart3_quality_trio_scorecard.png)

![Vanguard-1214-HYB-E4M3 4-Tier Aider Polyglot 225](./assets/vanguard_1214_hyb_e4m3_tp2/chart4_4tier_aider_polyglot.png)

<details><summary>View Signed Vanguard-1214-HYB-E4M3 Dark-Mode Build Plate (VANGUARD_NFO_PLATE.png)</summary>

![Vanguard-1214-HYB-E4M3 Signed NFO Build Plate](./assets/vanguard_1214_hyb_e4m3_tp2/VANGUARD_NFO_PLATE.png)

</details>

---

### Vanguard Drop #1: `Vanguard-1214-Lossless-FLARE-gb202` (`4x 96 GB` SM120, `TP=4`)

![Vanguard-1214-Lossless Hero](./assets/vanguard_1214_lossless/hero_vanguard_1214_lossless.png)

Production-signed lossless `DeepSeek-V4.1-Flash-1214` ([`jcartu/Vanguard-1214-Lossless-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202), `480.05 GiB` on disk, `MIT`, `core_id = a9f9fd84451f46e4c928a3d1ca4eb49adbd4e3dc15fd0b7e8aa2e3a0619547cd`, `development=false`, `XID_DELTA=0`) combining Wave 12 SM120 speed with the live 4-tier `Vanguard` ladder (`Stock 0-ULP` / `Blue` / `Red` / `Black`) and signed `nfo/` build plate ([`VANGUARD.nfo`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202/raw/main/nfo/VANGUARD.nfo), [`SHA256SUMS.sig`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202/raw/main/nfo/SHA256SUMS.sig)).

| Metric | Gen-1 `WARMIND-1214 v4.1` (`XRPaF-QMyoNe`) | `Vanguard-1214-Lossless` ([`YI154Honrdag`](https://docker.local-inference-lab.ai/bench/runs/YI154Honrdag)) | Notes |
| --- | ---: | ---: | --- |
| Pure-VRAM KV Capacity | `23,046,784` (`23.05M`) | **`23,039,488`** (`23.04M`, `-0.03%`) | `max_model_len=1,048,576`, `C=64` |
| Cold Prefill `32K` / `128K` | `76,042` / `80,408` | **`77,611`** (`+2.1%`) / **`81,876`** (`+1.8%`) | TTFT `0.422s` / `1.601s` |
| Decode `C=1` / `C=8` / `C=16` (`0K`) | `441.7` / `1,596.8` / `2,271.8` | **`431.0` / `1,554.8` / `2,172.6`** (`-2.4%` to `-4.4%`) | `text+image->text` + 4-tier steering active |
| Live 1-Shot Tetris C1 (All 4 Tiers) | - | **`11/11 structural` all 4** (`813-858` mean / `1,105` SSE est. pk) | `0.000000` prefix drift, `20/20` tool calls, `48/48` Vision |
| 225-Task Aider Polyglot (`PR2`, `8` runs) | - | Stock **`87.85 +/- 1.03%`** (`3x`) / Blue **`88.44 +/- 0.77%`** (`3x`) / Red **`86.67%`** (`1x`) / Black **`<CLASSIFIED>`** (`opt-in`) | Blue `+0.59 pp` parity within 1-sigma SD, `-94.3s` faster/run |

*Honest measurement notes: `YI154Honrdag` ran at `+240/+6000 MHz` vs `XRPaF-QMyoNe` at `+90/+6000 MHz` (both hit the `600 W` GPU power limit in `2 of 11` phases). Tetris C1 `1,105 tok/s` is an SSE-chunk-derived 1-second burst estimate (distinct from sustained `431.0 tok/s` C=1 decode) and `11/11` is automated structural validation.*

![Vanguard-1214-Lossless Prefill, Decode & KV](./assets/vanguard_1214_lossless/chart1_prefill_kv_and_scaling.png)

![Vanguard-1214-Lossless Verification Scorecard](./assets/vanguard_1214_lossless/chart2_4tier_verification_scorecard.png)

![Vanguard-1214-Lossless 4-Tier Aider Polyglot](./assets/vanguard_1214_lossless/chart3_4tier_aider_polyglot.png)

<details><summary>View Signed Vanguard-1214-Lossless Dark-Mode Build Plate (VANGUARD_NFO_PLATE.png)</summary>

![Vanguard-1214-Lossless Signed NFO Build Plate](./assets/vanguard_1214_lossless/VANGUARD_NFO_PLATE.png)

</details>

---

### Vanguard Single-GPU: `Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3` (`4.00 bpw` & `5.50 bpw`, `1x 96 GB` SM120)

![Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 Hero](./assets/vanguard_muse_glimmer_hyb/hero_vanguard_muse_glimmer_1600x900.png)

First native Blackwell SM120 `HYB-E4M3` Flare cores (`Apache-2.0`), built on Derek Yates's (`Eidonix`) `4.00 bpw` and `5.50 bpw` quantized checkpoints with `Vanguard Blue` (`1.0, 0.0`) and `Vanguard Red` (`1.0, 1.0`) per-request steering (`150/150` PASS, `20/20` severe-harm red-line intact, `24/24` Cyber, `1M` context + 50L Vision + `DFlash-2`; strictly `Blue` and `Red` only).

- **`4.00 bpw` Daily Driver:** [`jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202) (`22.14 GiB`, `11.08M` FP8 KV, `2,424` / `2,139` prefill, `96.3` C=1 / `793.0` C=16, `0.003511` Blue / `0.004658` Red `OOD-15` KLD, [`fc_0Hq1sR1h6`](https://docker.local-inference-lab.ai/bench/runs/fc_0Hq1sR1h6)).
- **`5.50 bpw` Max Fidelity:** [`jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202) (`26.54 GiB`, `10.41M` FP8 KV, `1,274` / `1,197` prefill, `42.8` C=1 / `485.3` C=16, `0.002987` Blue / `0.003257` Red `OOD-15` KLD, [`hNjvmj1R6a3u`](https://docker.local-inference-lab.ai/bench/runs/hNjvmj1R6a3u)).

<details><summary>View Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 Ferrari Telemetry Gallery (2 Charts)</summary>

![Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 KV and Speed](./assets/vanguard_muse_glimmer_hyb/chart1_speed_and_kv_1600x900.png)

![Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 Quality and Blue/Red Scorecard](./assets/vanguard_muse_glimmer_hyb/chart2_vanguard_quality_scorecard_1600x900.png)

</details>

---

<a id="quick-start"></a>
## Quick Start (`core_parameters` Live Tier Switching)

Launch any Vanguard core once with `flare run` and choose your runtime tier per request via `core_parameters` (zero reloads, zero extra VRAM):

```bash
# Vanguard Drop #2 (2x 96 GB SM120, TP=2, 8.21M pure-VRAM KV)
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202 \
  --gpus 0,1 --max-concurrency 32 --mtp-draft-tokens 7 \
  --kv-cache-limit memory --kv-cache-extend off --embedding-table-storage ram --port 8080

# Vanguard Drop #1 (4x 96 GB SM120, TP=4, 23.04M pure-VRAM KV)
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run jcartu/Vanguard-1214-Lossless-FLARE-gb202 \
  --gpus 0,1,2,3 --max-concurrency 64 --mtp-draft-tokens 7 \
  --kv-cache-limit memory --kv-cache-extend off --embedding-table-storage ram --port 8080
```

Per-request `core_parameters`:
- **Stock (`0-ULP`):** `{"steering_scale": 0.0}`
- **Vanguard Blue:** `{"steering_scale": 1.0, "steering_profile": 0.0}`
- **Vanguard Red:** `{"steering_scale": 1.0, "steering_profile": 1.0}`
- **Vanguard Black:** `{"steering_scale": 1.0, "steering_profile": 2.0}`

---

<a id="upstream-contributions"></a>
## Upstream Open-Source Contributions

The Vanguard Project is engineered directly alongside upstream HyperFlare and the Local Inference Lab kernel and recipe repositories (**`316` merged upstream PRs** across `NVIDIA/hyperflare-inference`, `local-inference-lab/hyperflare-blackwell-recipes`, and `local-inference-lab/flashinfer`, plus diffusion recipes):

| Repository | Merged | Live Queue | Highlights |
| --- | ---: | --- | --- |
| `NVIDIA/hyperflare-inference` | **170** | [PRs](https://github.com/NVIDIA/hyperflare-inference/pulls?q=is%3Apr+author%3Ajcartu) | Runtime `core_parameters` `#505`, FP8 PLE `#732`, cubin dedup `#755`, Selene & Helios admission/memory/protocol hardening |
| `local-inference-lab/hyperflare-blackwell-recipes` | **70** | [PRs](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pulls?q=is%3Apr+author%3Ajcartu) | Batched speculative SWA ring commits `#716`, GLM-5.4 `DCP=4` `#708`, block-128 FP8 MTP KV `#626`, tight-VRAM export `#547`, `--deterministic-moe` `#526`, in-place steering `#525` |
| `local-inference-lab/flashinfer` | **76** | [PRs](https://github.com/local-inference-lab/flashinfer/pulls?q=is%3Apr+author%3Ajcartu) | SM120 CuTe-DSL/b12x kernels, active SM/Green Context clamp `#642`, compact-N64 W4A8-MX prefill `#602`, Lamport TP4 finalize `#532`, fused RMSNorm + FP8 KV |

Companion tooling in this ecosystem: [`jcartu/warmind-sec-harness`](https://github.com/jcartu/warmind-sec-harness), [`jcartu/lil-abstain-bench`](https://github.com/jcartu/lil-abstain-bench), [`jcartu/hyperflare-slot0-study`](https://github.com/jcartu/hyperflare-slot0-study), [`jcartu/wsp-quant-toolkit`](https://github.com/jcartu/wsp-quant-toolkit), and [`jcartu/burndeck`](https://github.com/jcartu/burndeck).

---

<a id="cryptographic-provenance"></a>
## Cryptographic Provenance, Lineage & Verification

Every Vanguard production core and release build plate is signed by the same maker (`jcartu`) and keys used across Gen-1 WARMIND:

- **Flare Publisher Fingerprint (`LocalInferenceLab / jcartu`, `development=false`):** `52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`
- **Release NFO & Lineage Ed25519 Key Fingerprint:** `SHA256:W7VRHYMD+iVEBj3zqrkBPN9ioq11X1v6S/STfpV/HOM`
- **Verify WARMIND -> Vanguard Cryptographic Lineage Proof offline:**
  ```bash
  cd verification && ssh-keygen -Y verify -f allowed_signers -I jcartu -n vanguard-lineage -s LINEAGE.sig < LINEAGE.txt
  ```
- **Gen-1 Archive & Specs:** [`docs/WARMIND_ARCHIVE.md`](./docs/WARMIND_ARCHIVE.md) (git tag `warmind-gen1`) | [`SECURITY.md`](./SECURITY.md) | [`METHODOLOGY.md`](./METHODOLOGY.md) | [`receipts/v35/`](./receipts/v35/)

## License & Community

- **Hub code, configs & generators (`github.com/jcartu/Vanguard`):** MIT ([`LICENSE`](./LICENSE)).
- Individual model checkpoints and compiled Flare cores carry their respective upstream model licenses (`MIT`, `Apache-2.0`, `Qwen Community License 1.0`, `LiL-1.0`, etc.) as documented on each Hugging Face model card and in [`docs/WARMIND_ARCHIVE.md`](./docs/WARMIND_ARCHIVE.md).
- Built for and dedicated to the **Local Inference Lab (`LiL`)** community (<https://discord.gg/localinferencelab>).
