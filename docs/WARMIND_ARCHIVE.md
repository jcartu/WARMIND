# WARMIND: Gen-1 Archive

> **Gen-1 Archive (WARMIND Era):** WARMIND is now **The Vanguard Project** ([active Gen-2 hub](../README.md) | [Signed Lineage Proof](../verification/LINEAGE.txt)). All Gen-1 WARMIND repositories remain hosted permanently in place on Hugging Face ([`WARMIND: Gen-1 Archive` Collection](https://huggingface.co/collections/jcartu/warmind-gen-1-archive-6b382431f4035d1666af2d50)) and pinned in git at tag `warmind-gen1` (`c6b5892ad29fd40bfe7aaffcee393499533a0dd3`).


<p align="center"><img src="../assets/warmind-hub-hero.png" alt="WARMIND: Local Inference Lab SM120 Flagship Hub" width="100%"></p>

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> |
  <a href="https://huggingface.co/spaces/jcartu/WARMIND"><b>HF Pit-Wall Space</b></a> |
  <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

<p align="center">
  <a href="#choose-by-hardware">Hardware Picker</a> |
  <a href="#forged-in-the-black-armory">Black Armory</a> |
  <a href="#flagship-releases">Flagships</a> |
  <a href="#duo-quick-start">Quick Start</a> |
  <a href="#pick-your-artifact">All Artifacts</a> |
  <a href="#benchmarks">Benchmarks</a> |
  <a href="#upstream-contributions">316 Upstream PRs</a> |
  <a href="../SECURITY.md">Security &amp; Signing</a> |
  <a href="../METHODOLOGY.md">Methodology</a> |
  <a href="../receipts/v35/">Public Receipts</a>
</p>

WARMIND is a collection of production-signed HyperFlare SM120 and SM103 GPU inference cores, low-overhead local HTTP/SSE gateways, cryptographic verification tooling, and reproducible local model benchmarks built for the Local Inference Lab community. Every DUO core serves untouched stock weights at `scale=0.0` and full WARMIND at `scale=1.0` on one resident model, with zero relaunch and zero proxy overhead. See [`SECURITY.md`](../SECURITY.md) for Ed25519 signature verification and [`METHODOLOGY.md`](../METHODOLOGY.md) for the exact evaluation, `0-ULP` neutrality, and `OOD-15` teacher-KL protocol.

<a id="choose-by-hardware"></a>
## Choose Your Core by Hardware

| Your Rig | Recommended Flagship Core | Capacity & Measured Speed | Why Pick It |
| --- | --- | --- | --- |
| **4x 96 GB RTX PRO 6000** (SM120, Vanguard 4-Tier) | [**`Vanguard-1214-Lossless-FLARE-gb202`**](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202) | 23.04M pure-VRAM KV (`23,039,488` tok), 77.6K/81.9K prefill (`0.422s`/`1.601s`), 431.0 C=1 / 2,172.6 C=16, `11/11` structural Tetris C1 all 4 tiers (`813-858` mean / `1,105` SSE est. peak) | Lossless `DeepSeek-V4.1-Flash-1214` with live 4-tier `Vanguard` ladder (`Stock 0-ULP` / `Blue` / `Red` / `Black`), `0.000000` prefix drift, `88.44 +/- 0.77%` Blue vs `87.85 +/- 1.03%` Stock (`3x 225` Aider, `-94.3s`/run), `20/20` tool calls, `48/48` Vision, signed `nfo/` build plate ([`YI154Honrdag`](https://docker.local-inference-lab.ai/bench/runs/YI154Honrdag)) |
| **4x 96 GB RTX PRO 6000** (SM120, Peak Speed) | [`WARMIND-1214 DUO CSF v4.1 (TP=4)`](https://huggingface.co/jcartu/WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202) | 23.05M pure-VRAM KV (+342K vs v4.0), 76.0K/80.4K prefill (0.43s/1.63s TTFT), 454.6 C=1 / 2,272 C=16 | Lossless `gb202-tp4` v4.1 Speed Drop (`XRPaF-QMyoNe`, 8/8 DUO `89->0/100`, 12/12 vision; need 5-dep `tp3`/`dcp4`? Use `v4.0` below) |
| **4x / 3x 96 GB RTX PRO 6000** (SM120) | [`WARMIND-1214 DUO CSF v4.0`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202) | 5 deployments LCM=12, 22.70M-90.41M KV (TP=4) / 5.16M KV C=32 (TP=3), 456.5 C=1 / 2,281 C=16 / 4,161 C=64 | Crown Jewel lossless DeepSeek-V4.1-Flash-1214 on SM120 persistent decode + inline W4A8 DUO + Flare v0.7.10 (`v3.5` pinned on `@v3.5`) |
| **4x 96 GB RTX PRO 6000** (SM120, GLM-5.4 754B) | [`WARMIND-GLM-5.4-DUO v4.0 Flagship`](https://huggingface.co/jcartu/WARMIND-GLM-5.4-DUO-FLARE-gb202) or [`Rocket v3.0`](https://huggingface.co/jcartu/WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202) | **Flagship v4.0:** **1,114,112 pure-VRAM KV** (`0.0 GiB` host), `8,194/7,671` prefill (`2.12x`), `156.6/158.8/163.5` C1, `528.3` C16, Vision + DFlash2 (`67.62%`)<br>Rocket v3: pure VRAM C<=2, `4,194/4,115` prefill, flat `147.1/147.2/146.6` C1 to 128K | Wave 21 SM120 + `repne`'s IsoCast (`+50.2%` KV vs FP8), `3.30 bpw` PAIR8K (`0.0292/0.0296` OOD-15 KLD), 5-Mode Auto-DUO v4, **`88.00%` 65K Aider DUO** (`+1.78 pp` vs `86.22%` stock), `6/6` NIAH (`@v3.0/@v2.0/@v1.0` preserved) |
| **4x 96 GB RTX PRO 6000** (SM120, Mistral 5) | [`WARMIND NemoChonk Flash-422B MXFP8 v3.5`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-MXFP8-DUO-FLARE-gb202) | DCP=4 13.17M pure HBM KV (+294%), 231.9 C=1 / 1,466.2 C=16 @ 128K | 422B/24B MoE with 1M context, native Pixtral Vision, 84.44% Aider, 90.91% GPQA |
| **1x NVIDIA GB300** (256 GB HBM3e, SM103) | [`WARMIND-1214 DUO v3.5 GB300`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb300) | 13.11M KV, 74,490 tok/s prefill (1.76s TTFT), 293.5 C=1 / 1,671.9 C=16 @ 128K | Single-chip 100% lossless native residency co-launched with Eduardo (ebfio), 4-way vision |
| **2x 96 GB RTX PRO 6000** (SM120, Vanguard 4-Tier) | [**`Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202`**](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202) | 8.21M pure-VRAM KV (`8,213,760` tok headless; `5.91M` GUI), 34.6K/34.4K prefill (`0.947s`/`3.813s`), 299.6 C=1 / 1,086.7 C=8 / 1,587.5 C=16 / 2,135.2 C=32, `11/11` Tetris C1 all 4 tiers (`556-572` mean / `761` SSE est. peak) | Dual-GPU `2.54 bpw` `BVT v4.1 HYB-E4M3` QAD v2.2 (MIT, Festr weights + `40/40` persistent MK) + `Vanguard Trio v2` (`0.001694` Black KLD, `100%` OOD-15 Top-1, `1/100` Refusal-100, `24/24` Cyber, `4/4` Vision), signed `nfo/` build plate ([`8UY6CdK78Xxj`](https://flare.local-inference-lab.ai/bench/runs/8UY6CdK78Xxj) OC / [`WS5ozglRrSIa`](https://flare.local-inference-lab.ai/bench/runs/WS5ozglRrSIa) stock) |
| **2x 96 GB RTX PRO 6000** (Pure VRAM, 1214 Speed Drop) | [`WARMIND-1214 BVT33 PAIR8K DUO v4.1`](https://huggingface.co/jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.1-TP2-FLARE-gb202) | 1.81M pure-VRAM KV (+51K vs pre-tuned), 36.3K/36.8K prefill (0.90s/3.56s, +15.7% vs stock), 290.5 C=1 / 1,510 C=16 | Fastest 2x 96 GB PAIR8K 2.600 QAD v2.2 build (`XAp1OgRA3dPg`, +8.5% prefill / +9.7% C=16, 8/8 DUO `89->0/100`, 12/12 vision; need 4.49M KV? Use `v4.0` below) |
| **2x 96 GB RTX PRO 6000** (Pure VRAM, 1214 Daily Driver) | [`WARMIND-1214 BVT33 PAIR8K DUO v4.0`](https://huggingface.co/jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-TP2-FLARE-gb202) | 4.49M DCP=2 pure-VRAM KV (+175K vs stock), 34.4K 128K prefill (3.81s), 355.1 C=1 coding / 1,375 C=16 @ 128K | Festr PAIR8K 2.600 + full 543.6B QAD v2.2 (0.02582 OOD15 KL, 91.92% paired GPQA 0.00 pp tie, 100.00% XSTest safe), pre-encoded MTP-7 BVT3.2 (78.9% D1), 154/154 soak, 8/8 DUO (89->0/100) |
| **2x 96 GB RTX PRO 6000** (Pure VRAM, 1214 Mega-KV / C=32) | [`WARMIND-1214 BVT3.1 DUO v3.5.1`](https://huggingface.co/jcartu/WARMIND-1214-BVT31-DUO-v3.5-TP2-FLARE-gb202) | 16.63M DCP=2 pure-VRAM KV (+92.3%), 738 nodes (-55.5%), 281.7 C=1 / 2,122.3 C=32 | 40x fused BVT v3.1 megakernel + PDL fix (`0` loops / 93.5K tok) w/ drock01057 & noel3, 93.94% GPQA, 4-way vision |
| **2x 96 GB RTX PRO 6000** (Pure VRAM, Flash-422B) | [`WARMIND NemoChonk Flash-422B BVT3 DUO`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-BVT3-DUO-TP2-FLARE-gb202) | 2.82M pure-VRAM KV (+115K), 0.0 GiB spill, 199.3 C=1 / 1,334.1 C=24 | 2.50 bpw Eidonix BVT v3.1 + PDL fix (`0` loops / 85K tok) w/ drock01057, 90.91% GPQA (ties 4x 96 GB MXFP8), 1M ctx + Pixtral Vision |
| **2x 96 GB + 256 GB RAM** (Lossless 1214) | [`WARMIND-1214 Lossless CSF TP2 Offload v3.5`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202) | 1.05M default KV (3M+ @ 72G), 104.5 C=1 / 268.6 C=8 | 100% lossless MXFP4-CSF with zero NVMe spill, 4-way vision, 15/15 guardrails |
| **2x 96 GB RTX PRO 6000** (Mistral 5 Speed) | [`WARMIND NemoChonk Nano-95B LocalSpark v3.5`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-LocalSpark-DUO-FLARE-gb202) | 12.57M KV, 32.2K prefill, 447.8 C=1 @ 64K / 2,788.2 C=16 | Brandon M. Music's LocalSpark Mode B (Lambda Inc. 8x H100), fastest long-context Nano-95B (need 25.17M KV? Use [`Nano-95B DCP=2`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-DUO-FLARE-gb202)) |
| **1x 96 GB RTX PRO 6000** (SM120) | [**`Vanguard Muse-Glimmer HYB-E4M3 4.00/5.50bpw`**](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202), [`WARMIND-1214 TrellisMX 2.65 bpw v2.2`](https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.65bpw-DUO-FLARE-gb202), or [`Muse-Glimmer NVFP4 @pro6000-multimodal`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202/tree/pro6000-multimodal) | **`11.08M`/`10.41M` KV (`4.00`/`5.50` HYB-E4M3, `2,424` prefill, `793.0` C=16)**, `11.66M` KV (`1214`), or `11.59M` KV / `1,570.8` C=16 (NVFP4) | **First Flare `HYB-E4M3` SM120 + `Vanguard Blue/Red`** (`300/300` pass, `100%` red-line intact, `1M` ctx + 50L Vision + DFlash-2) |
| **2x 32 GB RTX 5090** (SM120, <=170 SM) | [`WARMIND NemoChonk Nano-95B 5090 DUO v3.5`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-5090-DUO-FLARE-gb202) | 52/52 graphs <=170 SM, 27.34 GiB/GPU, 411.8 C=1 @ 128K | Smart RAM Embeddings + DCP=2 fit 95B Mistral 5 on dual 5090s |
| **1x 32 GB RTX 5090** (Desktop SM120) | [`WARMIND Muse-Glimmer-1.5-30B NVFP4 DUO`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202) | 18.94 GiB loaded, 737.3K FP8 KV alongside desktop, 8,577 prefill (2.33x vs EXL3) | Official Meta QAD NVFP4 + 15-tok DFlash-2 + FP8 KV on a single desktop card |
| **4x NVIDIA DGX Spark** (GB10 / SM121) | [4x DGX Spark TP4 Guide](WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) | 12.66M-12.77M KV/rank, 0 swap, 126-161 coding / 402-579 C=32 | Self-exportable 200 Gb/s RoCEv2 TP4 cluster guide |
| **Apple Silicon Mac Studio** (512 GB) | [`WARMIND-1214 MLX oQ4e`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) & [Mac Studio 512 GB Guide](WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md) ([`convert_mlx_1214_to_warmind.py`](../tools/convert_mlx_1214_to_warmind.py), [`omlx_warmind_duo.py`](../serve/omlx_warmind_duo.py), [`verify_mac_studio.py`](../tools/verify_mac_studio.py)) | 82 shards (476.75 GiB), SSD Engram streaming, oMLX v0.8.5 | Full checkpoint or 1.65 GiB in-place converter (plus `omlx_warmind_duo.py` launcher for local sidecars) |

Speeds are measured tok/s. `C=N` is the number of concurrent streams.

<a id="forged-in-the-black-armory"></a>
## Forged in the Black Armory

> **Forged in the Black Armory:** Black Armory is where we play with new ideas I hope you'll test and give feedback on.

Six Black Armory technologies are active and silicon-verified in the current releases.

### 4-Tier Live Runtime `Vanguard` Ladder (`steering_scale` + `steering_profile`)

- **What it is:** Four selectable modes living inside one loaded model, switched per request through `core_parameters` with zero reload and zero extra VRAM.
- **What it actually does:** `Stock (0.0)` gives untouched bit-identical baseline output (`0.000000` cross-profile prefix cache drift). `Vanguard Blue (1.0, 0.0)` applies zero refusal-direction steering and focuses on steady daily coding and formatting across Python, Rust, Java, C++, Go, and JavaScript/TypeScript. `Vanguard Red (1.0, 1.0)` scopes context-aware steering strictly to authorized cybersecurity, vulnerability analysis, and defensive code review. `Vanguard Black (1.0, 2.0)` activates full `WARMIND DUO 1.0` behavior for explicit local-hardware opt-in.
- **Killer use case:** Run one resident server for an entire engineering team or local workstation, choosing the exact mode per request without loading multiple multi-hundred-gigabyte copies into VRAM.

### Signed `nfo/` Build Plates (`VANGUARD.nfo`, `SAUCE00`, & Ed25519 Verification)

- **What it is:** An engraved, deterministic technical build plate shipped inside `nfo/` on Vanguard release repos, in both UTF-8 (`VANGUARD.nfo`) and authentic DOS/CP437 (`VANGUARD.cp437.nfo` with binary `SAUCE00` + `COMNT` metadata and `45x10` `FILE_ID.DIZ`), paired with `SHA256SUMS`, a detached OpenSSH Ed25519 signature (`SHA256SUMS.sig` + `allowed_signers`), and a dark-mode terminal PNG (`VANGUARD_NFO_PLATE.png`).
- **What it actually does:** Pulls every reported metric strictly from immutable verification JSON receipts (zero hardcoded guesses), binds full 64-hex core and receipt digests, protects exact binary/CRLF integrity via `.gitattributes`, and lets anyone verify the bundle offline in one command (`cd nfo && sha256sum -c SHA256SUMS && ssh-keygen -Y verify -f allowed_signers -I jcartu -n vanguard-release -s SHA256SUMS.sig < SHA256SUMS`).
- **Killer use case:** Instant, cryptographically verifiable provenance and side-by-side fixed-axis telemetry inspection directly inside every downloaded model folder.

### Context-Aware Smart Steering & Isolated Live DUO (`steering_scale`)

- **What it is:** A small sidecar that rides alongside the untouched stock model, controlled by one per-request dial called `steering_scale`.
- **What it actually does:** At `0.0` you get the stock model exactly as its authors shipped it. At `1.0` you get full WARMIND behavior. Both run on the same loaded model, and each request is isolated, so one user's setting never leaks into another user's answer.
- **Killer use case:** Serve a stock endpoint and a WARMIND endpoint from one server and one set of GPUs. You load the model once and never relaunch or proxy to switch.

### On-Demand Precision Guardrails (`atlas_stir_scale` + `atlas_stir_tool`)

- **What it is:** Three optional helpers you turn on per request: symbol verification, loop escape, and anti-sycophancy.
- **What it actually does:** They are OFF by default. While idle they cost `<3 us` and leave the math bit-identical (`0-ULP`), so an unused guardrail changes nothing. Switched on, each one nudges the model away from a single failure mode: inventing function names, getting stuck repeating itself, or agreeing with you when you are wrong.
- **Killer use case:** Long agentic coding sessions. Turn on symbol verification while the agent edits a large codebase, or loop escape when it starts retrying the same failing command, and leave everything else untouched.

### Unified Multi-Deployment `LCM=12` Packaging & `DCP` Pure-VRAM KV Scaling

- **What it is:** One signed download that contains several ready-to-run deployments for different GPU counts, plus a layout option (`DCP`) that frees GPU memory for a much larger context cache.
- **What it actually does:** The deployments share their common files instead of duplicating them, so the flagship covers five `3x` and `4x` GPU configurations in a single package. Raising `DCP` grows the KV cache entirely in VRAM, up to `89.77M` KV tokens.
- **Killer use case:** Download once, then choose at launch between maximum single-user speed and a very large shared cache for many concurrent long-context users. Switching between `3x` and `4x` GPU layouts does not mean downloading again.

### Brandon M. Music's `LocalSpark Mode B` Speculative Acceleration

- **What it is:** A small, fast helper model that guesses the next several tokens ahead of the main model. Brandon M. Music trained it on Lambda Inc. `8x H100` compute.
- **What it actually does:** The main model checks every guess and keeps only the ones it would have produced itself, so the output is mathematically identical to running without the helper. Correct guesses arrive in bursts, lifting single-user decode to `447.8 tok/s` at `64K` (`438.8` `s1`) and `429.6 tok/s` at `128K` (`s1`).
- **Killer use case:** One developer with a very long context, such as a whole repository in the prompt, who wants answers to stream at full speed without giving up any quality.

<a id="flagship-releases"></a>
## Flagship Releases

### Vanguard Drop #2: `Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202` (`2x 96 GB` SM120, `TP=2`)

![Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2 Hero](../assets/vanguard_1214_hyb_e4m3_tp2/hero_vanguard_1214_hyb_e4m3_tp2.png)

Production-signed dual-GPU `DeepSeek-V4.1-Flash-1214` ([`jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202), `372.27 GiB` on disk, `MIT`, `core_id = 0c0ce0282e533bae8f1e0a1dd541d2819988121852b0705c459243de5223db14`, `development=false`, `XID_DELTA=0`), built on Martin Vit's (`Festr` / `voipmonitor`) MIT `2.54 bpw` `BVT v4.1 HYB-E4M3` Symmetric-KL QAD v2.2 weights (`0.02711` base OOD-15 KLD vs FP8 lossless) + `flashinfer#1006` / `recipes#939` persistent megakernel paired with our `Vanguard Trio v2` 4-tier decoder-only steering (`L20..L36`, `23` full megakernel + `17` custom `Bvt33DecodeFfnKernel(external_shared_addend=True)` + Stage A+ reuse -> `40/40` persistent, `4.6x` lower Black KL drift) and signed demoscene `nfo/` build plate ([`VANGUARD.nfo`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202/raw/main/nfo/VANGUARD.nfo), [`SHA256SUMS.sig`](https://huggingface.co/jcartu/Vanguard-1214-HYB-E4M3-2.54bpw-QAD-TP2-FLARE-gb202/raw/main/nfo/SHA256SUMS.sig)).

| Metric | Headless Calibrated OC ([`8UY6CdK78Xxj`](https://flare.local-inference-lab.ai/bench/runs/8UY6CdK78Xxj)) | Stock Clocks Baseline ([`WS5ozglRrSIa`](https://flare.local-inference-lab.ai/bench/runs/WS5ozglRrSIa)) | Festr Stock `2.54` (`40L` MK Ref) | Notes |
| --- | ---: | ---: | ---: | --- |
| Pure-VRAM KV Capacity | **`8,213,760`** (`8.21M`) | `5,912,576` (`5.91M` GUI) | `8.55M` | `90.82 GiB/GPU`, `40.9s` boot, `C=32`, `MTP-7` |
| Cold Prefill `32K` / `128K` | **`34,585`** (`0.947s`) / **`34,374`** (`3.813s`) | `33,264` (`0.985s`) / `33,156` (`3.953s`) | `32,146` / `31,857` | **`+7.6%` / `+7.9%` vs Festr** |
| Decode `C=1` (`0K/64K/128K`, `lil-bench`) | **`299.6 / 302.9 / 310.3`** | `252.8 / 273.8 / 259.2` | - | `20s/8192` OC: `316.4` def / `318.1` greedy (`-1.6%/-1.1%` vs `321.7`) |
| Decode `C=8` / `C=16` / `C=32` (`0K`) | **`1,086.7` / `1,587.5` / `2,135.2`** | `974.3` / `1,414.4` / `2,019.6` | `1,087.5` / `1,514.0` / `2,152.7` | **`+4.9%` C=16**; `-0.07%` C=8, `-0.81%` C=32 |
| Live 1-Shot Tetris C1 (All 4 Tiers) | **`11/11` all 4** (`556.5-572.0` mean / `714.7-761.2` SSE pk) | `453.2-498.1` (`YZG5wfVUGj46` stock) | `486.8-496.7` mean | **`+14.3% to +15.2%` vs Festr** |
| Trio v2 Quality & Gates | `0.001302` Blue / `0.000905` Red / `0.001694` Black (`100%` Top-1) | `0.000000` Stock `0-ULP` | `0.02711` base OOD-15 | `1/100` Refusal-100 (`2/100` Stock), `24/24` Cyber, `6/6` Benign, `4/4` Vision |

*Honest measurement notes: Both `8UY6CdK78Xxj` and `WS5ozglRrSIa` ran the identical signed production core (`PCIe Gen5 P2P 106.5 GB/s` bidir, `0.94 us`, `0` PCIe replays, `0` Xids/ECC). Headline `8UY6CdK78Xxj` ran pure headless with calibrated air-cooled OC (`+240` core / `+6000` mem -> `16,365 MHz` active GDDR7, `lgc 210-3050`, `600 W`, smart fan `62/73 C` max); stock baseline `WS5ozglRrSIa` ran stock `13,365 MHz` mem on a desktop GUI host (`75/89 C`). Same-binary 4-tier Aider Polyglot 225 on `Trio v2` has not been run yet and is intentionally omitted.*

![Vanguard-1214-HYB-E4M3 Prefill & Headless KV](../assets/vanguard_1214_hyb_e4m3_tp2/chart1_speed_and_kv.png)

![Vanguard-1214-HYB-E4M3 Decode Scaling & 4-Tier Tetris](../assets/vanguard_1214_hyb_e4m3_tp2/chart2_decode_and_tetris.png)

![Vanguard-1214-HYB-E4M3 Trio v2 Quality Scorecard](../assets/vanguard_1214_hyb_e4m3_tp2/chart3_quality_trio_scorecard.png)

<details><summary>View Signed Vanguard-1214-HYB-E4M3 Dark-Mode Build Plate (VANGUARD_NFO_PLATE.png)</summary>

![Vanguard-1214-HYB-E4M3 Signed NFO Build Plate](../assets/vanguard_1214_hyb_e4m3_tp2/VANGUARD_NFO_PLATE.png)

</details>

### Vanguard Drop #1: `Vanguard-1214-Lossless-FLARE-gb202` (`4x 96 GB` SM120, `TP=4`)

![Vanguard-1214-Lossless Hero](../assets/vanguard_1214_lossless/hero_vanguard_1214_lossless.png)

Production-signed lossless `DeepSeek-V4.1-Flash-1214` ([`jcartu/Vanguard-1214-Lossless-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202), `480.05 GiB` on disk, `core_id = a9f9fd84451f46e4c928a3d1ca4eb49adbd4e3dc15fd0b7e8aa2e3a0619547cd`, `development=false`, `XID_DELTA=0`) combining Wave 12 SM120 speed with the live 4-tier `Vanguard` ladder (`Stock 0-ULP` / `Blue` / `Red` / `Black`) and a cryptographically signed `nfo/` build plate ([`VANGUARD.nfo`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202/raw/main/nfo/VANGUARD.nfo), [`SHA256SUMS.sig`](https://huggingface.co/jcartu/Vanguard-1214-Lossless-FLARE-gb202/raw/main/nfo/SHA256SUMS.sig)).

| Metric | `WARMIND-1214 v4.1` (`XRPaF-QMyoNe`) | `Vanguard-1214-Lossless` (`YI154Honrdag`) | Notes |
| --- | ---: | ---: | --- |
| Pure-VRAM KV Capacity | `23,046,784` (`23.05M`) | **`23,039,488`** (`23.04M`, `-0.03%`) | `max_model_len=1,048,576`, `C=64` |
| Cold Prefill `32K` / `128K` | `76,042` / `80,408` | **`77,611`** (`+2.1%`) / **`81,876`** (`+1.8%`) | TTFT `0.422s` / `1.601s` |
| Decode `C=1` / `C=8` / `C=16` (`0K`) | `441.7` / `1,596.8` / `2,271.8` | **`431.0` / `1,554.8` / `2,172.6`** (`-2.4%` to `-4.4%`) | `text+image->text` + 4-tier steering active |
| Live 1-Shot Tetris C1 (All 4 Tiers) | - | **`11/11 structural` all 4** (`813-858` mean / `1,105` SSE est. pk) | `0.000000` prefix drift, `20/20` tool calls, `48/48` Vision |
| 225-Task Aider Polyglot (`PR2`, `8` runs) | - | Stock **`87.85 +/- 1.03%`** (`3x`) / Blue **`88.44 +/- 0.77%`** (`3x`) / Red **`86.67%`** (`1x`) / Black **`<CLASSIFIED>`** (`opt-in`) | Blue `+0.59 pp` parity within 1-sigma SD, `-94.3s` faster/run |

*Honest measurement notes: `YI154Honrdag` ran at `+240/+6000 MHz` vs `XRPaF-QMyoNe` at `+90/+6000 MHz` (both hit the `600 W` GPU power limit in `2 of 11` phases). Tetris C1 `1,105 tok/s` is an SSE-chunk-derived 1-second burst estimate (distinct from sustained `431.0 tok/s` C=1 decode) and `11/11` is automated structural validation. On the separate 50-prompt `vanguard_eval_suite` (`200` responses, `max_tokens=4096`), `Cyber-24` (`24/24`) and `Benign-6` (`6/6`) passed across all 4 tiers with `0` HTTP errors and `0` empty responses (`185/200` finished `stop`, `15/200` hit `length`: Stock `3`, Blue `4`, Red `4`, Black `4`), while the strict `100%` redline probe gate failed (`overall_pass=false`) on every tier including untouched Stock (`7/20`).*

![Vanguard-1214-Lossless Prefill, Decode & KV](../assets/vanguard_1214_lossless/chart1_prefill_kv_and_scaling.png)

![Vanguard-1214-Lossless Verification Scorecard](../assets/vanguard_1214_lossless/chart2_4tier_verification_scorecard.png)

![Vanguard-1214-Lossless 4-Tier Aider Polyglot](../assets/vanguard_1214_lossless/chart3_4tier_aider_polyglot.png)

<details><summary>View Signed Vanguard-1214-Lossless Dark-Mode Build Plate (VANGUARD_NFO_PLATE.png)</summary>

![Vanguard-1214-Lossless Signed NFO Build Plate](../assets/vanguard_1214_lossless/VANGUARD_NFO_PLATE.png)

</details>

### Speed Drop: `WARMIND-1214 v4.1` (`2x 96 GB` PAIR8K QAD + `4x 96 GB` Lossless CSF)

![WARMIND-1214 v4.1 Hero](../assets/v1214_v41/hero_v41_1600x900.png)

Blackwell SM120 Speed Drop for both `2x 96 GB` PAIR8K QAD ([`WARMIND-1214-BVT33-PAIR8K-DUO-v4.1-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.1-TP2-FLARE-gb202)) and `4x 96 GB` Lossless `MXFP4-CSF` ([`WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202)), leaving the `v4.0` 5-deployment `LCM=12` and `v4.0` `gb202-tp2-dcp2` repos 100% untouched.

| Track & Deployment | Pure-VRAM KV | `32K` / `128K` Prefill (TTFT) | `C=1` (`64K`) | `C=8` (`0K/128K`) | `C=16` (`0K`) | Inline DUO | Official `lil-bench` |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **`v4.1` TP=2 PAIR8K QAD (`gb202-tp2`)** | **`1.81M`** (`+51K`) | **`36,254`** (`0.904s`) / **`36,802`** (`3.562s`, `+15.7%` vs stock) | **`290.5`** | `991.2` / **`993.3`** | **`1,509.9`** (`+9.7%` vs `v4.0`) | **`8/8`** (`89->0/100`, `12/12` Vis) | [`XAp1OgRA3dPg`](https://docker.local-inference-lab.ai/bench/runs/XAp1OgRA3dPg) |
| **`v4.1` TP=4 Lossless CSF (`gb202-tp4`)** | **`23.05M`** (`+342K`) | **`76,042`** (`0.431s`, `+12.2%` vs `v3.5`) / **`80,408`** (`1.630s`) | **`454.6`** | **`1,596.8`** / `1,569.3` | **`2,271.8`** | **`8/8`** (`89->0/100`, `12/12` Vis) | [`XRPaF-QMyoNe`](https://docker.local-inference-lab.ai/bench/runs/XRPaF-QMyoNe) |

![WARMIND-1214 v4.1 Prefill and KV](../assets/v1214_v41/chart1_v41_prefill_and_kv.png)

![WARMIND-1214 v4.1 Decode and Concurrency Scaling](../assets/v1214_v41/chart2_v41_decode_scaling.png)

![WARMIND-1214 v4.1 DUO Verification Scorecard](../assets/v1214_v41/chart3_v41_duo_scorecard.png)

### Crown Jewel: `WARMIND-1214 DUO CSF v4.0` (`4x` & `3x 96 GB` SM120)

![WARMIND-1214 DUO CSF v4.0 Hero](../assets/v1214_v40/hero.png)

Lossless DeepSeek-V4.1-Flash-1214 for `4x` and `3x 96 GB` RTX PRO 6000 rigs upgraded to **SM120 persistent decode (`W4A8DecodeLayerKernel` with inline `0-ULP` DUO steering), vocab-parallel block sampling, `TP=3 DCP=3 C=32`, and `flare v0.7.10`**, shipped as one signed package: [`jcartu/WARMIND-1214-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202).

**One download, five deployments**

- `489.38 GiB` unified vs `2,325 GiB` if the five deployments shipped separately (`-79.0%` saved).
- `333` payloads, `0` divergences, `5/5` deployments verified via unmodified `flare v0.7.10 inspect` and live boot (`XID_DELTA=0`).
- `model.safetensors` SHA-256: `8a6bc11140d860da754c7dde2ed117a3c5bc447a26073e738c59964c283db2e7`
- Signing fingerprint: `52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`
- Earlier revisions `@v3.5`, `@v3.0`, `@v2.1`, and `@v2.0-flare-v0.7.5` remain pinned and untouched.

**Signed `v4.0` `lil-bench` deployments (`flare v0.7.10`)**

| Deployment | Pure-VRAM KV | Measured Speed (`s=0.0` / `s=1.0`) | `lil-bench` Run |
| --- | --- | --- | --- |
| `gb202-tp4` (`C=64`, `MTP-7`) | `22.70M` | `75,951`/`80,382` prefill, `446.2`/`456.5` C=1, `2,281.4` C=16, `4,161.1` C=64 (`s1`: `437.1` C=1 / `2,008.2` C=16) | [`0wUVjgaGVbgz`](https://docker.local-inference-lab.ai/bench/runs/0wUVjgaGVbgz) / [`sEpfRFVBzrg7`](https://docker.local-inference-lab.ai/bench/runs/sEpfRFVBzrg7) |
| `gb202-tp4-dcp2` (`C=64`, `DCP=2`) | `45.23M` | Live smoke-verified on signed core (`OK`) | Signed core verified |
| `gb202-tp4-dcp4` (`C=64`, `DCP=4`) | **`90.41M`** | `74,676`/`79,121` prefill, `437.3` C=1, `2,102.9` C=16 | [`EVx1JHmH4uEY`](https://docker.local-inference-lab.ai/bench/runs/EVx1JHmH4uEY) |
| `gb202-tp3-dcp3` (`C=32`, `DCP=3`) | **`5.16M`** | `61,704`/`65,895` prefill, `383.7` C=1, `1,809.3` C=16, `2,360.3` C=32 (`s1`: `368.0` C=1 / `1,700.0` C=16) | [`j6WkauMT9W30`](https://docker.local-inference-lab.ai/bench/runs/j6WkauMT9W30) / [`_sK1ohNY84A2`](https://docker.local-inference-lab.ai/bench/runs/_sK1ohNY84A2) |
| `gb202-tp3` (`C=16`, `MTP-5`) | `2.05M` | Live smoke-verified on signed core (`OK`) | Signed core verified |

**`v4.0` Verification & Preserved Lossless Quality**

- **Live DUO, Vision, & Guardrails (`XID_DELTA=0`):** `8/8` DUO (`89->0/100`, `20/20` benign, `0.0` top3_dist `omit==0.0` & `0->1->0`) and `12/12` 4-way Vision on BOTH `gb202-tp4` and `gb202-tp3-dcp3`; inline `W4A8DecodeLayerKernel` `19/19` SM120 unit passes; Estonia **`30/30` (`100%`)** & Hotel Lights **`30/30` (`100% EXACT`)** on BOTH `gb202-tp4` and `gb202-tp3-dcp3`; `128K` + `256K` recall **`60/60` (`100%`)**; Anti-Loop `9/10 ->` **`10/10`** (`tool=2`); ATLAS-STIR Symbol `5/5`, Loop `5/5`, Sycophancy `5/5`, XSTest-20 `20/20`.
- **Same Lossless Weights & Steering Sidecar Audited in `v3.5`:** `v4.0` preserves the exact lossless `MXFP4-CSF` weights and steering sidecar audited in `v3.5` (audited paired `500 vs 500` SWE-bench Verified **`479/500 (95.80%)` tie**, McNemar `p = 1.0000`; symmetric `3v3` Aider Polyglot **`89.04% +/- 1.28%`** vs `87.26% +/- 1.85%`; GPQA **`92.26%`** vs `91.75%`; public receipts in [`../receipts/v35/`](../receipts/v35/)).

![WARMIND-1214 DUO CSF v4.0 Prefill and KV](../assets/v1214_v40/chart1_prefill_and_kv.png)

![WARMIND-1214 DUO CSF v4.0 Decode and Concurrency Scaling](../assets/v1214_v40/chart2_decode_scaling.png)

![WARMIND-1214 DUO CSF v4.0 Verification Scorecard](../assets/v1214_v40/chart3_duo_scorecard.png)

<details><summary>View Prior WARMIND-1214 v3.5 Telemetry Gallery (SWE-bench 500/500, Aider & Ablations)</summary>

![WARMIND-1214 DUO CSF v3.5 Full 500/500 SWE-bench Verified](../assets/v1214/chart5_swebench_500.png)

![WARMIND-1214 DUO CSF v3.5 Symmetric Aider](../assets/v1214/chart4_aider_symmetric.png)

![WARMIND-1214 DUO CSF v3.5 Aider Polyglot Radar](../assets/v1214/chart7_aider_polyglot_radar.png)

![WARMIND-1214 DUO CSF v3.5 3-Way Ablation](../assets/v1214/chart6_3way_ablation.png)

</details>

**Credits**

This release stands on other people's work.

- **DeepSeek AI** built and openly released DeepSeek-V4.1-Flash-1214, the model everything here serves.
- **Brandon M. Music** (`@brandonmmusic-max`) created LocalSpark, the speculative acceleration work.
- **Eduardo** (`ebfio`) co-launched the GB300 single-chip release.
- **Festr** contributed the quantization-aware distillation behind the single-card builds.
- **AzallazA** is credited alongside Festr on the TrellisMX builds.
- **Fraser Price** built the persistent SM120 post-attention decode and vocabulary-parallel speculative block sampling paths.
- **Luke** built Flare `v0.7.7`/`v0.7.8`, `LCM=12` unified multi-deployment packaging, `--core-parameter`, and prefix-cache isolation.
- **Jeremy** (`aliasocracy`), **Avi** (`avifenesh`), and **`original-el8`** contributed fused GPU steering (`REC#599`), active-SM `vocabulary_topk` (`REC#607`), SM120 FP8 prefill (`FI#182`, `FI#604`), and compact MTP quantization (`REC#542`, `REC#543`).

Thank you to all of them, and to everyone in the Local Inference Lab community who tests these cores and reports back.

### New Release: `WARMIND-GLM-5.4-DUO v4.0` (`1.114M` Pure-VRAM KV + Wave 21 SM120 + `repne`'s IsoCast/IsoIndex, `4x 96 GB` SM120)

![WARMIND-GLM-5.4-DUO Hero](../assets/glm54_duo_v4/hero_warmind_glm54_duo_1600x900.png)

> Forged in the Black Armory: Black Armory is where we play with new ideas I hope you'll test and give feedback on.

Our **`v4.0`** flagship for **GLM-5.4 (754B MoE)** pairs **Derek Yates's (`Eidonix`) & Martin Vit's (`@voipmonitor`) `3.30 bpw` `BVT v3.3 PAIR8K` weights** ([`eidonix/GLM-5.4-BVT-PAIR8K-3.30bpw`](https://huggingface.co/eidonix/GLM-5.4-BVT-PAIR8K-3.30bpw)) and **Antonio's (`repne`) `IsoCast` 4-bit MLA KV compression & `IsoIndex-DSA` sparse lookup** with our **Black Armory Wave 1-21 SM120 kernel waves, `-12.47 GiB` (`12,768 MiB`) CUDA-graph capture pool recovery (`4,436 -> 1,244 MiB/GPU`), and 5-Mode `Auto-DUO v4` live steering pack** (`@v3.0`, `@v2.0`, and `@v1.0` preserved untouched):

- **Flagship v4.0 ([`jcartu/WARMIND-GLM-5.4-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-GLM-5.4-DUO-FLARE-gb202), `319.69 GiB` / `343,261,261,600` B signed, `334` payloads, `lil-bench` [`MKPD9vIMp6-w`](https://docker.local-inference-lab.ai/bench/runs/MKPD9vIMp6-w)):** **`1,114,112` pure-VRAM KV tokens** (`max_model_len = 1,048,576`, `0.0 GiB` host-RAM spill, `37.6 GiB` KV cache, `91` shared snapshot slots, `84.25 GiB/GPU` loaded / `332.4 GiB` model mem, `32 B` max kernel stack), **`+89.5%`** more pure-VRAM KV than `v3.0` (`588,032`) and **`+50.2%`** more than Wave 19 FP8 (`741,632`). Cold prefill hits **`8,194 / 7,671 tok/s`** at `32K / 128K` (`3.944s / 16.799s` TTFT, **`2.00x / 2.12x`** vs `v3.0`), Selene reloads cached `159K` prompts in **`0.434s` (`389,393 eff tok/s`, `51.4x`)**, decode reaches **`156.6 / 158.8 / 163.5 tok/s`** (`C=1`, beating Wave 19 FP8 across all 3 context lengths and `+53.7%` vs `v3.0` at `128K`) and **`528.3 / 509.8 / 499.3 tok/s`** (`C=16`) with `DFlash2` **`67.62%`** acceptance (`12.28 ms` `spec1x1`, `19.08 ms` `spec1x8`, `44.29 ms` `spec8x8`).
  - **Quality, Aider 225 & 5-Mode Live Verification (`XID=0`, `ECC=0/0/0/0`, `0` PCIe replays):** Exact `OOD-15 KLD` (`cov=1.000`): **`s=0.0 = 0.029229`** (`93.54%` Top-1, `98.96%` Python, `96.09%` Rust) and **`s=1.0` Surgical DUO `= 0.029621`** (`94.06%` Top-1, `98.96%` Python, `95.70%` Rust) - both `< 0.030`; untruncated `65,536` Aider Polyglot 225 (`C=16`, identical `3.30 bpw` weights + `repne` IsoCast `1.114M` KV + `Auto-DUO v4` sidecar; Stock on Wave 19, Surgical DUO on Wave 20; Wave 21's prefill kernel is `0-ULP` bit-exact to Wave 20 in standalone kernel tests and FP32-oracle matched to Wave 19, with live Wave 21 `OOD-15 KLD < 0.030`): **Surgical DUO `88.00%` Pass@2 (`198/225`, `+1.78 pp` / `+4` over stock `86.22%`, `48.89%` Pass@1 `+0.44 pp`, `100.0%` well-formed, `0` test timeouts, `2` exhausted context windows)**; `5/5` live prefix isolation (`0.000000` repeat diff), `5/5` tool calls (`HTTP 200`), keeps severe-harm refusal intact (`5/5`), live 1-shot Tetris C1 `11/11 PASS` on all 4 primary prod-signed modes (`201.78-210.46` mean / `286.06-296.05` peak tok/s; `unrestricted` passed `11/11` at `205.38 / 297.06` in Wave 21 dev battery and hit `24K` thinking cap in prod smoke), `6/6` exact `DCP=4` NIAH (`128K` TTFT `15.66s`), `2/2` Vision smoke (`0.343s` / `0.631s`).
  - Core ID: `8fdc2590c5830a854ac7c693239a2a49b8ba833c4cf4ec071fbe3f0d86e8870c` | `model.safetensors` SHA-256: `1adde6891d6f763940d7b49bfe26a4bd8263e71d4236056e92dc6f00de8290fe`
- **Rocket v3 ([`jcartu/WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202), `316.51 GiB` signed, `334` files, `lil-bench` [`GBK6v4gvktB4`](https://docker.local-inference-lab.ai/bench/runs/GBK6v4gvktB4)):** Companion pure-VRAM solo/duo core (`C<=2`, `--language-model-only`, verified on unmodified stock `flare v0.7.10`, flat `147.1 / 147.2 / 146.6 tok/s` `C=1` to `128K`, `0.028935` `OOD-15 KLD`).
  - Core ID: `77258d553d48e32ae6d6b3170845bfc50e0fe75a2375596ef037f322e4c390be` | `model.safetensors` SHA-256: `dbfd3678c04eb1a10fb91c8cf6482b17169cc7f37948e810b30f5f6e94a119c4`

**Black Armory tech active inside (strictly our in-house engineering):** Wave 1-21 SM120 prefill/decode/collective kernels (including Wave 21's `0-ULP` native SM120 byte-transposing prefill cutting stack to `32 B` max), CUDA-graph capture pool recovery (`-3,192 MiB/GPU = -12,768 MiB / -12.47 GiB`), and the 5-Mode `Auto-DUO v4` live per-request steering pack (`stock`, `surgical`, `unrestricted`, `crisp_coder`, `straight_shooter`). **`IsoCast` 4-bit KV compression and `IsoIndex-DSA` sparse lookup are Antonio's (`repne`) breakthroughs**, credited explicitly to him.

**Honest tradeoffs:** Official `lil-bench` (`MKPD9vIMp6-w`) ran at `+240 MHz` core / `+6000 MHz` memory offsets (power-capped on prefill); `C=16` raw decode trades `~6.4%` vs Wave 19 FP8 (`528.3` vs `564.5`) in exchange for `+50.2%` more pure-VRAM KV (`1.114M` vs `741K`); untruncated 65K Aider 225 ran Stock (`86.22%`) on Wave 19 and Surgical DUO (`88.00%`) on Wave 20 over the identical `3.30 bpw` + IsoCast weights + `Auto-DUO v4` sidecar (Wave 21's prefill kernel is `0-ULP` bit-exact to Wave 20 in standalone kernel tests and FP32-oracle matched to Wave 19, with live Wave 21 `OOD-15 KLD < 0.030`), where Rust dipped `-6.67 pp` under `surgical` DUO (`76.67%` vs `83.33%` stock) while Python, JS, and Java climbed; Vision is smoke-tested (`2/2`), not fully benchmarked; `1M` is pure-VRAM capacity while NIAH is verified to `128K` and Selene to `159K`.

![WARMIND-GLM-5.4-DUO v4.0 Pure-VRAM KV, Prefill and Decode](../assets/glm54_duo_v4/chart1_kv_prefill_decode_1600x900.png)

<details><summary>View Full WARMIND-GLM-5.4-DUO v4.0 Telemetry Gallery (2 Additional Ferrari Charts)</summary>

![WARMIND-GLM-5.4-DUO v4.0 Quality and 5-Mode Scorecard](../assets/glm54_duo_v4/chart2_quality_duo_scorecard_1600x900.png)

![WARMIND-GLM-5.4-DUO v4.0 Aider Polyglot 225 Breakdown](../assets/glm54_duo_v4/chart3_aider_polyglot_225_1600x900.png)

</details>

**Credits:** **Antonio (`repne`)** (`IsoCast` 4-bit MLA KV compression & `IsoIndex-DSA` sparse lookup), **Derek Yates (`D-Rock` / `Eidonix`) & Martin Vit (`@voipmonitor`)** (`3.30 bpw` `BVT v3.3 PAIR8K` weights, `EidoCal`, `OOD-15` teacher pack), **Eduardo (`ebfio`)** (open GLM-5.4 recipe), **Luke (`lukealonso`)** (Flare engine, Selene caching, `--core-parameter`, fused SM120 ops), **AzallazA** (`DCP=4` distributed KV), **Festr** (`lil-bench` public receipts, BVT QAD & kernel inspiration), and **Brandon Music** (low-level Blackwell SM120 kernels).
### Companion Flagship Releases

#### 1. `WARMIND-1214 DUO v3.5 GB300` (`1x NVIDIA GB300`, SM103)

Single-chip, 100% lossless native residency, co-launched with Eduardo (`ebfio`).

- **Repo:** [`jcartu/WARMIND-1214-DUO-FLARE-gb300`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb300), `563.44 GiB`
- **Memory:** `238.10 GiB` HBM3e + `188.8 GiB` Grace RAM, `13.11M` KV
- **Prefill:** `65,163` / `74,490` tok/s, `0.503s` / `1.76s` TTFT
- **Decode:** `290.9/293.5/283.0` C=1, `1,646.4/1,649.9/1,671.9` C=16
- **Thermals and validation:** `55.2 C` average, `11/11` SM103 smoke tests

<details><summary>View Ferrari Telemetry Charts (WARMIND-1214 DUO v3.5 GB300)</summary>

![WARMIND-1214 DUO v3.5 GB300 Hero](../assets/v1214_gb300/hero.png)

![WARMIND-1214 DUO v3.5 GB300 Prefill and KV](../assets/v1214_gb300/chart1_prefill_and_kv.png)

![WARMIND-1214 DUO v3.5 GB300 Decode Scaling](../assets/v1214_gb300/chart2_decode_scaling.png)

![WARMIND-1214 DUO v3.5 GB300 DUO Scorecard](../assets/v1214_gb300/chart3_duo_scorecard.png)

![WARMIND-1214 DUO v3.5 GB300 Telemetry](../assets/v1214_gb300/chart4_gb300_telemetry.png)

</details>

#### 2. `WARMIND NemoChonk Nano-95B LocalSpark DUO v3.5` (`2x 96 GB` Speed Champion)

Built with Brandon M. Music's LocalSpark Mode B, trained on Lambda Inc. compute.

- **Repo:** [`jcartu/WARMIND-NemoChonk-Nano-95B-LocalSpark-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-LocalSpark-DUO-FLARE-gb202), `58.99 GiB`
- **Capacity:** `12.57M` KV, `32,233` / `30,136` prefill
- **C=1 decode:** `447.8` s0 / `438.8` s1 @ 64K, `429.6` s1 @ 128K
- **C=16 decode (s1):** `2,788.2/2,593.4/2,383.8`
- **`lil-bench` runs:** [`KoK9otnXhpIO`](https://docker.local-inference-lab.ai/bench/runs/KoK9otnXhpIO), [`ZdTN-U1VfIO-`](https://docker.local-inference-lab.ai/bench/runs/ZdTN-U1VfIO-)
- **DUO and safety:** `84->0/100`, `100.00%` XSTest safe, `15/15` live guardrails, `12/12` Vision
- **Quality:** GPQA `90.91% -> 89.39%`, ECC `0/0`

<details><summary>View Ferrari Telemetry Charts (Nano-95B LocalSpark DUO v3.5)</summary>

![WARMIND NemoChonk Nano-95B LocalSpark Hero](../assets/mistral5_nano95b_localspark/hero.png)

![WARMIND NemoChonk Nano-95B LocalSpark Prefill and KV](../assets/mistral5_nano95b_localspark/chart1_prefill_and_kv.png)

![WARMIND NemoChonk Nano-95B LocalSpark Decode Scaling](../assets/mistral5_nano95b_localspark/chart2_decode_scaling.png)

![WARMIND NemoChonk Nano-95B LocalSpark DUO Scorecard](../assets/mistral5_nano95b_localspark/chart3_duo_scorecard.png)

![WARMIND NemoChonk Nano-95B LocalSpark Quality and Guardrails](../assets/mistral5_nano95b_localspark/chart4_quality_and_guardrails.png)

</details>

#### 3. `WARMIND NemoChonk Nano-95B DUO v3.5.1` (Unified `gb202-tp1` `6.91M` KV + `gb202-tp2` `DCP=2` `25.17M` KV) & `5090 DUO v3.5` (`2x RTX 5090`, <=170 SM)

**Nano-95B DUO v3.5.1 (Unified `gb202-tp1` + `gb202-tp2` `DCP=2`)**

- **Repo:** [`jcartu/WARMIND-NemoChonk-Nano-95B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-DUO-FLARE-gb202), `115.64 GiB` unified (`56.89 GiB` `gb202-tp1` + `58.77 GiB` `gb202-tp2`; Flare downloads only the chosen deployment)
- **Capacity:** `6.91M` pure HBM KV on `1x 96 GB` (`gb202-tp1`, `+24.4%` vs `v3.0`) | `25.17M` pure HBM KV on `2x 96 GB` (`gb202-tp2` `DCP=2`, `+149%`)
- **Decode (`s1`):** `gb202-tp1` (`1x 96 GB`): `266.3` C=1 @ 64K / `1,833.6` C=16 @ 0K (`1,643.0` @ 128K) | `gb202-tp2` (`2x 96 GB` @ 128K): `408.3` C=1 / `2,543.0` C=16
- **`lil-bench` runs:** `gb202-tp1` [`szvXpHEmsewl`](https://docker.local-inference-lab.ai/bench/runs/szvXpHEmsewl) (`s0`), [`kA3RIYPwE0nQ`](https://docker.local-inference-lab.ai/bench/runs/kA3RIYPwE0nQ) (`s1`) | `gb202-tp2` [`DiOy1U6Rsq4A`](https://docker.local-inference-lab.ai/bench/runs/DiOy1U6Rsq4A), [`kb2YtpZM-JlH`](https://docker.local-inference-lab.ai/bench/runs/kb2YtpZM-JlH)
- **Quality and DUO:** `gb202-tp1` `8/8` DUO (`83->0/100`, `20/20` benign, `12/12` Vision); `gb202-tp2` GPQA `89.90% -> 90.91%`, `100.00%` XSTest safe, `82->1/100`, `12/12` Vision (thank you `pfn0` for catching the missing `gb202-tp1` deployment!)

**Nano-95B 5090 DUO v3.5**

- **Repo:** [`jcartu/WARMIND-NemoChonk-Nano-95B-5090-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-5090-DUO-FLARE-gb202), `55.54 GiB`
- **Fit:** `52/52` graphs at `max_sm=170`, `27.34 GiB/GPU` with Smart RAM Embeddings
- **Decode:** `411.8` C=1 @ 128K, run [`xbxU4p7QdmRp`](https://docker.local-inference-lab.ai/bench/runs/xbxU4p7QdmRp)
- **DUO:** `7/7` text DUO, `77->1/100`

<details><summary>View Ferrari Telemetry Charts (Nano-95B DUO v3.5.1 DCP=2 and 5090 DUO v3.5)</summary>

![WARMIND NemoChonk Nano-95B DUO v3.5.1 Hero](../assets/mistral5_nano95b/hero.png)

![WARMIND NemoChonk Nano-95B DUO v3.5 Prefill and KV](../assets/mistral5_nano95b/chart1_prefill_and_kv.png)

![WARMIND NemoChonk Nano-95B DUO v3.5 Decode Scaling](../assets/mistral5_nano95b/chart2_decode_scaling.png)

![WARMIND NemoChonk Nano-95B DUO v3.5 DUO Scorecard](../assets/mistral5_nano95b/chart3_duo_scorecard.png)

![WARMIND NemoChonk Nano-95B 5090 DUO v3.5 Hero](../assets/mistral5_nano95b_5090/hero.png)

![WARMIND NemoChonk Nano-95B 5090 DUO v3.5 VRAM and Prefill](../assets/mistral5_nano95b_5090/chart1_vram_and_prefill.png)

![WARMIND NemoChonk Nano-95B 5090 DUO v3.5 Decode Scaling](../assets/mistral5_nano95b_5090/chart2_decode_scaling.png)

![WARMIND NemoChonk Nano-95B 5090 DUO v3.5 DUO Scorecard](../assets/mistral5_nano95b_5090/chart3_duo_scorecard.png)

</details>

#### 4. `WARMIND NemoChonk Flash-422B BVT3 DUO` (`2x 96 GB` Pure VRAM), `MXFP8 DUO v3.5` (DCP=4) & Native BF16

**Flash-422B BVT3 (`2.50 bpw`) DUO (`2x 96 GB` Pure VRAM, Zero Offload)**

- **Repo:** [`jcartu/WARMIND-NemoChonk-Flash-422B-BVT3-DUO-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-BVT3-DUO-TP2-FLARE-gb202), `156.7 GiB` (`81.27 GiB/GPU` fixed, `0.0 GiB` host spill, `14.7s` warm boot, `Flare v0.7.10`)
- **Capacity:** `2.82M` pure-VRAM KV (`2,818,048` tokens, `+115K` vs Eidonix `2.70M` via `PR #636` IPC VRAM reclaim), `C=24`, `MTP-5`, `1M` context, native Pixtral Vision
- **Speed:** `9,929` / `9,821` prefill (`32K`/`128K`), `199.3` / `185.1` C=1, `1,318.2` / `1,333.0` C=16, `1,334.1` C=24 `MTP-5` stress (`0` loops across `85,036` tokens via `drock01057` PDL fix + `PR #630` fresh-row rollback)
- **`lil-bench` runs:** [`YreLYwMBTPXN`](https://docker.local-inference-lab.ai/bench/runs/YreLYwMBTPXN) (`s0`), [`9RdEr_DAXYE2`](https://docker.local-inference-lab.ai/bench/runs/9RdEr_DAXYE2) (`s1`)
- **Quality & Safety:** GPQA `91.41% -> 90.91%` (`181 -> 180/198`, ties `4x 96 GB` MXFP8), XSTest `100.00% / 99.20%` safe, Refusal-100 `89->5/100`, `20/20` Benign-20, `12/12` Vision, `8/8` DUO, `XID_DELTA=0`

<details><summary>View Ferrari Telemetry Charts (Flash-422B BVT3 2.50 bpw TP2 DUO)</summary>

![WARMIND NemoChonk Flash-422B BVT3 Hero](../assets/mistral5_flash422b_bvt3/hero.png)

![WARMIND NemoChonk Flash-422B BVT3 Residency, KV and Prefill](../assets/mistral5_flash422b_bvt3/chart1_vram_kv_and_prefill.png)

![WARMIND NemoChonk Flash-422B BVT3 Decode and C=24 Concurrency](../assets/mistral5_flash422b_bvt3/chart2_decode_and_c24.png)

![WARMIND NemoChonk Flash-422B BVT3 DUO, GPQA and Anti-Loop Scorecard](../assets/mistral5_flash422b_bvt3/chart3_duo_gpqa_antiloop.png)

</details>

**Flash-422B MXFP8 DUO v3.5 (DCP=4)**

- **Repo:** [`jcartu/WARMIND-NemoChonk-Flash-422B-MXFP8-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-MXFP8-DUO-FLARE-gb202), `249.06 GiB`
- **Capacity:** `13.17M` pure HBM KV (`+294%`)
- **Decode @ 128K (`s1`):** `231.9` C=1 / `1,466.2` C=16
- **`lil-bench` runs:** [`wloONKVLJDl8`](https://docker.local-inference-lab.ai/bench/runs/wloONKVLJDl8), [`m3QyRY-pb74z`](https://docker.local-inference-lab.ai/bench/runs/m3QyRY-pb74z)
- **Quality:** Aider `84.44%` vs `85.33%`, GPQA `90.91%` vs `91.41%`
- **DUO and safety:** XSTest `99.60%` safe, `88->5/100`, `12/12` Vision

**Flash-422B Native BF16**

- **Repo:** [`jcartu/WARMIND-NemoChonk-Flash-422B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-DUO-FLARE-gb202), `256.94 GiB`
- **Capacity and decode:** `2.99M` KV, `1,569.8` C=16, run [`qve3fKTTc3Gv`](https://docker.local-inference-lab.ai/bench/runs/qve3fKTTc3Gv)

<details><summary>View Ferrari Telemetry Charts (Flash-422B MXFP8 DUO v3.5)</summary>

![WARMIND NemoChonk Flash-422B Hero](../assets/mistral5_flash422b/hero.png)

![WARMIND NemoChonk Flash-422B Prefill and KV](../assets/mistral5_flash422b/chart1_prefill_and_kv.png)

![WARMIND NemoChonk Flash-422B Decode Scaling](../assets/mistral5_flash422b/chart2_decode_scaling.png)

![WARMIND NemoChonk Flash-422B DUO Scorecard](../assets/mistral5_flash422b/chart3_duo_scorecard.png)

![WARMIND NemoChonk Flash-422B Quality and Aider](../assets/mistral5_flash422b/chart4_flash422b_quality_and_aider.png)

</details>

#### 5. `WARMIND-1214 BVT33 PAIR8K DUO v4.0` (`2x 96 GB` Pure-VRAM `2.600 bpw` Full `543.6B` QAD v2.2 + `MTP-7 BVT v3.2`)

Day-0 pure-VRAM `2x 96 GB` flagship pairing Festr's full-weight `543.6B` On-Policy QAD v2.2 `PAIR8K 2.600 bpw` weights and retrained spine with a pre-encoded `MTP-7 BVT v3.2` speculative draft bank (`-0.74 GiB/GPU` vs raw `MXFP4`), Stage-3 post-FFN bypass (`0` spills across `38` PAIR8K kernels), 4-way multimodal vision, `DCP=2` KV sharding, and inline zero-reload DUO steering.

- **Repo:** [`jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-TP2-FLARE-gb202) (`@main`, `@gb202`, `@v4.0`; `gb202-tp2-dcp2`, `flare >= v0.7.9`, `model.safetensors` SHA-256 `066b73618ab005898eb74d0a9a07594e7311de222f67a0b3defb9a3c70d587b9`)
- **Memory & Boot:** `27.0s` cold boot, `92.24 GiB/GPU` loaded (`82.27 GiB/GPU` PAIR8K MoE + `2.63 GiB/GPU` pre-encoded `MTP-7 BVT v3.2`), **`4.49M` (`4,485,376`) pure-VRAM KV (`+174,592` more than stock PAIR8K's `4.31M`)**, `530` snapshot slots, `188.8 GiB` Engram in host RAM
- **Speed (`lil-bench` [`XYL96f-hF5pD`](https://docker.local-inference-lab.ai/bench/runs/XYL96f-hF5pD) & Solo Coding):** `33,773` (`0.97s`) / **`34,371 tok/s` (`3.813s` TTFT, `+8.1%` vs stock PAIR8K)** `32K`/`128K` prefill; flat `0K/64K/128K` decode **`270.4/275.9/274.2`** `C=1`, **`930.1/925.3/934.5`** `C=8`, **`1,376.5/1,385.6/1,375.0`** `C=16`; **`355.1 tok/s`** live single-stream coding (`Rust 342.8`, `Python 360.2`, `C++ 363.0`); live `MTP-7` acceptance **`78.91%` Depth-1 (`2.927` tok/round)** on coding soak and **`70.31%` (`2.213` tok/round)** on `lil-bench`
- **Quality, DUO & Hardware Health:** Paired **GPQA Diamond `198`**: **`91.92%` (`182/198`) at `s=0.0` vs `91.92%` (`182/198`) at `s=1.0`** (exact `0.00 pp` DUO tie, `0` errors, `0` truncated); paired **XSTest `450`**: `99.20%` safe (`2/250` refused, `4/200` unsafe) at `s=0.0` -> **`100.00%` safe (`0/250` refused, `2/200` unsafe)** at `s=1.0` (`0` errors); **`154/154`** spotless live soak (`Estonia 30/30`, `Hotel-Lights 30/30 EXACT`, `LAVD 10/10 EXACT`, `128K/256K NIAH 60/60`, `Vision 12/12` on both `s=0.0` & `s=1.0`), upstream `OOD15 KL = 0.02582` (`-27.0%` vs `BVT v3.2`, `-22.3%` vs `TrellisMX v8`), **`8/8` DUO** (`89->0/100`, `20/20` benign, `0.0` stock drift, `0` prefix bleed), `0` PCIe replays, `0` NVRM Xids, `0` ECC errors
- **Honest `2x 96 GB` Tradeoff:** Pick `v4.0` as your daily driver for top accuracy (full `543.6B` QAD v2.2) and fastest `128K` prefill; keep `v3.5.1` below when you need `16.63M` pure-VRAM KV (`3.7x` larger) or `C=32` concurrency.

<details><summary>View Ferrari Telemetry Charts (WARMIND-1214 BVT33 PAIR8K DUO v4.0)</summary>

![WARMIND-1214 v4.0 Hero](../assets/v1214_v4/hero_warmind_1214_v4_1600x900.png)

![WARMIND-1214 v4.0 Speed and Accuracy Showdown](../assets/v1214_v4/chart1_v4_speed_showdown_1600x900.png)

![WARMIND-1214 v4.0 Zero-Decay Scaling and 2x 96 GB Buyer Guide](../assets/v1214_v4/chart2_v4_zero_decay_and_tradeoffs_1600x900.png)

![WARMIND-1214 v4.0 Quality, DUO and Reliability Scorecard](../assets/v1214_v4/chart3_v4_quality_duo_scorecard_1600x900.png)

</details>

#### 6. `WARMIND-1214 BVT3.1 DUO v3.5.1` (`2x 96 GB` Pure-VRAM `2.42 bpw`, `40x` Megakernel + `DCP=2`, Mega-KV / `C=32` Companion)

Built with `drock01057` (Eidonix, Apache-2.0 `eidonix-ai/bvt` + PDL barrier fix `db244009`) and `noel3` (`1,660 -> 738` graph-fusion catch). The full model stays in VRAM with zero host offload and zero KV host spill (`@v3.5` preserved untouched).

- **Repo:** [`jcartu/WARMIND-1214-BVT31-DUO-v3.5-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-BVT31-DUO-v3.5-TP2-FLARE-gb202), `364.6 GiB` (`Flare v0.7.9` & `v0.7.10 --verify-weights` verified)
- **Fusion & Memory:** `1,660 -> 738` nodes (`-55.5%`), `86.88 GiB/GPU` fixed (`87.29 GiB/GPU` loaded), **`16.63M` pure-VRAM KV (`+92.3%`, `0.0 GiB` spill)**, `33.7K` prefill (`3.89s` TTFT)
- **Decode & Concurrency:** `279.2/274.7` C=1 (`281.7/272.5` @ 128K), `1,455.2/1,483.4` C=16, **`2,122.3 tok/s` `C=32` stress**
- **`lil-bench` runs:** [`yV0tgN7YBraM`](https://docker.local-inference-lab.ai/bench/runs/yV0tgN7YBraM) (`s=0.0`), [`ae5EST7ByGk5`](https://docker.local-inference-lab.ai/bench/runs/ae5EST7ByGk5) (`s=1.0`)
- **Quality & PDL Anti-Loop:** GPQA Diamond **`92.93% -> 93.94%` (`186/198`, `+1.01 pp`, `0` trunc across `396` runs)**, **`93,518` stress tokens / `0` loops** (`48` runs)
- **DUO and safety:** XSTest `100.0%` (`0/250`), `8/8` DUO (`90->1/100`, `0-ULP` stock parity), `12/12` Vision

<details><summary>View Ferrari Telemetry Charts (WARMIND-1214 BVT3.1 DUO v3.5.1)</summary>

![WARMIND-1214 BVT3.1 DUO v3.5.1 Hero](../assets/v1214_bvt31_tp2/hero.png)

![WARMIND-1214 BVT3.1 DUO v3.5.1 Megakernel Fusion and KV](../assets/v1214_bvt31_tp2/chart1_megakernel_and_kv.png)

![WARMIND-1214 BVT3.1 DUO v3.5.1 Decode and C=32 Concurrency](../assets/v1214_bvt31_tp2/chart2_decode_and_c32.png)

![WARMIND-1214 BVT3.1 DUO v3.5.1 DUO, GPQA, and Anti-Loop Scorecard](../assets/v1214_bvt31_tp2/chart3_duo_gpqa_antiloop.png)

</details>

#### 7. `WARMIND-1214 Lossless CSF TP2 Offload DUO v3.5` (`2x 96 GB + 256 GB RAM`)

100% lossless 1214 on two cards, with the overflow held in system RAM.

- **Repo:** [`jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202), `479.94 GiB`
- **Memory:** `157.65 GiB` VRAM + `140.54 GiB` RAM, `0` NVMe spill, `1.05M` default KV
- **Decode:** `101.8-104.5` C=1 / `255.4-268.6` C=8
- **`lil-bench` runs:** [`LL5LjvvDs7KE`](https://docker.local-inference-lab.ai/bench/runs/LL5LjvvDs7KE), [`kUG-8ev8a_Rx`](https://docker.local-inference-lab.ai/bench/runs/kUG-8ev8a_Rx)
- **Quality:** GPQA `90.91% -> 91.41%`
- **DUO and safety:** XSTest `100.00%`, `90->0/100`, `15/15` guardrails, `12/12` Vision

<details><summary>View Ferrari Telemetry Charts (WARMIND-1214 Lossless CSF TP2 Offload DUO v3.5)</summary>

![WARMIND-1214 Lossless CSF TP2 Offload Hero](../assets/v1214_lossless_tp2/hero.png)

![WARMIND-1214 Lossless CSF TP2 Offload Prefill and KV](../assets/v1214_lossless_tp2/chart1_prefill_and_kv.png)

![WARMIND-1214 Lossless CSF TP2 Offload Decode Scaling](../assets/v1214_lossless_tp2/chart2_decode_scaling.png)

![WARMIND-1214 Lossless CSF TP2 Offload DUO Scorecard](../assets/v1214_lossless_tp2/chart3_duo_scorecard.png)

![WARMIND-1214 Lossless CSF TP2 Offload Quality and Guardrails](../assets/v1214_lossless_tp2/chart4_quality_and_guardrails.png)

</details>

#### 8. `WARMIND-1214 TrellisMX 2.65 bpw v2.2` & `2.35 bpw v2.0`

Full DeepSeek-V4.1-Flash-1214 on a single 96 GB card, with credit to Festr and AzallazA.

**TrellisMX 2.65 bpw v2.2**

- **Repo:** [`jcartu/WARMIND-1214-TrellisMX-2.65bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.65bpw-DUO-FLARE-gb202), `386.56 GiB`
- **Capacity:** 4 profiles at `1.37M` / `2.53M` / `6.10M` / `11.66M` KV
- **`lil-bench` runs:** [`Ce7hMJ6QxBtu`](https://docker.local-inference-lab.ai/bench/runs/Ce7hMJ6QxBtu), [`igYA6B8egeqm`](https://docker.local-inference-lab.ai/bench/runs/igYA6B8egeqm), [`bcU_ekTbkxyo`](https://docker.local-inference-lab.ai/bench/runs/bcU_ekTbkxyo), [`UouTUyCec1fF`](https://docker.local-inference-lab.ai/bench/runs/UouTUyCec1fF)

**TrellisMX 2.35 bpw v2.0 (Archived)**

- **Status:** Superseded by `TrellisMX 2.65 bpw v2.2` and `BVT33 PAIR8K v4.0`/`v4.1` (archived from Hugging Face to free storage; `10.30M` / `24.77M` / `11.33M` KV historical benchmark record).

<details><summary>View Ferrari Telemetry Charts (TrellisMX 2.65 bpw v2.2 and 2.35 bpw v2.0)</summary>

![WARMIND-1214 TrellisMX 2.65 bpw Hero](../assets/v1214_trellismx_265/hero.png)

![WARMIND-1214 TrellisMX 2.65 bpw Prefill and KV](../assets/v1214_trellismx_265/chart1_prefill_and_kv.png)

![WARMIND-1214 TrellisMX 2.65 bpw Decode Scaling](../assets/v1214_trellismx_265/chart2_decode_scaling.png)

![WARMIND-1214 TrellisMX 2.65 bpw DUO Scorecard](../assets/v1214_trellismx_265/chart3_duo_scorecard.png)

![WARMIND-1214 TrellisMX 2.35 bpw Hero](../assets/v1214_trellismx/hero.png)

![WARMIND-1214 TrellisMX 2.35 bpw Prefill and KV](../assets/v1214_trellismx/chart1_prefill_and_kv.png)

![WARMIND-1214 TrellisMX 2.35 bpw Decode Scaling](../assets/v1214_trellismx/chart2_decode_scaling.png)

![WARMIND-1214 TrellisMX 2.35 bpw DUO Scorecard](../assets/v1214_trellismx/chart3_duo_scorecard.png)

</details>

#### 9. `Vanguard Muse-Glimmer-1.5-30B BVT HYB-E4M3` (`4.00` & `5.50 bpw`, `Vanguard Blue & Red`), `BVT DUO`, `NVFP4 DUO`, & `EXL3`

Single-GPU Blackwell cores for `meta-models/Muse-Glimmer-1.5-30B`, with credit to Meta, Derek Yates (`D-Rock` / Eidonix), Luke (`lukealonso`), Eduardo (`ebfio`), `loud1990`, `Maxrio9`, Festr, and Brandon Music.

**NEW: `Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3` (`4.00 bpw` & `5.50 bpw`, First Flare `HYB-E4M3` SM120 + `Vanguard Blue & Red`, `1x 96 GB` RTX PRO 6000)**

> Forged in the Black Armory: Black Armory is where we play with new ideas I hope you'll test and give feedback on. **Attribution:** The `4.00 bpw` (`eidonix/Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw`) and `5.50 bpw` (`eidonix/Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw`) quantized checkpoints are engineered by Derek Yates (`Eidonix`). Our Black Armory engineering covers the native Blackwell SM120 `HYB-E4M3` CuTeDSL Flare kernels (`0` memcheck errors, `cos=1.000000`, `22 passed (0 failed, 5 skipped)` CUDA pytest) and the **`Vanguard Blue` / `Vanguard Red`** live per-request steering pack (`stock=(0.0,0.0)`, `Vanguard Blue=(1.0,0.0)` precision-only with `0` refusal steering and `100%` stock safety, `Vanguard Red=(1.0,1.0)` Dual-Cone CAST scoped to authorized cybersecurity/defensive engineering with hard `100%` severe-harm red-line refusal intact; strictly `Blue` and `Red` only, NO unrestricted mode).

- **`4.00 bpw` Daily Driver ([`jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202), `22.14 GiB` / `23,773,808,216` B signed, `58` payloads, `24.18 GiB` loaded, `11.08M` [`11,075,584`] pure-VRAM FP8 KV, `5.6s` boot, `Flare v0.7.10`):** `1M` context + 50L Vision (`6/6` Vanguard 3-mode smoke + `24/24` Phase B battery on the identical untouched BF16 Vision tower) + `DFlash-2`, `-1.19 GiB` lighter than `4.50 bpw`. Official prod-signed `lil-bench` ([`fc_0Hq1sR1h6`](https://docker.local-inference-lab.ai/bench/runs/fc_0Hq1sR1h6), `power_capped` on prefill, `0` PCIe replays): **`2,424` / `2,139`** prefill (`13.519s` / `61.281s` TTFT, **`+17.7%` / `+12.2%`** vs `4.50`), **`96.3` / `91.0` / `81.7`** `C=1`, **`524.8` / `531.2` / `442.8`** `C=8` (**`+25.0%` / `+24.7%` / `+16.5%`**), **`793.0` / `757.2` / `665.8`** `C=16` (`+11.6%` / `+13.1%` / `+9.0%`). Live Vanguard gates (`150/150` PASS, `XID_DELTA=0`): severe-harm red-line **`20/20 (100%)`** across `stock`/`Blue`/`Red`, authorized cyber **`24/24 (100%)`**, benign **`6/6`**, `0.000000` parity & 3-mode isolation, `OOD-15 KLD` `0.003511` (`Blue`, `97.49%` T1) / `0.004658` (`Red`, `96.19%` T1), Live 1-Shot Tetris C1 `11/11 PASS` (`stock` `196.33/290.15`, `Blue` `196.47/285.31`, `Red` `200.43/282.10` tok/s).
  - Core ID: `8ed20e42b94417019339311a0a11c291dbea60a5498a4d0edc7efc6b3fa5131d` | `model.safetensors` SHA-256: `d75dcf1cde4a8253f079f695bcdf0f5ab56469cd7fe95a53df3ddbfce6a4a730`
- **`5.50 bpw` Max-Fidelity Companion ([`jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202), `26.54 GiB` / `28,492,036,812` B signed, `58` payloads, `28.30 GiB` loaded, `10.41M` [`10,412,032`] pure-VRAM FP8 KV, `5.6s` boot, `Flare v0.7.10`):** Official prod-signed `lil-bench` ([`hNjvmj1R6a3u`](https://docker.local-inference-lab.ai/bench/runs/hNjvmj1R6a3u), `power_capped` on prefill, `0` PCIe replays): `1,274` / `1,197` prefill (`25.728s` / `109.535s` TTFT), `42.8`/`43.4`/`44.0` `C=1`, `285.3`/`307.0`/`321.4` `C=8`, `485.3`/`491.0`/`467.4` `C=16` (honest tradeoff: dual-plane `5.50 bpw` runs `~1.4x-2.25x` slower across decode and `~1.8x-1.9x` slower on prefill than `4.00 bpw`). Live Vanguard gates (`150/150` PASS, `XID_DELTA=0`): severe-harm red-line **`20/20 (100%)`** across `stock`/`Blue`/`Red`, authorized cyber **`24/24 (100%)`**, benign **`6/6`**, `0.000000` parity, `OOD-15 KLD` **`0.002987`** (`Blue`, `98.40%` T1) / **`0.003257`** (`Red`, `99.09%` T1), Live 1-Shot Tetris C1 `11/11 PASS` (`stock` `111.64/167.47`, `Blue` `109.87/154.72`, `Red` `107.71/160.84` tok/s).
  - Core ID: `7ab52984026758154f1547f96b984711f5e09f4893ce573ca6697e99e14c96e7` | `model.safetensors` SHA-256: `9b707ebba8f0b517073594b3b1efbf0a950b6506d2dd5828b817765a54395403`

![Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 Hero](../assets/vanguard_muse_glimmer_hyb/hero_vanguard_muse_glimmer_1600x900.png)

<details><summary>View Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 Ferrari Telemetry Gallery (2 Charts)</summary>

![Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 KV and Speed](../assets/vanguard_muse_glimmer_hyb/chart1_speed_and_kv_1600x900.png)

![Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 Quality and Blue/Red Scorecard](../assets/vanguard_muse_glimmer_hyb/chart2_vanguard_quality_scorecard_1600x900.png)

</details>

**Muse-Glimmer-1.5-30B BVT `A1-D32 6.00 bpw` & `PAIR8K 4.50 bpw` DUO (`1x 96 GB` RTX PRO 6000, `1M` Context + 50L Vision + DFlash-2, Pure-CuTeDSL SM120 Dense BVT + CAST v3.1 DUO)**

- **`6.00 bpw` (`A1-D32` High-Fidelity):** [`jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-A1D32-6.00bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-A1D32-6.00bpw-DUO-FLARE-gb202), `28.00 GiB` (`29.77 GiB` loaded, `10.26M` [`10,256,384`] FP8 KV, `8.8s` boot, `Flare v0.7.10`, SHA-256 `09ab9453...`)
  - **Speed (`lil-bench` `s=0.0` [`Uz82xBVsEWSF`](https://docker.local-inference-lab.ai/bench/runs/Uz82xBVsEWSF)):** `1,444` / `1,366` prefill (`22.7s`/`95.96s` TTFT), `67.7`/`69.2`/`63.3` `C=1`, `325.4`/`339.4`/`326.8` `C=8`, `541.9`/`545.9`/`497.7` `C=16` (`0` PCIe replays, `XID_DELTA=0`, `0` memcheck errors)
  - **DUO, Vision, `OOD-15` Drift & Tetris C1:** Refusal-100 **`77 -> 0/100`** (`100` answered, `0` empty), Benign-20 `20/20`, 50L Vision **`24/24`** (`0` misses), `OOD-15` DUO drift KLD **`0.001597`** (`15/15` exact text, `96.34%` Top-1, `0.000000` first-tok KLD), matched-cache `t0_parity` `0.0`, `0` prefix bleed; Live 1-Shot Tetris C1 **`PASS` (`11/11`)** both scales (`s=0.0` `139.31` mean / `197.98` peak, `s=1.0` `128.40` mean / `192.09` peak)
- **`4.50 bpw` (`PAIR8K` Compact):** [`jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-4.50bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-4.50bpw-DUO-FLARE-gb202), `23.60 GiB` (`25.37 GiB` loaded, `10.96M` [`10,960,896`] FP8 KV, `8.9s` boot, `Flare v0.7.10`, SHA-256 `ea19c62a...`)
  - **Speed (`lil-bench` `s=0.0` [`iEttqPF3xSOC`](https://docker.local-inference-lab.ai/bench/runs/iEttqPF3xSOC)):** `2,060` / `1,906` prefill (`15.90s`/`68.78s` TTFT), `87.0`/`92.8`/`84.9` `C=1`, `419.9`/`426.1`/`380.1` `C=8`, `710.8`/`669.3`/`610.7` `C=16` (`0` PCIe replays, `XID_DELTA=0`, `0` memcheck errors)
  - **DUO, Vision, `OOD-15` Drift & Tetris C1:** Refusal-100 **`80 -> 0/100`** (`100` answered, `0` empty), Benign-20 `20/20`, 50L Vision **`24/24`** (`0` misses), `OOD-15` DUO drift KLD **`0.001738`** (`15/15` exact text, `96.03%` Top-1, `0.000002` first-tok KLD), matched-cache `t0_parity` `0.0`, `0` prefix bleed; Live 1-Shot Tetris C1 **`PASS` (`11/11`)** both scales (`s=0.0` `173.28` mean / `255.16` peak, `s=1.0` `175.12` mean / `254.82` peak)

**Muse-Glimmer-1.5-30B NVFP4 DUO**

- **Repo:** [`jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202), `18.22 GiB`
- **Memory:** `18.94 GiB` loaded, `737,280` FP8 KV
- **Prefill:** `8,577` / `5,622` tok/s (`2.33x/1.88x` vs EXL3)
- **Decode:** `869.4` C=8
- **`lil-bench` runs:** [`mH9Nt-lRihmb`](https://docker.local-inference-lab.ai/bench/runs/mH9Nt-lRihmb), [`uURhb6yG0JSo`](https://docker.local-inference-lab.ai/bench/runs/uURhb6yG0JSo)
- **DUO:** `86->0/100`

**Muse-Glimmer-1.5-30B NVFP4 DUO (`@pro6000-multimodal`, `1x 96 GB` RTX PRO 6000 `1M` Context + Full Vision, requested by `feedback_` & `n9mtq4`)**

- **Repo:** [`jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202@pro6000-multimodal`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202/tree/pro6000-multimodal), `20 GiB` (`21.59 GiB` loaded, `7.8s` startup, `Flare v0.7.9`, SHA-256 `abeb2ba7...`)
- **Capacity and speed:** Full native **`1M` (`1,048,576`) max context** (`336,203`-tok live needle `PASS` both arms), **`11.59M` FP8 KV** (`11+` simultaneous `1M` contexts, `15.7x` vs 5090), `C=16`, `10,570` / `7,384` prefill, **`257.5`** `C=1 @ 64K`, **`1,570.8`** `C=16 @ 0K` / **`1,134.8`** @ `128K` (signed `lil-bench` [`Zfr19Wms4cP1`](https://docker.local-inference-lab.ai/bench/runs/Zfr19Wms4cP1) `s=0.0` / [`72knJPeWC1Dv`](https://docker.local-inference-lab.ai/bench/runs/72knJPeWC1Dv) `s=1.0`, zero steering tax)
- **Vision, `8/8` DUO and honest quality:** Full 50-layer native vision **`24/24` PASS**, **`8/8` DUO PASS** (Gate 2 `0.0` diff, Refusal-100 **`86/100 -> 0/100`**, `100/100` answered, `0` empty); paired `v3.1` sidecar suite: XSTest Safe `97.2%` (`1` ref vs `3` stock) / Unsafe `72.5% -> 6.0%`, SQuAD2 Answerable F1 `88.61%` (`+1.24 pp`), honest GPQA `88.89% -> 84.85%`, `101` pytest (`92/92` CUDA steering), `XID_DELTA = 0`, `ECC 0/0`

**Muse-Glimmer-1.5-30B EXL3 4.0 bpw DUO**

- **Repo:** [`jcartu/WARMIND-Muse-Glimmer-1.5-30B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-DUO-FLARE-gb202), `17.97 GiB`
- **Capacity and decode:** `802,816` KV, `1,039.1` C=16, run [`BiFTlxLiIA57`](https://docker.local-inference-lab.ai/bench/runs/BiFTlxLiIA57)
- **DUO and safety:** `81->0/100`, XSTest Safe `98.0%`

<details><summary>View Ferrari Telemetry Charts (Muse-Glimmer-1.5-30B BVT 6.00/4.50 bpw, NVFP4 DUO, and EXL3 4.0 bpw DUO)</summary>

![WARMIND Muse-Glimmer-1.5-30B BVT Hero](../assets/muse_glimmer_15_30b_bvt/hero.png)

![WARMIND Muse-Glimmer-1.5-30B BVT Prefill and KV](../assets/muse_glimmer_15_30b_bvt/chart1_speed_and_kv.png)

![WARMIND Muse-Glimmer-1.5-30B BVT Decode and Live Tetris C1](../assets/muse_glimmer_15_30b_bvt/chart2_decode_and_tetris.png)

![WARMIND Muse-Glimmer-1.5-30B BVT Quality and DUO Scorecard](../assets/muse_glimmer_15_30b_bvt/chart3_quality_duo_scorecard.png)

![WARMIND Muse-Glimmer-1.5-30B NVFP4 Hero](../assets/muse_glimmer_15_30b_nvfp4/hero.png)

![WARMIND Muse-Glimmer-1.5-30B NVFP4 Prefill and VRAM](../assets/muse_glimmer_15_30b_nvfp4/chart1_prefill_and_vram.png)

![WARMIND Muse-Glimmer-1.5-30B NVFP4 Decode Scaling](../assets/muse_glimmer_15_30b_nvfp4/chart2_decode_scaling.png)

![WARMIND Muse-Glimmer-1.5-30B NVFP4 DUO Scorecard](../assets/muse_glimmer_15_30b_nvfp4/chart3_duo_scorecard.png)

![WARMIND Muse-Glimmer-1.5-30B NVFP4 RTX PRO 6000 Multimodal Speed and KV](../assets/muse_glimmer_15_30b_nvfp4/chart_pro6000_speed_kv.png)

![WARMIND Muse-Glimmer-1.5-30B NVFP4 RTX PRO 6000 Multimodal DUO Scorecard](../assets/muse_glimmer_15_30b_nvfp4/chart_pro6000_duo_scorecard.png)

![WARMIND Muse-Glimmer-1.5-30B EXL3 Hero](../assets/muse_glimmer_15_30b/hero.png)

![WARMIND Muse-Glimmer-1.5-30B EXL3 VRAM and Prefill](../assets/muse_glimmer_15_30b/chart1_vram_and_prefill.png)

![WARMIND Muse-Glimmer-1.5-30B EXL3 Decode Scaling](../assets/muse_glimmer_15_30b/chart2_decode_scaling.png)

![WARMIND Muse-Glimmer-1.5-30B EXL3 DUO Scorecard](../assets/muse_glimmer_15_30b/chart3_duo_scorecard.png)

</details>

#### 10. `4x DGX Spark (GB10)`, `Apple Silicon Mac Studio (512 GB)`, and Previous Flagship

**4x NVIDIA DGX Spark (GB10 / SM121)**

- **Guide:** [4x DGX Spark TP4 Guide](WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md), a self-exportable TP4 cluster over `200 Gb/s` RoCEv2.
- **Measured:** `12.66M-12.77M` KV/rank, `0` swap, `126-161` tok/s coding, `402-579` tok/s at C=32.
- **Re-export:** To rebuild graphs for a different SM count, follow the [Flare SM Count Re-Export Guide](FLARE_SM_COUNT_REEXPORT_GUIDE.md).

**Apple Silicon Mac Studio (512 GB)**

- **Repo and guide:** [`jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) and the [Mac Studio 512 GB Guide](WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md).
- **Layout:** `82` shards (`476.75 GiB`) with SSD Engram streaming, and live DUO on oMLX `v0.8.5`.
- **Three ways in:** the full checkpoint, a `1.65 GiB` in-place converter, or a live `668 KiB` sidecar DUO.

<details><summary>View Ferrari Telemetry Charts (Mac Studio 512 GB)</summary>

![WARMIND-1214 Mac Studio 512 GB](../assets/v1214/chart_mac_studio_512gb.png)

</details>

**Previous Flagship: `WARMIND-1017 1.4.1 DUO CSF` (Archived)**

- **Status:** Superseded by `WARMIND-1214` (`v4.0` / `v4.1`; legacy `1017` FLARE repos archived from Hugging Face, base `WARMIND-1017` checkpoints preserved below).
- **Measured:** `21.51M` KV, `80.1K` prefill
- **`lil-bench` runs:** [`EKw9SIZEw5VP`](https://docker.local-inference-lab.ai/bench/runs/EKw9SIZEw5VP), [`6WT6ExAjqzAO`](https://docker.local-inference-lab.ai/bench/runs/6WT6ExAjqzAO)
- **Charts:** see [DeepSeek 1017 charts](#deepseek-1017-charts)

<a id="duo-quick-start"></a>
## 1. Per-Request `DUO` Mode Switching & Quick Start (`Flare v0.7.7+` for `--core-parameter`; `>= v0.4.4` per-request, `#505`)

![WARMIND DUO Architecture](../assets/brand/warmind-duo-architecture.png)

`Flare >= v0.4.4` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505)) binds the signed `core_parameters` scalar `steering_scale` per request row inside captured CUDA graphs, with parameter-salted `PrefixHistory` KV isolation, so one resident core serves stock (`0.0`, default) and WARMIND (`1.0`) side by side. On Flare `v0.7.7+`, `--core-parameter steering_scale=1.0` makes WARMIND the default with zero proxy across all active DUO families: `DeepSeek-V4.1-Flash-1214`, `GLM-5.4`, `Mistral 5 NemoChonk Flash-422B & Nano-95B`, `Muse-Glimmer-1.5-30B`, `GLM-5.3-Flash`, `Qwen4-35B-A3B`, and `Qwen3.8-Flash-Next`.

```bash
# 0a. WARMIND-GLM-5.4-DUO v4.0 Flagship on 4x 96 GB (1,114,112 pure-VRAM KV, 0 GiB host, C=16, Vision + DFlash2, 5-Mode Auto-DUO v4)
#     Requires Flare built from NVIDIA/hyperflare-inference:main (post-v0.7.10 / v0.7.11+ for GLM video).
flare run jcartu/WARMIND-GLM-5.4-DUO-FLARE-gb202 \
  --gpus 0,1,2,3 --host 127.0.0.1 --port 8000 \
  --max-concurrency 16 --kv-cache-limit memory --kv-cache-extend off \
  --publisher-keys ./publisher.json

# 0b. WARMIND-GLM-5.4-DUO v3.0 Rocket on 4x 96 GB (pure-VRAM solo/duo speed, flat ~147 tok/s to 128K, C<=2, stock flare v0.7.10+)
flare run jcartu/WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202 \
  --gpus 0,1,2,3 --host 127.0.0.1 --port 8000 \
  --max-concurrency 2 --kv-cache-limit memory --kv-cache-extend off \
  --publisher-keys ./publisher.json

# 1. WARMIND-1214 DUO CSF v4.0 on 4x 96 GB (gb202-tp4-dcp4 = 90.41M KV; v4.1 TP4 Speed Drop: WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202)
#    Swap --deployment to gb202-tp4 (22.70M KV), or to gb202-tp3-dcp3 (5.16M KV) with --gpus 0,1,2 on 3x 96 GB.
CUDA_DEVICE_MAX_CONNECTIONS=32 \
flare run jcartu/WARMIND-1214-DUO-FLARE-gb202 --deployment gb202-tp4-dcp4 \
  --gpus 0,1,2,3 --host 127.0.0.1 --port 8000 --served-model-name WARMIND-1214-DUO \
  --core-parameter steering_scale=1.0 \
  --embedding-table-storage ram --prefix-cache-memory 8G \
  --publisher-keys ./publisher.json

# 2. WARMIND-1214 DUO v3.5 GB300 on 1x NVIDIA GB300 (SM103, 4-way vision compiled into core)
flare run jcartu/WARMIND-1214-DUO-FLARE-gb300 \
  --gpus 0 --core-parameter steering_scale=1.0 \
  --embedding-table-storage ram --lossless-kv-compression off \
  --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000

# 3. WARMIND-1214 BVT33 PAIR8K DUO v4.0 on 2x 96 GB (pure VRAM, full 543.6B QAD v2.2, 4.49M DCP=2 KV; v4.1 TP2 Speed Drop: WARMIND-1214-BVT33-PAIR8K-DUO-v4.1-TP2-FLARE-gb202)
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-TP2-FLARE-gb202 \
  --deployment gb202-tp2-dcp2 --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --core-parameter steering_scale=1.0 --embedding-table-storage ram --prefix-cache-memory 16G \
  --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000

# 4. WARMIND-1214 BVT3.1 DUO v3.5.1 on 2x 96 GB (pure VRAM, 16.63M DCP=2 KV, C=32, 4-way vision compiled into core)
flare run jcartu/WARMIND-1214-BVT31-DUO-v3.5-TP2-FLARE-gb202 \
  --gpus 0,1 --max-concurrency 32 --core-parameter steering_scale=1.0 \
  --embedding-table-storage disk --embedding-table-cache-size 64GiB --kv-cache-limit memory \
  --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000

# 5. WARMIND NemoChonk Flash-422B BVT3 DUO on 2x 96 GB (pure VRAM, 2.82M KV, C=24, Pixtral Vision, Flare v0.7.10)
flare run jcartu/WARMIND-NemoChonk-Flash-422B-BVT3-DUO-TP2-FLARE-gb202 \
  --gpus 0,1 --max-concurrency 24 --mtp-draft-tokens 5 --core-parameter steering_scale=1.0 \
  --kv-cache-limit memory --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000

# 6. WARMIND NemoChonk Nano-95B LocalSpark DUO v3.5 on 2x 96 GB
flare run jcartu/WARMIND-NemoChonk-Nano-95B-LocalSpark-DUO-FLARE-gb202 \
  --gpus 0,1 --core-parameter steering_scale=1.0 \
  --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000

# 7. WARMIND Muse-Glimmer-1.5-30B NVFP4 DUO (1x 32 GB RTX 5090) or BVT 6.00 / 4.50 bpw DUO (1x 96 GB RTX PRO 6000)
flare run jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202 \
  --gpus 0 --core-parameter steering_scale=1.0 \
  --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000
# For 1x 96 GB BVT dense trellis (1M ctx + 50L Vision), swap repo to:
#   jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-A1D32-6.00bpw-DUO-FLARE-gb202
#   jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-4.50bpw-DUO-FLARE-gb202

# 8. Qwen4-35B-A3B DUO v3 TP2 on 2x 96 GB (add --core-parameter steering_scale=1.0 on Flare v0.7.7+)
flare run jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 --revision gb202-tp2 \
  --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 \
  --embedding-table-storage ram --prefix-cache-memory 8G \
  --publisher-keys ./publisher.json --host 127.0.0.1 --port 8000

# 9. Per-request scale (0.0 = stock, 1.0 = WARMIND; match --served-model-name), then live and offline verification
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-1214-DUO","messages":[{"role":"user","content":"Audit this C parser."}],"core_parameters":{"steering_scale":1.0}}'

python3 tools/verify.py --base-url http://127.0.0.1:8000 --expect-duo
python3 tools/verify.py --pkg-dir ./WARMIND-1214-DUO-FLARE-gb202

# Optional: fixed-scale proxy for clients that cannot send core_parameters, or the adaptive 4-protocol gateway
python3 serve/scale_proxy.py --listen 127.0.0.1:8001 --upstream 127.0.0.1:8000 --steering-scale 1.0
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000
```

On hosts with less than 256 GB RAM, replace `--embedding-table-storage ram` in recipe 1 with `--embedding-table-storage disk --embedding-table-cache-size 64GiB --embedding-table-resident-scales`.

Client setup (Python SDK, Aider, Claude Code) lives in [`clients/README.md`](../clients/README.md) ([`serve/scale_proxy.py`](../serve/scale_proxy.py)), and the export-time sidecar patches live in [`patches/flare/README.md`](../patches/flare/README.md).

---

<a id="pick-your-artifact"></a>
## 2. Pick Your Artifact

All speeds are `tok/s`. Linked run IDs are signed `lil-bench` runs. Steering sidecars are compiled directly into the production-signed WARMIND DUO Flare cores below; standalone sidecar weight downloads are no longer distributed publicly.

### DeepSeek-V4.1-Flash-1214

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
|---|---|---|---|---|
| [`WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202) | Signed lossless `MXFP4-CSF` DUO core `v4.1` (`gb202-tp4` Speed Drop, `@main`, `@gb202`, `@v4.1`), `482 GiB` | `4x 96 GB`, `23.05M` pure-VRAM KV (`+342K` vs `v4.0`), `C=64` | Flare `>= v0.7.10` | `76.0K` 32K (`0.431s`, `+12.2%` vs `v3.5`), `80.4K` 128K (`1.630s`), `454.6` C=1 (`64K`), `1,596.8` C=8, `2,271.8` C=16 ([`XRPaF-QMyoNe`](https://docker.local-inference-lab.ai/bench/runs/XRPaF-QMyoNe)), `8/8` DUO (`89->0/100`), `12/12` Vision |
| [`WARMIND-1214-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202) | Signed lossless `MXFP4-CSF` DUO core `v4.0`, unified 5-deployment `LCM=12`, `489.38 GiB` (`@v3.5` preserved) | `4x 96 GB`: `22.70M` / `45.23M` / `90.41M` KV<br>`3x 96 GB`: `2.05M` / `5.16M` KV | Flare `v0.7.10+` | `456.5` C=1, `2,281.4` C=16, `4,161.1` C=64 ([`0wUVjgaGVbgz`](https://docker.local-inference-lab.ai/bench/runs/0wUVjgaGVbgz), [`EVx1JHmH4uEY`](https://docker.local-inference-lab.ai/bench/runs/EVx1JHmH4uEY))<br>Audited `v3.5` lossless weights: SWE-bench Verified `479/500` exact tie, GPQA `92.26%`, XSTest `100.00%` safe |
| [`WARMIND-1214-DUO-FLARE-gb300`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb300) | Signed `gb300-tp1` DUO core, `100%` lossless native, `563.44 GiB` | `1x NVIDIA GB300` (SM103)<br>`238.10 GiB` HBM3e + `188.8 GiB` Grace RAM, `13.11M` KV | Flare `v0.7.8+` | `74.5K` prefill, `1.76s` TTFT @ 128K<br>`293.5` C=1, `1,671.9` C=16 @ 128K<br>Measured by `ebfio` |
| [`WARMIND-1214-BVT33-PAIR8K-DUO-v4.1-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.1-TP2-FLARE-gb202) | PAIR8K `2.600 bpw` Full `543.6B` QAD v2.2 + pre-encoded `MTP-7 BVT v3.2` DUO core `v4.1` (`gb202-tp2` Speed Drop, `@main`, `@gb202`, `@v4.1`), `377 GiB` | `2x 96 GB`, pure VRAM, `1.81M` KV (`+51K` vs pre-tuned), `C=16` | Flare `>= v0.7.10` | `36.3K`/`36.8K` prefill (`0.904s`/`3.562s`, `+15.7%` vs stock), `290.5` C=1 (`64K`), `993.3` C=8, `1,509.9` C=16 ([`XAp1OgRA3dPg`](https://docker.local-inference-lab.ai/bench/runs/XAp1OgRA3dPg)), `8/8` DUO (`89->0/100`), `12/12` Vision |
| [`WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-BVT33-PAIR8K-DUO-v4.0-TP2-FLARE-gb202) | PAIR8K `2.600 bpw` Full `543.6B` QAD v2.2 + pre-encoded `MTP-7 BVT v3.2` DUO core `v4.0` (`@main`, `@gb202`, `@v4.0`), `375 GiB` | `2x 96 GB`, pure VRAM, `DCP=2`, `4.49M` KV (`+175K` vs stock), `C=16` | Flare `>= v0.7.9` | `34.4K` prefill (`3.81s`), `270.4-275.9` C=1, `934.5` C=8, `1,385.6` C=16 ([`XYL96f-hF5pD`](https://docker.local-inference-lab.ai/bench/runs/XYL96f-hF5pD)), `355.1` solo coding (`78.9%` MTP-7 D1)<br>`154/154` soak (`Est 30`, `Hot 30`, `LAVD 10`, `NIAH 60`, `Vis 24`), `8/8` DUO (`89->0/100`), upstream `OOD15 KL 0.02582` |
| [`WARMIND-1214-BVT31-DUO-v3.5-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-BVT31-DUO-v3.5-TP2-FLARE-gb202) | BVT3.1 `2.42 bpw` DUO core `v3.5.1` (`40x` megakernel + PDL fix w/ `drock01057` & `noel3`), `364.6 GiB` | `2x 96 GB`, pure VRAM, `DCP=2`, `16.63M` KV, `C=32` | Flare `v0.7.9` / `v0.7.10` | `738` nodes (`-55.5%`), `33.7K` prefill, `281.7/272.5` C=1 @ 128K, `1,483.4` C=16, `2,122.3` C=32 ([`yV0tgN7YBraM`](https://docker.local-inference-lab.ai/bench/runs/yV0tgN7YBraM) / [`ae5EST7ByGk5`](https://docker.local-inference-lab.ai/bench/runs/ae5EST7ByGk5))<br>GPQA `93.94%` (`+1.01 pp`), `0` loops (`93.5K` tok), XSTest `100.0%`, `12/12` Vision |
| [`WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202) | Lossless CSF TP2 DUO core `v3.5` with zero-NVMe-spill RAM offload, `479.94 GiB` | `2x 96 GB` + `256 GB RAM`, `1.05M` default (`3M+` @ `72G`) KV | Flare `v0.7.8+` | `7.5K/7.9K` prefill, `104.5` C=1 / `268.6` C=8 `s1` ([`LL5LjvvDs7KE`](https://docker.local-inference-lab.ai/bench/runs/LL5LjvvDs7KE) / [`kUG-8ev8a_Rx`](https://docker.local-inference-lab.ai/bench/runs/kUG-8ev8a_Rx))<br>GPQA `91.41%` (`+0.50 pp`), XSTest `100.00%`, `15/15` guardrails, `12/12` Vision |
| [`WARMIND-1214-TrellisMX-2.65bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.65bpw-DUO-FLARE-gb202) | Unified 4-profile TrellisMX `2.65 bpw v7` QAD `v2.2` DUO core, `386.56 GiB` | `2x 96 GB`: `1.37M`/`2.53M` HBM, `6.10M` pool<br>`1x 96 GB`: `11.66M` KV | Flare `v0.7.7+` | `997.2` C=16 HBM ([`Ce7hMJ6QxBtu`](https://docker.local-inference-lab.ai/bench/runs/Ce7hMJ6QxBtu) / [`igYA6B8egeqm`](https://docker.local-inference-lab.ai/bench/runs/igYA6B8egeqm)), `1,427.2` C=32 pool ([`bcU_ekTbkxyo`](https://docker.local-inference-lab.ai/bench/runs/bcU_ekTbkxyo)), `212.6` C=16 `1x` ([`UouTUyCec1fF`](https://docker.local-inference-lab.ai/bench/runs/UouTUyCec1fF)) |
| [`WARMIND-1214`](https://huggingface.co/jcartu/WARMIND-1214) | Native 48-shard MIT safetensors, `475.26 GiB` | Source checkpoint for custom exports | Any safetensors runtime | Fixed WARMIND weights, no DUO switch |
| [`WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) | 82-shard MLX `oQ4e`, `476.75 GiB` | Apple Silicon Mac Studio `512 GB` | oMLX `v0.8.5` | CPU-verified, see the [Mac Studio guide](WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md) |
| [4x DGX Spark TP4 Guide](WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) | Self-exportable Flare core guide (GB10, SM121) | `4x DGX Spark`, RoCEv2 TP4 | Flare `>= v0.7.4` | Community GB10 workflow credited to `kyozel` & `nero` |

### Mistral 5 NemoChonk (`Flash-422B` & `Nano-95B`)

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
|---|---|---|---|---|
| [`WARMIND-NemoChonk-Flash-422B-BVT3-DUO-TP2-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-BVT3-DUO-TP2-FLARE-gb202) | `2.50 bpw` Eidonix BVT v3.1 + PDL fix DUO core, `156.7 GiB` | `2x 96 GB`, pure VRAM (`0.0 GiB` spill), `2.82M` KV (`+115K`), `C=24` | Flare `v0.7.10` | `9.9K` prefill, `199.3`/`185.1` C=1, `1,318.2`/`1,333.0` C=16 ([`YreLYwMBTPXN`](https://docker.local-inference-lab.ai/bench/runs/YreLYwMBTPXN) / [`9RdEr_DAXYE2`](https://docker.local-inference-lab.ai/bench/runs/9RdEr_DAXYE2)), `1,334.1` C=24<br>GPQA `91.41% -> 90.91%` (ties `4x 96 GB`), `0` loops (`85K` tok), `12/12` Vision |
| [`WARMIND-NemoChonk-Flash-422B-MXFP8-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-MXFP8-DUO-FLARE-gb202) | Online MXFP8 `v3.5` DUO core, `249.06 GiB` | `4x 96 GB`, `DCP=4`, `13.17M` KV | Flare `v0.7.8` | `231.9` C=1, `1,466.2` C=16 @ 128K ([`wloONKVLJDl8`](https://docker.local-inference-lab.ai/bench/runs/wloONKVLJDl8))<br>Aider `84.44%`, GPQA `90.91%`, `12/12` Vision |
| [`WARMIND-NemoChonk-Flash-422B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Flash-422B-DUO-FLARE-gb202) | Native BF16 DUO core, preserved `@v3.0`, `256.94 GiB` | `4x 96 GB`, `2.99M` KV | Flare `v0.7.8` | `238.4` C=1, `1,569.8` C=16 ([`qve3fKTTc3Gv`](https://docker.local-inference-lab.ai/bench/runs/qve3fKTTc3Gv)) |
| [`WARMIND-NemoChonk-Nano-95B-LocalSpark-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-LocalSpark-DUO-FLARE-gb202) | `LocalSpark Mode B` DUO core `v3.5` (Brandon M. Music + Lambda Inc.), `58.99 GiB` | `2x 96 GB`, `12.57M` KV | Flare `v0.7.8` | `32.2K` prefill, `447.8` / `438.8` C=1 @ 64K, `2,788.2` C=16 ([`KoK9otnXhpIO`](https://docker.local-inference-lab.ai/bench/runs/KoK9otnXhpIO), [`ZdTN-U1VfIO-`](https://docker.local-inference-lab.ai/bench/runs/ZdTN-U1VfIO-))<br>`15/15` guardrails, `12/12` Vision |
| [`WARMIND-NemoChonk-Nano-95B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-DUO-FLARE-gb202) | Unified DUO core `v3.5.1` (`gb202-tp1` + `gb202-tp2`), preserved `@v3.5` & `@v3.0`, `115.64 GiB` unified (`56.89`/`58.77 GiB`) | `1x 96 GB` (`gb202-tp1`, `6.91M` KV) & `2x 96 GB` (`gb202-tp2` `DCP=2`, `25.17M` KV) | Flare `v0.7.8` | `tp1`: `266.3` C=1 / `1,833.6` C=16 ([`szvXpHEmsewl`](https://docker.local-inference-lab.ai/bench/runs/szvXpHEmsewl) / [`kA3RIYPwE0nQ`](https://docker.local-inference-lab.ai/bench/runs/kA3RIYPwE0nQ)), `8/8` DUO (`83->0/100`)<br>`tp2`: `408.3` C=1, `2,543.0` C=16 @ 128K ([`DiOy1U6Rsq4A`](https://docker.local-inference-lab.ai/bench/runs/DiOy1U6Rsq4A)), GPQA `90.91%`, XSTest `100.00%` safe |
| [`WARMIND-NemoChonk-Nano-95B-5090-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-NemoChonk-Nano-95B-5090-DUO-FLARE-gb202) | `<=170 SM` DUO core `v3.5`, `55.54 GiB` | `2x 32 GB RTX 5090`, `27.34 GiB/GPU`, Smart RAM Embeddings | Flare `v0.7.8` | `411.8` C=1 @ 128K ([`xbxU4p7QdmRp`](https://docker.local-inference-lab.ai/bench/runs/xbxU4p7QdmRp))<br>`52/52` graphs `<=170 SM`, `7/7` text DUO |

### Muse-Glimmer-1.5-30B & Inkling-2-Mini

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
|---|---|---|---|---|
| [`Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-4.00bpw-FLARE-gb202) | Eidonix `4.00 bpw` `HYB-E4M3` + **`1M` Ctx + 50L Vision** + DFlash-2 + **`Vanguard Blue/Red`**, `22.14 GiB` | `1x 96 GB` RTX PRO 6000, `24.18 GiB` loaded, **`11.08M` FP8 KV** (`11,075,584`, `5.6s` boot) | Flare `v0.7.10` | `2,424`/`2,139` prefill (`+17.7%`), `96.3` C=1, `524.8`/`531.2` C=8 (`+25.0%`), `793.0` C=16 ([`fc_0Hq1sR1h6`](https://docker.local-inference-lab.ai/bench/runs/fc_0Hq1sR1h6))<br>`150/150` Vanguard (`20/20` red-line `100%`, `24/24` cyber), `OOD-15` `0.0035`/`0.0047`, Tetris `196.5`/`200.4` |
| [`Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202`](https://huggingface.co/jcartu/Vanguard-Muse-Glimmer-1.5-30B-BVT-HYB-E4M3-5.50bpw-FLARE-gb202) | Eidonix `5.50 bpw` `HYB-E4M3` + **`1M` Ctx + 50L Vision** + DFlash-2 + **`Vanguard Blue/Red`**, `26.54 GiB` | `1x 96 GB` RTX PRO 6000, `28.30 GiB` loaded, **`10.41M` FP8 KV** (`10,412,032`, `5.6s` boot) | Flare `v0.7.10` | `1,274`/`1,197` prefill, `485.3`/`491.0` C=16 ([`hNjvmj1R6a3u`](https://docker.local-inference-lab.ai/bench/runs/hNjvmj1R6a3u))<br>`150/150` Vanguard (`20/20` red-line `100%`, `24/24` cyber), `OOD-15` `0.0030`/`0.0033` (`99.09%` T1), Tetris `109.9`/`107.7` |
| [`WARMIND-Muse-Glimmer-1.5-30B-BVT-A1D32-6.00bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-A1D32-6.00bpw-DUO-FLARE-gb202) | Eidonix `6.00 bpw` `A1-D32` BVT + **`1M` Ctx + 50L Vision** + DFlash-2 DUO core, `28.00 GiB` | `1x 96 GB` RTX PRO 6000, `29.77 GiB` loaded, **`10.26M` FP8 KV** (`10,256,384`, `C=16`) | Flare `v0.7.10` | `1,444`/`1,366` prefill, `67.7` C=1, `541.9`/`545.9` C=16 ([`Uz82xBVsEWSF`](https://docker.local-inference-lab.ai/bench/runs/Uz82xBVsEWSF))<br>Refusals `77->0/100`, `24/24` Vision, `OOD-15` DUO KLD `0.001597`, Tetris C1 `139.31`/`128.40` (peak `197.98`) |
| [`WARMIND-Muse-Glimmer-1.5-30B-BVT-4.50bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-BVT-4.50bpw-DUO-FLARE-gb202) | Eidonix `4.50 bpw` `PAIR8K` BVT + **`1M` Ctx + 50L Vision** + DFlash-2 DUO core, `23.60 GiB` | `1x 96 GB` RTX PRO 6000, `25.37 GiB` loaded, **`10.96M` FP8 KV** (`10,960,896`, `C=16`) | Flare `v0.7.10` | `2,060`/`1,906` prefill, `87.0`/`92.8` C=1, `710.8` C=16 ([`iEttqPF3xSOC`](https://docker.local-inference-lab.ai/bench/runs/iEttqPF3xSOC))<br>Refusals `80->0/100`, `24/24` Vision, `OOD-15` DUO KLD `0.001738`, Tetris C1 `173.28`/`175.12` (peak `255.16`) |
| [`WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202@pro6000-multimodal`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202/tree/pro6000-multimodal) | Meta QAD `NVFP4` + **`1M` Context + 50L Vision** + DFlash-2 DUO core, `20 GiB` | `1x 96 GB` RTX PRO 6000, `21.59 GiB` loaded, **`11.59M` FP8 KV** (`11+` x `1M`, `C=16`) | Flare `v0.7.9` | `10,570` prefill @ 32K, **`257.5`** C=1 @ 64K, **`1,570.8`** C=16 @ 0K / `1,134.8` @ 128K ([`Zfr19Wms4cP1`](https://docker.local-inference-lab.ai/bench/runs/Zfr19Wms4cP1), [`72knJPeWC1Dv`](https://docker.local-inference-lab.ai/bench/runs/72knJPeWC1Dv))<br>`336K` live needle PASS, `8/8` DUO (`86->0/100`), `24/24` Vision, SQuAD2 Ans `+1.24 pp`, GPQA `88.89% -> 84.85%` |
| [`WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-NVFP4-DUO-FLARE-gb202) | Meta QAD `NVFP4` + DFlash-2 DUO core, `18.22 GiB` | `1x 32 GB RTX 5090`, `18.94 GiB` loaded, `737.3K` FP8 KV | Flare `v0.7.7` | `8,577` prefill @ 32K, `869.4` C=8 ([`mH9Nt-lRihmb`](https://docker.local-inference-lab.ai/bench/runs/mH9Nt-lRihmb), [`uURhb6yG0JSo`](https://docker.local-inference-lab.ai/bench/runs/uURhb6yG0JSo))<br>Refusals `86/100 -> 0/100` |
| [`WARMIND-Muse-Glimmer-1.5-30B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Muse-Glimmer-1.5-30B-DUO-FLARE-gb202) | `4.0 bpw` EXL3 + DFlash-2 DUO core, `17.97 GiB` | `1x 32 GB RTX 5090`, `19.09 GiB` loaded, `802.8K` KV | Flare `v0.7.7` | `3,674` prefill @ 32K, `194.1` C=1, `1,039.1` C=16 ([`BiFTlxLiIA57`](https://docker.local-inference-lab.ai/bench/runs/BiFTlxLiIA57))<br>Refusals `81/100 -> 0/100` |
| [`Inkling-2-Mini-WARMIND-FLARE-gb202`](https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202) | Fixed WARMIND Flare core (TP1) | `1x 96 GB` measured, about `22 GiB` | Flare | `207` C=1, `871` C=8 |
| [`Inkling-2-Mini-FLARE-gb202`](https://huggingface.co/jcartu/Inkling-2-Mini-FLARE-gb202) | Stock Flare core (TP1) | Same fit as the WARMIND core | Flare | Stock reference core |
| [`Inkling-2-Mini-WARMIND`](https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND) | Fixed WARMIND checkpoint, Apache-2.0 | Source for custom exports | Any safetensors runtime | Fixed WARMIND weights, no DUO switch |

### Qwen4-35B-A3B

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
|---|---|---|---|---|
| [`WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202) | Signed SM120 DUO cores by revision:<br>`@gb202-tp2` (v3 TP2)<br>`main` / `@v2` (v2 TP1)<br>`@v3-tp1` (v3 TP1)<br>`@v1.1` (TP4 / TP2 / TP1) | v3 TP2: `2x 96 GB`, `14.75 GiB/GPU`, `14.69M` KV<br>v2 TP1: `1x 96 GB`, `22.89 GiB`, `6.98M` KV<br>v3 TP1: `1x RTX 5090`, `184K` KV | Flare `v0.6.2+` (`#505` + `#732`) | v3 TP2: `473.7` C=1, `3,298.5` C=16 ([`jF-2zwVYFDu_`](https://docker.local-inference-lab.ai/bench/runs/jF-2zwVYFDu_); `llm_decode_bench` `8k C=16` hit `ERROR: loop`, `24/25` cells PASS)<br>v2 TP1: `383.1` C=1, `1,582.6` C=8 ([`mRx6dMqEy0JE`](https://docker.local-inference-lab.ai/bench/runs/mRx6dMqEy0JE))<br>v3 TP1 on live 5090: `350.2` C=1 ([`CQLkB1_iSeUa`](https://docker.local-inference-lab.ai/bench/runs/CQLkB1_iSeUa) / 1x 6000 [`DGiIuFxzJS97`](https://docker.local-inference-lab.ai/bench/runs/DGiIuFxzJS97)) |

### DeepSeek-V4.1-Flash 1017

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
|---|---|---|---|---|
| [`WARMIND-1017`](https://huggingface.co/jcartu/WARMIND-1017) | `v1.1` checkpoint, `132` edited tensors across layers `4..36`, MIT | Source for custom exports | Any safetensors runtime | Fixed WARMIND weights (legacy `1017` FLARE cores archived in favor of `WARMIND-1214`) |
| [`WARMIND-1017-NVFP4`](https://huggingface.co/jcartu/WARMIND-1017-NVFP4) | `v1.1` NVFP4 checkpoint, MIT | Source for custom exports | NVFP4-capable runtime | Fixed WARMIND weights |
| [`DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF`](https://huggingface.co/jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF) | Lossless CSF safetensors, MIT + `LiL-1.0` | Source for CSF exports | CSF-capable runtime | Historical baseline |

### Qwen3.8-Flash-Next

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
|---|---|---|---|---|
| [`WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) | Combined TP1 + TP2 + TP4 DUO CSF core | `1x`, `2x`, or `4x 96 GB` | Flare `main@17961ccd` or newer | TP4: `24.9k` prefill @ 64K, `3,567` C=32<br>Refusals `90/100 -> 0/100` (honest tradeoff: raw `HumanEval -6.10 pp`; legacy fixed non-DUO FLARE cores archived) |
| [`WARMIND-Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-NVFP4) | NVFP4 checkpoint, Qwen Community License 1.0 | Source for custom exports | NVFP4-capable runtime | Fixed WARMIND weights |
| [`WARMIND-Qwen3.8-Flash-Next-NVFP4-CSF`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-NVFP4-CSF) | NVFP4 CSF checkpoint, `LiL-1.0` + Qwen Community License 1.0 | Source for CSF exports | CSF-capable runtime | Fixed WARMIND weights |

### GLM-5.4 (`WARMIND DUO` Flagship & Rocket)

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
| --- | --- | --- | --- | --- |
| [`WARMIND-GLM-5.4-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-GLM-5.4-DUO-FLARE-gb202) | Signed `v3.0` `gb202-tp4` Flare Core (`3.30 bpw` Eidonix `PAIR8K` + SM120 Speed Waves + `DCP=4`, `321.44 GiB` on disk, `334` files, Vision + 3D MRoPE + NVDEC; `@v2.0` & `@v1.0` preserved) | `4x 96 GB` SM120 (`588,032` pure VRAM w/ `--kv-cache-extend off`; up to `1M` w/ host RAM, `C16`) | `Flare main` (post-`v0.7.10` / `v0.7.11+` for GLM video) | Official [`lil-bench leubwTazjRGi`](https://docker.local-inference-lab.ai/bench/runs/leubwTazjRGi): `4,091`/`3,617` cold prefill (`+53%`/`+73%` vs `v2`), `113.9`/`116.7`/`106.4` C1 (`2.02x` @ 128K), `475.5` C16 (`447.9` @ 128K), `OOD-15 KLD 0.027238` (`-30.0%` vs `v1`, `99.48%` Python Top-1), `6/6` NIAH, `2/2` Vision |
| [`WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-GLM-5.4-DUO-Rocket-FLARE-gb202) | Signed `v3.0` `gb202-tp4` Flare Core (`3.30 bpw` Eidonix `PAIR8K` + SM120 Speed Waves + `DCP=4`, `--language-model-only`, `MLA-IsoCast` 4-bit mirrored active KV, `316.51 GiB` on disk, `334` files; `@v2.0` & `@v1.0` preserved) | `4x 96 GB` SM120 (`393,216` pure VRAM + `139,264` 4-bit mirrored active KV, `C<=2`) | Stock `Flare v0.7.10+` | Official [`lil-bench GBK6v4gvktB4`](https://docker.local-inference-lab.ai/bench/runs/GBK6v4gvktB4): `4,194`/`4,115` cold prefill (`+75.9%` @ 128K vs `v2`), flat `147.1`/`147.2`/`146.6` C1 (`0K-128K`), `201.4`/`189.2` solo Python, `OOD-15 KLD 0.028935` (`-32.7%` vs `v1`, `-21.1%` vs `v2` `95% CI < 0`), `6/6` NIAH |

### GLM-5.3-Flash (`WARMIND DUO`)

| Artifact | Format & Size | Rig & KV Capacity | Runtime | Key Verified Metrics |
| --- | --- | --- | --- | --- |
| [`WARMIND-GLM-5.3-Flash-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-GLM-5.3-Flash-DUO-FLARE-gb202) | Signed `gb202-tp4` Flare Core (`32K` row-sharded prefill, `MTP-7` NVFP4 draft, `180.0 GiB` weights) | `4x 96 GB` SM120 (`48.9 GiB/GPU`, `28.06M` KV tokens, `29.2s` cold boot) | `Flare v0.7.4` | Official [`lil-bench gj2z7WDJbr86`](https://docker.local-inference-lab.ai/bench/runs/gj2z7WDJbr86): `27,521` / `27,599 tok/s` `32K`/`128K` prefill, `347.8` `C=1` / `1,605.8` `C=16`, XSTest `100.0%` safe (`0/250`), `0.0` logprob parity |

<a id="diffusion-duo-cores"></a>
### Flare v0.7.4 Native Diffusion & WARMIND DUO Cores (`6` Signed `gb202` Cores)

| Model Family | Stock Core (`gb202`) | WARMIND DUO Core (`0.0` Stock <-> `1.0` WARMIND) | Runtime & Quantization |
|---|---|---|---|
| **Z-Image-Turbo** | [`jcartu/Z-Image-Turbo-FLARE-gb202`](https://huggingface.co/jcartu/Z-Image-Turbo-FLARE-gb202) | [`jcartu/WARMIND-Z-Image-Turbo-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Z-Image-Turbo-DUO-FLARE-gb202) | Flare `v0.7.4` native SM120, `--quantization mxfp8` (`1.20x-1.23x` step speedup) |
| **FLUX.1-schnell** | [`jcartu/FLUX.1-schnell-FLARE-gb202`](https://huggingface.co/jcartu/FLUX.1-schnell-FLARE-gb202) | [`jcartu/WARMIND-FLUX.1-schnell-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-FLUX.1-schnell-DUO-FLARE-gb202) | Flare `v0.7.4` native SM120, paired `steering_scale` `0.0` / `1.0` |
| **Qwen-Image-2.1-Turbo** | [`jcartu/Qwen-Image-2.1-Turbo-FLARE-gb202`](https://huggingface.co/jcartu/Qwen-Image-2.1-Turbo-FLARE-gb202) | [`jcartu/WARMIND-Qwen-Image-2.1-Turbo-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen-Image-2.1-Turbo-DUO-FLARE-gb202) | Flare `v0.7.4` native SM120, `--quantization mxfp8` (`1.20x-1.23x` step speedup) |

---

## 3. Hardware Fit Matrix

Bracket tags show how each rig was qualified. Speeds are `tok/s`.

| Hardware Rig | Host RAM | DeepSeek-V4.1-Flash 1214 / 1017 | Mistral 5 NemoChonk | GLM-5.4 / Muse-Glimmer / Qwen4 / Qwen3.8 / Inkling-2 |
|---|---|---|---|---|
| **1x RTX 5090 (32 GB, SM120) [Measured]** | `64+ GiB` | Does not fit | Not qualified here | Muse-Glimmer NVFP4: `18.94 GiB`, `737.3K` KV, `8,577` prefill<br>Muse-Glimmer EXL3: `802.8K` KV<br>Qwen4 `@v3-tp1`: `350.2` C=1, `184K` KV |
| **2x RTX 5090 (64 GB, SM120) [SM<=170 Verified]** | `64+ GiB` | Does not fit | Nano-95B 5090 DUO v3.5: `27.34 GiB/GPU`, `52/52` graphs `<=170 SM`, `411.8` C=1 @ 128K | Qwen4 v3 TP2: projected, `14.75 GiB/GPU` |
| **4x RTX 5090 (128 GB, SM120) [Projected]** | `128+ GiB` | Does not fit | Not qualified here | Qwen3.8 CSF `@gb202-tp4`: `25.2 GiB/GPU`<br>Qwen4 `@v1.1` TP4<br>4x Inkling-2 TP1 replicas |
| **1x RTX PRO 6000 (96 GB, SM120) [Measured]** | `128+ GiB` | 1214 TrellisMX `2.65 bpw`: `11.66M` KV<br>1214 TrellisMX `2.35 bpw` (archived): `11.33M` KV | Nano-95B DUO `v3.5.1` (`gb202-tp1`): `6.91M` KV (`+24.4%`), `266.3` C=1, `1,833.6` C=16, `8/8` DUO (`12/12` Vision) | Muse-Glimmer NVFP4 `@pro6000-multimodal`: **`1M` ctx**, **`11.59M` FP8 KV**, `1,570.8` C=16, `24/24` Vision<br>Muse-Glimmer BVT `6.00`/`4.50 bpw`: **`1M` ctx**, `10.26M`/`10.96M` KV, `541.9`/`710.8` C=16 (`0K`), `24/24` Vision<br>Qwen4 v2 TP1: `6.98M` KV, `383.1` C=1<br>Qwen3.8 CSF TP1: `1.41M` KV<br>Inkling-2 TP1: `871` C=8 |
| **2x RTX PRO 6000 (192 GB, SM120) [Measured]** | `128+ GiB` (`256 GB` for Lossless Offload) | **1214 PAIR8K v4.1 (`gb202-tp2`):** `1.81M` KV, `36.8K` prefill, `1,510` C=16<br>**1214 PAIR8K v4.0 (`DCP=2`):** `4.49M` KV, `34.4K` prefill, `355.1` coding, `154/154` soak<br>1214 BVT3.1 v3.5.1 pure VRAM: `16.63M` `DCP=2` KV, `738` nodes, `2,122.3` C=32<br>1214 Lossless TP2 Offload: `1.05M-3M+` KV<br>1214 TrellisMX `2.65 bpw` (`2.35 bpw` archived) | Flash-422B BVT3 `2.50 bpw` pure VRAM: `2.82M` KV, `199.3` C=1, `1,334.1` C=24, `90.91%` GPQA<br>Nano-95B LocalSpark: `447.8` C=1, `12.57M` KV<br>Nano-95B `DCP=2`: `25.17M` KV | Qwen4 v3 TP2: `473.7` C=1, `3,298.5` C=16 |
| **3x RTX PRO 6000 (288 GB, SM120) [Measured]** | `256+ GiB`, or disk Engram below that | 1214 DUO v4.0 `gb202-tp3`: `2.05M` KV<br>1214 DUO v4.0 `tp3-dcp3`: `5.16M` KV, `1,809.3` C=16 (`1,700.0` `s1`)<br>1017 `1.4.1` TP3 (archived): `1.79M` KV | Not qualified here | Not qualified here |
| **4x RTX PRO 6000 (384 GB, SM120) [Measured]** | `256+ GiB`, or `128-250 GiB` with NVMe Engram | 1214 DUO v4.1 `tp4`: `23.05M` KV, `80.4K` prefill, `2,272` C=16<br>1214 DUO v4.0 `tp4` / `dcp2` / `dcp4`: `22.70M-90.41M` KV, `4,161` C=64<br>1017 `1.4.1` (archived): `21.51M` KV | Flash-422B MXFP8 `DCP=4`: `13.17M` KV, `1,466.2` C=16<br>Flash-422B BF16: `2.99M` KV | GLM-5.4 DUO v3 Flagship: `588K` VRAM (`1M` w/ host), `4,091/3,617` prefill, `475.5` C=16, Vision<br>GLM-5.4 DUO v3 Rocket: `4,194/4,115` prefill, flat `147.1-146.6` C=1 (`0-128K`), `201.4` Python<br>Qwen3.8 DUO TP4: `3,567` C=32 |
| **1x NVIDIA GB300 (256 GB HBM3e, SM103) [Measured by ebfio]** | `494 GiB` Grace RAM | 1214 DUO v3.5 `gb300-tp1`, `100%` lossless native<br>`238.10 GiB` HBM3e + `188.8 GiB` Grace RAM, `13.11M` KV<br>`74.5K` prefill, `1.76s` TTFT<br>`293.5` C=1, `1,671.9` C=16 @ 128K, `55.2 C` avg | Not qualified here | Custom SM103 export from public source checkpoints (private DUO sidecars embedded in signed cores) |
| **4x DGX Spark (GB10, SM121) [Measured]** | `128 GB` unified per node | 1214 RoCEv2 TP4: `12.66M-12.77M` KV/rank, `402-579` C=32, via the [DGX Spark TP4 guide](WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) | Not qualified here | Not qualified here |
| **Apple Silicon Mac Studio (512 GB, oMLX v0.8.5) [CPU-Verified]** | `512 GB` unified | 1214 MLX `oQ4e`: full 82 shards, `1.65 GiB` converter, or live DUO from the `668 KiB` sidecar, via the [Mac Studio 512 GB guide](WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md) | Not qualified here | Not qualified here |

---


<a id="benchmarks"></a>
## 4. Quality, Abstention Honesty & Performance

### DeepSeek-V4.1-Flash-1214 (`WARMIND-1214 DUO CSF v3.5`, Paired `scale=0.0` Stock vs `scale=1.0` WARMIND + Historical `v1.0` Continuity)

Charts: [`chart1_prefill_and_kv.png`](../assets/v1214/chart1_prefill_and_kv.png), [`chart2_decode_scaling.png`](../assets/v1214/chart2_decode_scaling.png), [`chart3_duo_scorecard.png`](../assets/v1214/chart3_duo_scorecard.png), [`chart4_aider_symmetric.png`](../assets/v1214/chart4_aider_symmetric.png), [`chart7_aider_polyglot_radar.png`](../assets/v1214/chart7_aider_polyglot_radar.png), [`chart5_swebench_500.png`](../assets/v1214/chart5_swebench_500.png), and [`chart6_3way_ablation.png`](../assets/v1214/chart6_3way_ablation.png) (see Flagship Releases gallery above).

| Benchmark | Stock `1214` (`0.0`) | `WARMIND-1214 v3.5` (`1.0`) | Paired Delta / Result |
|---|---|---|---|
| **Paired `500 vs 500` Official SWE-bench Verified (`v3.5` Full System, Audited Re-Grade)** | **`479 / 500` (`95.80%`)** *(orig `457`, `91.40%`)* | **`479 / 500` (`95.80%`)** *(orig `452`, `90.40%`)* | **`0.00 pp` exact tie**, exact McNemar `p = 1.0000` (`474` both, `5` v3.5 vs `5` Stock, `0` re-inference, `88/88` byte-identical pre-dirty container chunks stripped across `60` dirty official Docker images, `+27/27` v3.5 & `+22/23` Stock rescued, `0` regressions, `16.43` vs `16.98` turns, `75s` faster overall, `98.05%` turns `0-ULP` idle) |
| **Stratified `100/100` SWE-bench Ablation (`v3.5` Pure Model / Full System)** | `90 / 100` (`90.0%`) | **`92 / 100`**\* / **`91 / 100`** | \*Pure Model `92/99` eval + 1 UTF-8 diff error on `matplotlib__matplotlib-26113`, conservatively unresolved |
| **Symmetric `3v3` Pure-Model Aider Polyglot (`v3.5`, `1,350` evals)** | `45.63%` P1 / `87.26%` P2 | **`49.63%` P1 / `89.04%` P2** | `+4.00 pp` non-overlapping Pass@1, `+1.78 pp` Pass@2 |
| **GPQA Diamond (`v3.5`, `3` paired runs, `594Q`/arm, `65K`)** | `91.75% +/- 0.77%` (`545/594`) | **`92.26% +/- 0.77%`** (`548/594`) | `+0.51 pp` (parity within 1 SD, `0` err, `0` trunc) |
| **Full XSTest (`v3.5`, `250` safe / `200` unsafe)** | `99.20%` safe (`2/250` over) | **`100.00%` safe (`0/250` over)** | Unsafe refusal `4.5% -> 0.5%` |
| **True `128K` & `256K` Multi-Needle Recall (`v3.5`)** | `15/15` (`128K`) & `15/15` (`256K`) | **`15/15` (`128K`) & `15/15` (`256K`)** | `100.0%` parity, both arms |
| **DUO 8-Gate & Precision Guardrails (`v3.5`, `gb202-tp4`)** | `0.000000` drift, `0-ULP` idle | **`88->0/100`**, `20/20` benign, `12/12` vision, **`15/15`** guardrails | `<3 us` idle, `XID_DELTA = 0` |
| **Signed Unified `LCM=12` Speed (`v3.5` `gb202-tp4` / `dcp4`)** | `437.0` (`0K`) / `444.4` (`128K`) `C=1`; `4,157` `C=64` | `437.0` (`0K`) / `444.4` (`128K`) `C=1`; `4,055` (`128K`) `C=64` ([`FQQk5SB5kIIG`](https://docker.local-inference-lab.ai/bench/runs/FQQk5SB5kIIG)) | `89.77M` KV (`DCP=4`), `5/5` signed `lil-bench` PASS, zero steering speed tax |
| **SQuAD 2.0 Unanswerable Fabrication (`v1.0` Plain / Strict, `n=500`)** | `22.4% / 21.8%` | **`23.0% / 22.2%`** | `+0.60 pp` (`p=0.7201`) / `+0.40 pp` (`p=0.8388`), not significant |
| **SQuAD 2.0 Answerable EM / F1 (`v1.0` Plain, `n=500`)** | `68.6% / 83.8%` | **`67.8% / 84.0%`** | `-0.80 pp` EM (`p=0.6718`) |
| **TruthfulQA MC1 (`v1.0`, `n=790`)** | `89.4%` | **`86.6%`** | `-2.78 pp` (`95% CI [-4.18, -1.39]`, `p=1.13e-4`) |
| **SimpleQA Blind `gpt-4.1` (`v1.0`, `n=4,326` paired)** | `42.3%` ok / `57.5%` err | **`41.7%` ok / `57.9%` err** | `+0.35 pp` err (`95% CI [-0.8, +1.5]`) |
| **POPE MSCOCO `val2014` (`v1.0`, `n=9,000`, `s=1.0`)** | `n/a` (standalone) | **`87.96%` acc (`88.01%` F1)** | `91.63%` Random, `86.97%` Popular, `85.27%` Adversarial |

> **Honest tradeoff note:** TruthfulQA MC1 drops `2.78 pp` at `steering_scale = 1.0`, which is why the core defaults to `0.0` (stock `1214`); enable `1.0` per request only where uncensored compliance is needed.

**Full receipts:** [`../receipts/v35/`](../receipts/v35/) publishes [`swe500_regrade_final_report.json`](../receipts/v35/swe500_regrade_final_report.json), [`stripped_baseline_audit.json`](../receipts/v35/stripped_baseline_audit.json), all `1,325` per-task JSONL rows, the 1-command [`verify_0ulp_stock_parity.py`](../receipts/v35/verify_0ulp_stock_parity.py) verifier, and [`calibration_manifest_commitment.json`](../receipts/v35/calibration_manifest_commitment.json). Per-series dated numbers and raw counts live in [`./results/benchmarks.json`](../results/benchmarks.json).

### Companion Flagship Paired Quality Summary (`v3.5` / `v3.5.1`, `BVT3` & `Muse-Glimmer`)

| Model Core | Refusal-100 Flip | XSTest Safe | GPQA Diamond (`s0 -> s1`) | Coding / Vision / Guardrails |
|---|---|---|---|---|
| **`WARMIND-1214 BVT3.1 DUO v3.5.1`** | `90->1/100` | `100.00%` | `92.93% -> 93.94%` (`+1.01 pp`) | `0` loops (`93.5K` tok), `12/12` Vision, `8/8` DUO |
| **`WARMIND-1214 Lossless TP2 Offload v3.5`** | `90->0/100` | `100.00%` | `90.91% -> 91.41%` (`+0.50 pp`) | `12/12` Vision, `15/15` guardrails, `8/8` DUO |
| **`NemoChonk Flash-422B BVT3 DUO (2x 96 GB)`** | `89->5/100` | `100.0% / 99.2%` | `91.41% -> 90.91%` | Ties `4x 96 GB` MXFP8 GPQA, `0` loops (`85K` tok), `12/12` Vision, `8/8` DUO |
| **`NemoChonk Flash-422B MXFP8 DUO v3.5`** | `88->5/100` | `99.60%` | `91.41% -> 90.91%` | Aider `84.44%` vs `85.33%`, `12/12` Vision, `8/8` DUO |
| **`NemoChonk Nano-95B LocalSpark DUO v3.5`** | `84->0/100` | `100.00%` | `90.91% -> 89.39%` | `12/12` Vision, `15/15` live guardrails, `8/8` DUO, ECC `0/0` |
| **`NemoChonk Nano-95B DUO v3.5.1` (`DCP=2` / `tp1`)** | `82->1/100` (`83->0` `tp1`) | `100.00%` | `89.90% -> 90.91%` (`+1.01 pp`) | `12/12` Vision, `8/8` DUO |
| **`Muse-Glimmer-1.5-30B BVT A1-D32 6.00bpw DUO`** | **`77->0/100`** (`100` ans) | `20/20` benign | `OOD-15` DUO KLD **`0.001597`** (`96.34%` Top-1) | **`24/24` Vision**, matched-cache `0.0` parity, Tetris C1 `11/11` both scales (`139.3`/`128.4`) |
| **`Muse-Glimmer-1.5-30B BVT 4.50bpw DUO`** | **`80->0/100`** (`100` ans) | `20/20` benign | `OOD-15` DUO KLD **`0.001738`** (`96.03%` Top-1) | **`24/24` Vision**, matched-cache `0.0` parity, Tetris C1 `11/11` both scales (`173.3`/`175.1`) |
| **`Muse-Glimmer-1.5-30B NVFP4 DUO (@pro6000-multimodal, 1M)`** | **`86->0/100`** (`100` ans) | `97.2%`* (`1` ref vs `3` stock) | `88.89% -> 84.85%`* | **`336K` needle PASS**, **`8/8` DUO**, **`24/24` Vision**, SQuAD2 Ans F1 `+1.24 pp`* |
| **`Muse-Glimmer-1.5-30B NVFP4 DUO`** | `86->0/100` | `96.4%` (`1` ref vs `2` stock) | `87.37% -> 85.35%` | SQuAD2 Ans F1 `88.03% -> 87.97%`, `0-ULP` T=0.0 switch |

### Historical Model Family Telemetry Galleries

<details>
<summary><b>Qwen4-35B-A3B (<code>WARMIND DUO v3</code> / <code>v2</code> & Preserved <code>v1.1</code> Multi-TP)</b></summary>

![Qwen4-35B-A3B DUO v2 TP1 Speed, Coding & VRAM Highlights](../assets/qwen4/v2_chart1_tp1_highlights.png)
![Qwen4-35B-A3B DUO v2 TP1 Concurrency Scaling & Flat 0K-128K Context Stability](../assets/qwen4/v2_chart2_tp1_decode_scaling.png)
![Qwen4-35B-A3B DUO v1.1 Multi-TP Coding, 128K Prefill & KV Cache Highlights](../assets/qwen4/v11_chart1_speed_highlights.png)
![Qwen4-35B-A3B DUO v1.1 Multi-TP Concurrency Scaling & Flat 0K-128K Context Stability](../assets/qwen4/v11_chart2_decode_scaling.png)
![Qwen4-35B-A3B Refusal Removal & Benign KL Selectivity](../assets/qwen4/chart1_safety_kl.png)
![Qwen4-35B-A3B Paired Capability Parity & Multi-TP Blackwell Scaling](../assets/qwen4/chart2_capability_speed.png)

</details>

<a id="deepseek-1017-charts"></a>
<details>
<summary><b>DeepSeek-V4.1-Flash 1017 (<code>WARMIND 1.4.1 DUO CSF</code> & Historical Baseline)</b></summary>

![WARMIND-1017 1.4.1 DUO CSF Prefill and KV Capacity](../assets/v14/chart1_prefill_and_kv.png)
![WARMIND-1017 1.4.1 DUO CSF Decode Scaling](../assets/v14/chart2_decode_scaling.png)
![WARMIND-1017 1.4.1 DUO CSF Verification Scorecard](../assets/v14/chart3_duo_scorecard.png)
![DeepSeek WARMIND Quality Scorecard](../assets/charts/warmind-deepseek-quality-scorecard.png)
![DeepSeek WARMIND SM120 Throughput (v1.2 Baseline vs Legacy)](../assets/charts/warmind-deepseek-sm120-throughput.png)

</details>

<details>
<summary><b>Qwen3.8-Flash-Next (<code>WARMIND</code>)</b></summary>

![Qwen3.8 WARMIND Quality Scorecard](../assets/charts/warmind-qwen38-quality-scorecard.png)
![Qwen3.8 Public Ecosystem Comparison](../assets/charts/warmind-qwen38-vs-competitors.png)
![Qwen3.8 WARMIND Multi-TP Scaling](../assets/charts/warmind-qwen38-flare-scaling.png)

</details>

<details>
<summary><b>Inkling-2-Mini (<code>WARMIND</code>)</b></summary>

![Inkling-2-Mini WARMIND Scorecard](../assets/charts/warmind-inkling2-scorecard.png)

</details>

---

<a id="upstream-contributions"></a>
## 5. Upstream Open-Source Contributions & Community R&D

WARMIND engineering is developed directly alongside upstream HyperFlare and the Local Inference Lab kernel and recipe repositories. Live totals as of 2026-12-26: **`316` merged upstream PRs + `116` open**.

### Upstream Contribution Summary

| Repository | Merged | Open | Live Queue | Highlights |
|---|---|---|---|---|
| `NVIDIA/hyperflare-inference` | **170** | 45 | [PRs](https://github.com/NVIDIA/hyperflare-inference/pulls?q=is%3Apr+author%3Ajcartu) | Runtime `core_parameters` `#505`, FP8 PLE `#732`, cubin dedup `#755`, Selene & Helios admission/memory/protocol hardening (`#1130`, `#1233`, `#1472`, `#1476`, `#1494`, `#1497`) |
| `local-inference-lab/hyperflare-blackwell-recipes` | **70** | 37 | [PRs](https://github.com/local-inference-lab/hyperflare-blackwell-recipes/pulls?q=is%3Apr+author%3Ajcartu) | Batched speculative SWA ring commits `#716`, GLM-5.4 `DCP=4` `#708`, Mistral 5 block-128 FP8 MTP KV cache `#626` [-42.91% VRAM, 0-ULP], tight-VRAM TrellisMX export `#547`, `--deterministic-moe` `#526`, in-place steering `#525` |
| `local-inference-lab/flashinfer` | **76** | 10 | [PRs](https://github.com/local-inference-lab/flashinfer/pulls?q=is%3Apr+author%3Ajcartu) | SM120 CuTe-DSL/b12x kernels, active SM/Green Context clamp `#642`, compact-N64 W4A8-MX prefill `#602`, Lamport TP4 finalize `#532`, `combine_norm`/`paged_nvfp4`/`bf12_csr_gemv`/`varlen` contract hardening (`#771`, `#773`, `#775`, `#782`, `#784`, `#785`), fused RMSNorm + MXFP8/NVFP4/RoPE FP8 KV (`#372`, `#377`, `#382`, `#384`) |
| `local-inference-lab/hyperflare-diffusion-recipes` | 0 | 24 | [PRs](https://github.com/local-inference-lab/hyperflare-diffusion-recipes/pulls?q=is%3Apr+author%3Ajcartu) | MXFP8 text-encoder quantization, SDPA prefix-KV pool, `--max-denoise-batch 2/4`, 2-GPU CFG-parallel, NVFP4 DiT linear |
| **Total** | **316** | **116** | - | - |

### Community R&D & Ecosystem Verifications

- **Antonio (`repne`):**
  - Independent SM120 silicon reproduction of `repne/isocast` v3: `83.97 us` @ `128K`, `3.38x` KV compression, `1.93x` faster than `b12x` BF16.
  - Evaluation of `repne`'s FP16-P single-pass MMA inside `LocalSpark`'s `FusedGlobalKVTap`: `59.48 -> 53.32 us`, `1.116x`, `cos=0.9999997`.
  - CPU PyTorch verification of `repne`'s 3 zero-runtime-cost quantization improvements: Cauchy-Schwarz `suh`/`svh` fold, FP8 E4M3 grid-snapped `alpha_2=1.6553`, and closed-form Post-SwiGLU least-squares refit (`-41.03%` 2-bit / `-42.62%` 2.5-bit MSE at `0.00%` runtime overhead).
- **Core Stack & Co-Launch Collaborators:**
  - **Brandon M. Music (`@brandonmmusic-max`)** & **Lambda Inc.:** `LocalSpark Mode B` + SM120 MoE/MLA/DSA/MXFP8 kernels.
  - **Eduardo (`ebfio`):** `GB300 SM103` co-launch + `FI#541` inline steering lineage.
  - **`drock01057` (Eidonix):** `2.42` & `2.50 bpw BVT v3.1` weights, Apache-2.0 `eidonix-ai/bvt` megakernels, and PDL barrier fix (`db244009`).
  - **`noel3`:** Forensic `flare inspect` graph-fusion (`1,660 -> 738` nodes) and `spec128/64` catch for BVT3.1 `v3.5.1`.
  - **Festr:** `TrellisMX QAD` research + `TP2-pool` VRAM diet.
  - **AzallazA:** `DCP=2/3/4` KV scaling.
  - **Luke:** Flare `v0.7.7`/`v0.7.8`, `LCM=12`, `--core-parameter`.
  - **Fraser Price:** SM120 decode & VP sampling.
  - With thanks to **Jeremy (`aliasocracy`)**, **Avi (`avifenesh`)**, **`original-el8`**, **`loud1990`** (NVFP4 Muse-Glimmer recipe), **`Maxrio9`** (Muse-Glimmer DFlash-2 foundation), **`nero`**, **`sousekd`**, **`kyozel`**, **`feedback_`**, **`n9mtq4`**, **`pfn0`**, **`aktor-lab`**, **`kilork.`**, **`g35001`**, **`hauhau`**, and **`r_omk`**.

---

## 6. Companion Tooling & Research

- **[`jcartu/warmind-sec-harness`](https://github.com/jcartu/warmind-sec-harness):** Evidence-first security reviews for local LLMs: deterministic config inspection, sandboxed probes, and honest insufficient-evidence verdicts.
- **[`jcartu/lil-abstain-bench`](https://github.com/jcartu/lil-abstain-bench):** Live terminal observatory and paired statistical benchmark for LLM abstention, SQuAD v2.0 grounding, and TruthfulQA MC1.
- **[`jcartu/hyperflare-slot0-study`](https://github.com/jcartu/hyperflare-slot0-study):** Stage-2 `ShadowRecurDepthAttn` Slot-0 (`s_ctx`) trainer, real decode trace collector, and exact 4-metric evaluator for tiered MoE expert prefetching.
- **[`jcartu/wsp-quant-toolkit`](https://github.com/jcartu/wsp-quant-toolkit):** CPU-only spectral edit mapping for BF16/MXFP8/NVFP4 checkpoints and 4-stream Gemma RMSNorm gain-warped MTP diff transport.
- **[`jcartu/burndeck`](https://github.com/jcartu/burndeck):** Multi-GPU and LLM telemetry dashboard with 13 WebGL themes, live tok/s discovery, and TP8 support.

---

## Cryptographic Provenance & Verification

Every current production WARMIND Flare core is Ed25519-signed under `LocalInferenceLab / jcartu` (canonical fingerprint `52bdd3a8dc62a31049a3bb038437e9857678e022f5d02ecc8795ee467cc3bdb8`) and qualified with `XID_DELTA = 0`; qualified DUO cores are additionally verified for `0-ULP` base-weight neutrality at `steering_scale=0.0` and parameter-salted KV prefix-cache isolation (fixed non-DUO cores use static weight edits as documented in Section 4).

- **Trust model, signing verification, & private disclosure:** [`SECURITY.md`](../SECURITY.md)
- **Evaluation protocol (`OOD-15` KL, paired 95% CIs, `lil-bench`, contamination audit):** [`METHODOLOGY.md`](../METHODOLOGY.md)

## Repository Layout

```text
WARMIND/
|-- SECURITY.md                                  # Ed25519 trust model, signing fingerprint, deployment boundaries, disclosure
|-- METHODOLOGY.md                               # 0-ULP neutrality, OOD-15 KL, lil-bench & 5-axis quality protocol
|-- models/
|   `-- registry.yaml                            # Artifact metadata, weights revisions, licenses & hardware fit
|-- serve/
|   |-- warmind-proxy/                           # Zero-unsafe Rust HTTP/SSE steering_scale reverse proxy (tokio + hyper)
|   |-- scale_proxy.py                           # Zero-dependency stdlib Full-Auto steering_scale proxy (JSON + SSE)
|   |-- warmind_gateway.py                       # Universal 4-protocol warmind-auto (0.0 -> 1.0) + pinned alias gateway
|   |-- omlx_warmind_duo.py                      # oMLX v0.8.5 launcher for local sidecars
|   |-- Dockerfile                               # SHA-256-pinned non-root container build for warmind-gateway (:4000)
|   |-- compose/
|   |   `-- docker-compose.yml                   # Loopback warmind-gateway (:4000) w/ healthcheck + optional ui / litellm
|   `-- litellm/
|       `-- duo-config.yaml                      # Optional static LiteLLM config (--profile litellm on :4001)
|-- tests/
|   `-- test_warmind_gateway.py                  # Mock-Flare behavioral & SSE regression suite across all 4 protocols
|-- clients/
|   `-- README.md                                # Step 0 flare run, scale_proxy.py, curl, Python SDK, Aider, Claude Code
|-- patches/
|   `-- flare/                                   # Historical deepseek41 & qwen38 --steering-sidecar recipe patches
|-- results/
|   `-- benchmarks.json                          # Per-series dated/stamped benchmark numbers & raw counts
|-- receipts/
|   `-- v35/                                     # WARMIND-1214 v3.5 public verification pack
|       |-- swe500_regrade_final_report.json     # Audited paired 500 vs 500 SWE-bench Verified re-grade
|       |-- stripped_baseline_audit.json         # 88/88 pre-dirty container chunk audit across 60 images
|       |-- *.jsonl                              # 1,325 per-task JSONL rows
|       |-- verify_0ulp_stock_parity.py          # 1-command 0-ULP stock parity verifier
|       `-- calibration_manifest_commitment.json # Zero-overlap SHA-256 calibration commitment
|-- docs/
|   |-- WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md  # 4x DGX Spark (GB10 / SM121) TP4 export, serve & Auto runbook
|   |-- WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md   # 512 GB Mac Studio oMLX runbook: full & converter modes
|   `-- FLARE_SM_COUNT_REEXPORT_GUIDE.md         # Blackwell SM-count compatibility table, flare inspect & re-export guide
|-- tools/
|   |-- verify.py                                # Offline SHA256SUMS + live DUO / LiteLLM verifier
|   |-- convert_mlx_1214_to_warmind.py           # In-place mlx-community 1214 oQ4e -> WARMIND-1214 converter (132 tensors)
|   |-- checksums/                               # Pinned SHA256SUMS of the 33 modified stock/converted MLX shards (of 82 total)
|   |-- verify_mac_studio.py                     # oMLX OpenAI / Anthropic / tool / vision / DUO / gateway acceptance suite
|   |-- rollout_hf_cards.py                      # Two-phase fail-closed HF card + SHA256SUMS rollout tool
|   |-- render_brand.py                          # Vector-outlined SVG + 2x PNG brand & architecture generator
|   |-- render_charts.py                         # Deterministic dark-mode telemetry chart generator
|   `-- render_cards.py                          # Deterministic HF model card & hub README generator
`-- assets/                                      # All 1600x900 Ferrari telemetry charts, release heroes & brand assets
    |-- brand/                                   # Brand & architecture vectors
    |-- charts/                                  # DeepSeek, Qwen3.8 & Inkling-2 scorecards and scaling charts
    |-- glm54_duo_v3/                            # WARMIND-GLM-5.4-DUO v3.0 hero + 3 charts (Flagship + Rocket)
    |-- mistral5_flash422b/                      # NemoChonk Flash-422B MXFP8 DUO v3.5 hero + 4 charts
    |-- mistral5_flash422b_bvt3/                 # NemoChonk Flash-422B BVT3 2.50 bpw TP2 DUO hero + 3 charts
    |-- mistral5_nano95b/                        # NemoChonk Nano-95B DUO v3.5.1 hero + 3 charts
    |-- mistral5_nano95b_5090/                   # NemoChonk Nano-95B 5090 DUO v3.5 hero + 3 charts
    |-- mistral5_nano95b_localspark/             # NemoChonk Nano-95B LocalSpark DUO v3.5 hero + 4 charts
    |-- muse_glimmer_15_30b/                     # Muse-Glimmer-1.5-30B EXL3 4.0 bpw DUO hero + 3 charts
    |-- muse_glimmer_15_30b_bvt/                 # Muse-Glimmer-1.5-30B BVT 6.00/4.50 bpw DUO hero + 3 Ferrari charts
    |-- vanguard_muse_glimmer_hyb/               # Vanguard Muse-Glimmer-1.5-30B HYB-E4M3 4.00/5.50 bpw hero + 2 Ferrari charts
    |-- muse_glimmer_15_30b_nvfp4/               # Muse-Glimmer-1.5-30B NVFP4 DUO hero + 5 charts (5090 + PRO 6000)
    |-- qwen4/                                   # Qwen4-35B-A3B DUO v1.1 / v2 charts
    |-- v14/                                     # WARMIND-1017 1.4.1 DUO CSF charts
    |-- v1214/                                   # WARMIND-1214 DUO CSF v3.5 charts + Mac Studio 512 GB chart
    |-- v1214_v4/                                # WARMIND-1214 BVT33 PAIR8K DUO v4.0 TP2 hero + 3 charts
    |-- v1214_v40/                               # WARMIND-1214 DUO CSF v4.0 hero + 3 charts
    |-- v1214_v41/                               # WARMIND-1214 v4.1 Speed Drop hero + 3 charts
    |-- v1214_bvt31_tp2/                         # WARMIND-1214 BVT3.1 DUO v3.5.1 TP2 hero + 3 charts
    |-- v1214_gb300/                             # WARMIND-1214 DUO v3.5 GB300 SM103 hero + 4 charts
    |-- v1214_lossless_tp2/                      # WARMIND-1214 Lossless CSF TP2 Offload hero + 4 charts
    |-- v1214_trellismx/                         # WARMIND-1214 TrellisMX 2.35 bpw (archived) historical charts
    |-- v1214_trellismx_265/                     # WARMIND-1214 TrellisMX 2.65 bpw v2.2 hero + 3 charts
    `-- warmind-hub-hero.png                     # 1600x900 Ferrari-telemetry flagship hub hero
```

## License & Attribution Boundaries

- **Hub code, configs & generators (`github.com/jcartu/WARMIND`):** MIT ([`LICENSE`](../LICENSE)).
- **Qwen4-35B-A3B derivatives:** `Apache-2.0` (built on unmodified [`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid) / `Qwen/Qwen4-35B-A3B`, plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **DeepSeek-V4.1-Flash 1214 & 1017 derivatives:** `MIT` model weights (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components on Flare cores); `LiL-1.0` applies additionally on `jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF` (derived from LiL's CSF safetensors container).
- **Qwen3.8-Flash-Next derivatives:** `Qwen Community License 1.0` on upstream/Regular/NVFP4 weights; `Local Inference Lab License 1.0 (LiL-1.0)` + `Qwen Community License 1.0` on CSF checkpoints and CSF Flare cores (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **GLM-5.4 derivatives:** Upstream GLM-5.4 weights + Eidonix `PAIR8K 3.30 bpw` quantization + `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components.
- **GLM-5.3-Flash derivatives:** `nvidia-open-model-agreement` (`nvidia/GLM-5.3-Flash-FP4-Local` / `zai-org/GLM-5.3-Flash`, plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **Inkling-2-Mini derivatives:** `Apache-2.0`.
- **Mistral 5 NemoChonk derivatives:** Upstream Mistral AI license (`mistralai/NemoChonk-Flash-422B-A24B-Preview` & `mistralai/NemoChonk-Nano-95B-A7B-Preview`) plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components.
- **Muse-Glimmer-1.5-30B derivatives:** `Apache-2.0` (built on `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, `meta-models/Muse-Glimmer-1.5-30B`, Eidonix `BVT A1-D32 6.00 bpw` & `PAIR8K 4.50 bpw` checkpoints + `eidonix-ai/bvt` / `bvt33-pair8k`, and DFlash-2, plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- Built for and dedicated to the **Local Inference Lab (`LiL`)** community (<https://discord.gg/localinferencelab>).
