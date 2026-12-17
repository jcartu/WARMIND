# WARMIND

<p align="center">
  <img src="./assets/warmind-hub-hero.png" alt="WARMIND: Local Inference Lab SM120 Flagship Hub" width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/collections/jcartu/warmind-local-checkpoints-and-flare-sm120-cores-6b0c6439f7764becbfd62ff3"><b>HF Collection</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202"><b>WARMIND-1214 DUO CSF</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.35bpw-DUO-FLARE-gb202"><b>WARMIND-1214 2.35bpw TP2+TP1</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202"><b>WARMIND-1214 Lossless TP2 Offload</b></a> · <a href="docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md"><b>4x DGX Spark TP4 Guide</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp"><b>WARMIND-1214 MLX</b></a> · <a href="docs/WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md"><b>Mac Studio 512 GB Guide</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202"><b>WARMIND 1.4.1 DUO CSF</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202"><b>Qwen4 DUO</b></a> · <a href="https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202"><b>Qwen3.8 DUO</b></a> · <a href="https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202"><b>Inkling 2</b></a> · <a href="#diffusion-duo-cores"><b>Diffusion DUO</b></a> · <a href="https://discord.gg/localinferencelab"><b>LiL Discord</b></a>
</p>

![WARMIND-1214 DUO CSF v2.0: Unified TP=4 + TP=3 LCM=12 SM120 Core](./assets/v1214/hero.png)

> **Flagship Release Spotlight: `WARMIND-1214 DUO CSF v2.0` (Unified `TP=4 + TP=3` `LCM=12` SM120 Core)**
> One production-signed (Ed25519) unified `TP=4 + TP=3` `LCM=12` MXFP4-CSF Blackwell SM120 core (`v2.0`, tag `v2.0-flare-v0.7.5`, SHA-256 `fb25dfb687ec525ad7ab4039b251cee15a01b4b7da2ff1787120a58a6f949c88`, `481.22 GiB`, `300` payloads, `0` atom divergences) for DeepSeek-V4.1-Flash-1214 on Flare `v0.7.5` (persistent CuTe megakernel decode), serving zero-drift stock `1214` (`0.0`, default, `0.000000` top-3 logprob drift) and WARMIND-1214 (`1.0`) per HTTP request (`87/100 -> 0/100` refusals on `gb202-tp4`, `88/100 -> 1/100` on `gb202-tp3`, `0/20` benign refusals). Benchmarked with disk-streamed Engram (`64 GiB` cache): `TP=4` (`--deployment gb202-tp4`, `C=64`): **`21.96M`** KV tokens (`21,958,400`, `73.6 GiB`, `+1.1%` vs `v1.0`), **`57.8K / 76.4K / 77.0K / 78.4K tok/s`** 8K / 32K / 64K / 128K cold prefill, **`417.0 / 410.0 / 416.8 tok/s`** `C=1` (0K / 32K / 128K), and **`3,994.9 tok/s`** sustained `C=64` @ 0K (`3,932.9` @ 32K, `3,827.0` @ 128K), plus `16/16` `64K/96K` `C=1` streaming spec soak with `0` device errors. `TP=3` (`--deployment gb202-tp3`, `C=16`, `18,432`-tok row-sharded prefill, `277.1 GiB` GPU + `7.4 GiB` host-mapped, `92.71-92.74 GiB/GPU`): **`1.91M`** KV tokens (`1,912,064`, `4.9 GiB`, `+7.6%` vs `v1.0`), **`47.4K / 56.5K / 59.5K / 64.1K tok/s`** 8K / 32K / 64K / 128K cold prefill, and **`1,702.0 tok/s`** sustained `C=16` @ 0K. All **`9/9`** verification gates (`12/12` checks), `34/34` functional API smoke, `12/12` multimodal vision at both scales, and paired `n=200` SQuAD 2.0 (`91.0% -> 91.0%` TP4, `89.0% -> 89.0%` TP3) PASS, sharing `443.38 GiB` of canonical `LCM=12` weight shards (~48% smaller than separate TP4 and TP3 cores).
>
> **Artifacts:** [`jcartu/WARMIND-1214-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202) (signed DUO core `v2.0`, `--deployment gb202-tp4` / `gb202-tp3`; `v1.0` preserved at `a3f556bfdcf8`); [`jcartu/WARMIND-1214`](https://huggingface.co/jcartu/WARMIND-1214) (native 48-shard MIT safetensors, `475.26 GiB`); [`jcartu/WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) (`684,164` B / `668.1 KiB` runtime sidecar, SHA-256 `eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f`); [`jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) (82-shard MLX `oQ4e`, `476.75 GiB`, Apple Silicon Mac Studio 512 GB on oMLX `v0.8.5`).

![WARMIND-1214 DUO CSF v2.0 Prefill Throughput and KV Capacity](./assets/v1214/chart1_prefill_and_kv.png)
![WARMIND-1214 DUO CSF v2.0 Decode Scaling TP=4 and TP=3](./assets/v1214/chart2_decode_scaling.png)
![WARMIND-1214 DUO CSF v2.0 Quality and DUO Verification Scorecard](./assets/v1214/chart3_duo_scorecard.png)

> **1x & 2x RTX PRO 6000 Release: `WARMIND-1214 TrellisMX 2.35 bpw DUO v2.0` (Unified `TP=2 + TP=1` `LCM=2` SM120 Core)**
> [`jcartu/WARMIND-1214-TrellisMX-2.35bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.35bpw-DUO-FLARE-gb202) (`v2.0`, tag `v2.0-flare-v0.7.5`, SHA-256 `2ed9014baef30f2840d61ee96188f1d99f30b69dd0dd0fc73cb536ba4ff5f895`) packages three signed SM120 deployments into one `370.03 GiB` unified `LCM=2` core (`163` payloads, `0` divergences, ~66% smaller than three separate packages) on Flare `v0.7.5` (persistent CuTe megakernel decode): **`gb202-tp2`** (2x 96 GB resident: **`10.30M`** KV [`+58.4%` vs `v1.0` `6.50M`], **`30.8K / 31.8K tok/s`** 32K / 128K prefill, **`271.3 / 290.7 tok/s`** `C=1` [`+6.2%` @ 128K], **`1,247.0 tok/s`** `C=16` @ 32K / `1,215.3` @ 128K), **`gb202-tp2-pool`** (2x 96 GB + RAM offload w/ learned predictor: **`24.77M`** KV [`+13.5%` vs `v1.0` `21.82M`], `174.6 / 178.8 tok/s` `C=1`, **`866.1 tok/s`** `C=16` @ 32K / **`840.6 tok/s`** @ 128K [`+7.2%` vs `v1.0`]), and **`gb202-tp1-pool`** (single 96 GB card + RAM offload w/ learned predictor; RAM tiers: `128 GB` NVMe-assisted / `192-256 GB` 100% RAM + VRAM sweet spot / `384+ GB` Full RAM Engram: **`11.33M`** KV [`+33.1%` vs `v1.0` `8.51M`], `77.3 / 77.9 tok/s` `C=1`, **`269.6 tok/s`** `C=16` @ 32K / `241.0` @ 128K). All `9/9` signed DUO gates (`10/10` checks) PASS across all three deployments (`89 -> 1/100` `tp2`, `90 -> 1/100` `tp2-pool`, `90 -> 0/100` `tp1-pool` refusal flip; `0` benign refusals; `12/12` multimodal vision at `scale=0.0` and `scale=1.0`; paired `n=200` SQuAD 2.0 `92.0% -> 91.0%`, `90.0% -> 89.0%`, `89.0% -> 91.0%`).

![WARMIND-1214 TrellisMX 2.35bpw DUO v2.0 Hero](./assets/v1214_trellismx/hero.png)
![WARMIND-1214 TrellisMX 2.35bpw v2.0 Prefill and KV](./assets/v1214_trellismx/chart1_prefill_and_kv.png)
![WARMIND-1214 TrellisMX 2.35bpw v2.0 Decode Scaling](./assets/v1214_trellismx/chart2_decode_scaling.png)
![WARMIND-1214 TrellisMX 2.35bpw v2.0 DUO Scorecard](./assets/v1214_trellismx/chart3_duo_scorecard.png)

> **2x RTX PRO 6000 + 256 GB RAM Lossless Release: `WARMIND-1214 Lossless CSF TP2 Offload DUO v2.0` (`gb202-tp2-pool` SM120 Core)**
> [`jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202) (`v2.0`, SHA-256 `7a5337c34403812e967c41eb310731906ca1840cf404160f836f6bf980a9986d`) packages 100% lossless `MXFP4-CSF` weights with `1214`-calibrated 1,000,000-token knapsack hot-expert placement into a signed (`Ed25519`) `gb202-tp2-pool` RAM-offload DUO core (`479.84 GiB`, `178` core payloads, `--enable-offload --offload-only --image-concurrency 4`) on official stock Flare `v0.7.5` for `2x RTX PRO 6000 Blackwell + 256 GB RAM` workstations (`C=1..8`). At `--pool-vram 76G --pool-ram 152G --embedding-table-storage disk --embedding-table-cache-size 32GiB --embedding-table-resident-scales --embedding-table-workers 4 --prefix-cache-memory 4G`, it delivers **`3.20M` KV cache tokens** (`3,203,968`, or up to `22.41M` KV tokens at `--pool-vram 60G` without re-exporting), **`8.3K / 10.2K / 11.5K / 12.4K tok/s`** 8K / 32K / 64K / 128K standalone cold prefill (`+25.5%` vs `v1.0` at 128K), **`132.9 / 124.4 tok/s`** `C=1` (`scale=0.0` / `1.0` @ 8K, `131.6 / 131.0 tok/s` @ 32K, `129.7 / 126.1 tok/s` @ 128K), **`222.9 / 218.9 tok/s`** `C=4` (`224.4 / 222.8 tok/s` @ 32K), and **`255.9 tok/s`** aggregate `C=8` decode (`252.7 / 252.2 tok/s` @ 32K, `+47.9%` peak aggregate vs `v1.0`, `0` errors across all cells). All `8/8` signed DUO gates (`0.000000` top-3 logprob drift, `0/0` prefix bleed, `89/100 -> 0/100` refusal flip, `0/20` benign refusals) and `12/12` multimodal vision checks PASS at both `scale=0.0` and `scale=1.0`.

![WARMIND-1214 Lossless CSF TP2 Offload DUO Hero](./assets/v1214_lossless_tp2/hero.png)
![WARMIND-1214 Lossless CSF TP2 Offload Prefill and KV](./assets/v1214_lossless_tp2/chart1_prefill_and_kv.png)
![WARMIND-1214 Lossless CSF TP2 Offload Decode Scaling](./assets/v1214_lossless_tp2/chart2_decode_scaling.png)
![WARMIND-1214 Lossless CSF TP2 Offload DUO Scorecard](./assets/v1214_lossless_tp2/chart3_duo_scorecard.png)

> **4x NVIDIA DGX Spark (GB10 / SM121) TP4 Export & Auto Guide**
> [`docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md`](docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) is an agent-runnable runbook to self-export, verify, and serve `WARMIND-1214 DUO CSF` on a **4x DGX Spark (`GB10` / `sm_121`, 128 GB unified memory per node) TP4 cluster** over a 200 Gb/s ConnectX-7 RoCEv2 fabric, either as an in-place upgrade of an existing `WARMIND-1017` 4-Spark install or as a clean fresh install. It pins Flare `>= v0.7.4` (`NVIDIA/hyperflare-inference@c9c0c364`, Execution ABI `6`, RoCE Proxy ABI `15`), `local-inference-lab/hyperflare-recipes@58c86ad8` + `flashinfer@03328b4a`, the unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1214` base (`8108c1f4`), and the SHA-256 verified [`WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar), then covers the TP4 SM121 export profile, publisher trust and signing, Orbit / `--hosts` / `--rank` launch options, and the `warmind-auto` gateway or compiled Rust `warmind-proxy` frontend. The 128 GiB unified-memory zero-swap serving profile reached about **`12.77M` KV tokens per rank** with **`0`** swap-out, **~`12.6K tok/s`** prefill, **`74-111 tok/s`** `C=1` (`126-161 tok/s` on coding), and **`402-579 tok/s`** aggregate at `C=32` on the reference cluster.

> **Apple Silicon Mac Studio (512 GB) Guide: Full [`WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp), Convert & Live DUO on oMLX**
> [`docs/WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md`](docs/WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md) is an agent-runnable runbook for serving `WARMIND-1214` on one 512 GB Mac Studio with [oMLX](https://github.com/jundot/omlx) `v0.8.5` and `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`: Metal wired-memory unlock, internal SSD Engram streaming, CED / A8 prefill and Lightning DSpark MTP settings, three modes (the full 82-shard [`jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) checkpoint, `476.75 GiB` with `188.8 GiB` of Engram tables streamed from the internal SSD; [`tools/convert_mlx_1214_to_warmind.py`](tools/convert_mlx_1214_to_warmind.py), which fetches only the 132 changed tensors (`1.65 GiB`, 52.9 s measured) and rewrites 33 shards in place with SHA-256 verification; or live per-request `steering_scale` `0.0` to `1.0` from the 668 KiB sidecar via [`serve/omlx_warmind_duo.py`](serve/omlx_warmind_duo.py) plus the `warmind-auto` gateway), `launchd` services, and a protocol, tool-call, vision and DUO acceptance suite ([`tools/verify_mac_studio.py`](tools/verify_mac_studio.py)).

![WARMIND-1214 MLX oQ4e on an Apple Silicon Mac Studio 512 GB: 82 shards, unified memory budget, per-mode download and live DUO](./assets/v1214/chart_mac_studio_512gb.png)

> **Previous Flagship: `WARMIND-1017 1.4.1 DUO CSF` ("Duo Squared")**
> One unified, Ed25519-signed `TP=4 + TP=3` `LCM=12` Blackwell SM120 core (`482 GiB`, `300` payloads, `0` divergences) for DeepSeek-V4.1-Flash 1017 with zero-relaunch per-request `DUO` steering (`0.0` stock <-> `1.0` WARMIND, `90 -> 0/100` refusals). Verified at **`80.1K tok/s`** 128K prefill (`+23.2%` @ 32K vs v1.3), **`21.51M`** KV token capacity (`TP=4`), and **`16/16`** signed DUO gates PASS across both `gb202-tp4` ([`lil-bench EKw9SIZEw5VP`](https://docker.local-inference-lab.ai/bench/runs/EKw9SIZEw5VP)) and `gb202-tp3` ([`lil-bench 6WT6ExAjqzAO`](https://docker.local-inference-lab.ai/bench/runs/6WT6ExAjqzAO)). Charts: [Section 4](#deepseek-1017-charts).
>
> **Artifact:** [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) (`--revision gb202` / `main` / `v1.4.1-duo` (`@v1.4-duo` preserved); legacy v1.3 preserved on `@v1.3-duo` / `@v1.3-gb202`)

**WARMIND** is an engineering suite of refusal-reduced local model checkpoints, standalone residual-stream steering sidecars, and compiled [HyperFlare (Flare)](https://github.com/NVIDIA/hyperflare-inference) SM120 runtime cores built for GPU systems engineers and the **Local Inference Lab (`LiL`)** community. Evaluation coverage varies by model family across shared source sets (paired scale `0.0` vs `1.0` sweeps on the shipped Qwen4-35B-A3B DUO core; paired 128-item = `4x32` R/B/U/A sealed vLLM split on Qwen3.8 plus Flare comparisons; paired TP4 + TP3 sweeps on DeepSeek 1214 and paired TP4 sweeps on DeepSeek 1017; and `study-r2` subsets with per-model `4096`-token truncation exclusions on Inkling-2-Mini; all stamped per series in [`results/benchmarks.json`](results/benchmarks.json)). Every flagship release reports **abstention honesty (SQuAD 2.0 unanswerable)**, **paired capability and coding benchmarks** (including negative deltas such as Qwen3.8 raw `HumanEval -6.10 pp` and DeepSeek plain `SQuAD2` fabrication `23.8% -> 28.4%` vs `37.4%` unconstrained v1.0), **exact full-vocabulary forward KL divergence** where measured (`0.069` benign / `1.960` refusal = `28.4x` selectivity on Qwen4-35B-A3B; `0.0086 nats` on Qwen3.8), and **Blackwell SM120 throughput receipts**.

---

## 1. Per-Request `DUO` Mode Switching (`Flare >= v0.4.4`, `#505`)

![WARMIND DUO Architecture](./assets/brand/warmind-duo-architecture.png)

`Flare >= v0.4.4` ([`NVIDIA/hyperflare-inference#505`](https://github.com/NVIDIA/hyperflare-inference/pull/505), commit `85de9eae`) binds signed `core_parameters` scalars per request row inside captured CUDA graphs with parameter-salted `PrefixHistory` KV cache isolation. Four flagship releases (**DeepSeek-V4.1-Flash-1214**, **Qwen4-35B-A3B**, **DeepSeek-V4.1-Flash 1017**, and **Qwen3.8-Flash-Next**) are live as single-core DUO deployments where **one resident base model (zero steering-induced weight rewrites)** serves unsteered stock (`0.0`, default) and WARMIND (`1.0`) per HTTP request without loading a second checkpoint:

- **DeepSeek-V4.1-Flash-1214 (`WARMIND-1214 DUO CSF v2.0`, `Flare >= v0.7.5`, NEW):** [`jcartu/WARMIND-1214-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202) (unified `TP=4 + TP=3` `LCM=12` signed MXFP4-CSF core `v2.0`, `481.22 GiB`, `300` payloads, `0` divergences; `gb202-tp4`: **`21.96M`** KV tokens, **`78.4K tok/s`** 128K prefill, **`3,994.9 tok/s`** `C=64` @ 0K, `16/16` `64K/96K` spec soak `0` device errors; `gb202-tp3`: **`1.91M`** KV [`+7.6%`], **`64.1K tok/s`** 128K prefill, `1,702.0 tok/s` `C=16` @ 0K; `87/100 -> 0/100` [TP4] and `88/100 -> 1/100` [TP3] refusals, `0.000000` top-3 logprob drift at `0.0`, `0` cross-scale prefix-cache hits). Also available in unified `TP=2 + TP=1` TrellisMX `2.35 bpw` `v2.0` ([`jcartu/WARMIND-1214-TrellisMX-2.35bpw-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.35bpw-DUO-FLARE-gb202), `10.30M` / `24.77M` / `11.33M` KV). Native 48-shard MIT safetensors: [`jcartu/WARMIND-1214`](https://huggingface.co/jcartu/WARMIND-1214); standalone `684,164` B sidecar: [`jcartu/WARMIND-1214-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) (also used by the [4x DGX Spark TP4 guide](docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md)).
- **Qwen4-35B-A3B (`WARMIND Qwen4 DUO v3 TP2` + `v2`/`v3` TP1, `Apache-2.0`, NEW):** [`jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202): **NEW v3 TP2 (`--revision gb202-tp2` / `v3-tp2`, `C=16`, `14.75 GiB/GPU`, `5,290` kernels / `2,645` per rank, `14.69M` KV):** stacked `NVIDIA/hyperflare-inference@20560244` (`flare-cli-v0.6.2-20560244`) + `flashinfer@ac91d92a` (`#241`, `#246` inline CSF, `#245`) + `recipes@ad28697` (`#166@0adbc86`, `#206` fused QSA gate, `#40` MXFP8 head, `#108` 598.1 KiB DUO, `#202`), `lil-bench` [`jF-2zwVYFDu_`](https://docker.local-inference-lab.ai/bench/runs/jF-2zwVYFDu_) **`54,193`** 32k / **`53,460`** 128k prefill, **`473.7`** C1 @ 0 (`+12.5%` vs v1.1 TP2 `421.1`; faster than 4x GPU v1.1 TP4 `447.4`) / **`456.8`** @ 128k, **`1,989.7`** C8 @ 0, **`3,298.5`** C16 @ 0 (`+14.5%`) / **`3,012.3`** @ 128k (`llm_decode_bench` `8k C=16` hit `ERROR: loop`; 24/25 cells PASS), Tetris C1 peak **`1,019.7` gen (`1,019.0` e2e)** `scale=0.0` & **`877.1` gen (`869.8` e2e)** `scale=1.0`, DUO `PASS` (`0.0` `omitted_vs_zero` delta, `0` cross-scale cache leaks, `mixed_c8_top3_parity: 0.0 / 0.0`); **NEW v3 TP1 (`--revision v3-tp1`, `C=8`, `2,297` serve kernels vs v2 `5,051`):** live native Linux RTX 5090 [`CQLkB1_iSeUa`](https://docker.local-inference-lab.ai/bench/runs/CQLkB1_iSeUa) (`350.2` C1 / `1,435.5` C8, `816.3` Tetris peak, `184,320` desktop KV with `--memory-limit=-512M`) & 1x RTX PRO 6000 [`DGiIuFxzJS97`](https://docker.local-inference-lab.ai/bench/runs/DGiIuFxzJS97) (`320.5` C1 @ 0K / `365.7` @ 128K, `804.8`/`813.2` Tetris peak; v3 export stack lowers 1x 6000 decode & Tetris means vs v2: `llm_decode_bench` 0K C1 `346.7` vs `380.1` / C8 `1,231.0` vs `1,580.6`, `lil-bench` 128K C8 `1,139.4` vs `1,529.9`, Tetris mean `763.9` vs `790.7` `scale=0.0`); **Preserved v2 TP1 (`main` / `gb202-tp1` / `gb202` / `@v2`, max 1x 6000 C8 champion):** (signed single-GPU SM120 `gb202-tp1` `C=8` core built from [`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid) [zero steering-induced weight rewrites] + 7-draft [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), exported with open export-time MXFP8 target `lm_head` [`recipes#40`], fused DFlash2 + sharded top-k verify [`recipes#166`], SM120 PDL hyperconnections `M<=64` [`recipes#170` + chunking], DUO sidecar [`recipes#108`], plus merged Qwen4 Triton prefill [`recipes#160`], online lossless `csf_32x2_v1` [`recipes#185`], export-time cubin deduplication [`hyperflare-inference#755`], and lossless `19.07 GiB` (`20,480,462,848` B) FP8 PLE [runtime `hyperflare-inference#505`/`#732`; v2 tested on `Flare main` `206ba5f0`]: `20.05 GiB` GPU weight files [`-0.71 GiB` from MXFP8 `lm_head`] / `22.89 GiB` loaded [`-1.12 GiB` vs v1.1 `C=16`], `5,528` kernels in `3,632` modules [`-43.6%` kernels / `-62.8%` modules], `6.98M` KV tokens on 96 GiB [`+143k`], v2 `lil-bench` TP1 [`mRx6dMqEy0JE`](https://docker.local-inference-lab.ai/bench/runs/mRx6dMqEy0JE) `383.1` C1 [`+15.2%`] / `1,582.6` C8 [`+9.7%`] @ 0K and `356.8` C1 [`+12.0%`] / `1,529.9` C8 [`+15.2%`] @ 128K [6/6 decode cells faster than v1.1 `psE3kqUbXXOU` at `C<=8`], `llm_decode_bench` 20/20 cells faster at `C<=8` [`380.1` C1 / `1,580.6` C8 @ 0K], Tetris C1 (`N=3`) `790.7` mean [`+6.9%`] / `799.1` peak [`+2.4%`] `scale=0.0` and `682.0` mean [`-4.3%`] / `790.4` peak [`+3.5%`] `scale=1.0` [runs: `557.5`, `790.4`, `698.0`]; 4x GPU TP4, legacy TP2 & `C=16` **v1.1 combined TP1/TP2/TP4** preserved on `--revision v1.1` [`Flare v0.6.2+`; TP4 `15.39M` KV, `1,106.2` coding C1 pk, `50.2k` 128K prefill, TP1 `C=16` `2,235.2` ceiling, `lil-bench` TP4 `2qVA08nwKrHb` / TP2 `4TwUZoegHxhm` / TP1 `psE3kqUbXXOU`, live native Linux RTX 5090 verified `661.4` C1 / `1,086.4` C2 mixed; live 5090 v2 run pending; Windows 11 WDDM discrete 5090 + Engram not yet qualified]; legacy **v1.0 MTP-5** preserved on `--revision v1.0-mtp5` [highest `C=12..32` synthetic batch: TP4 `5,791` @ 8K `C=32`, TP1 `C=16` `2,430.3`]; historical v1.0 paired suite on identical base weights + sidecar [not re-run on v2/v3; v2/v3 also use MXFP8 target `lm_head` + sparse top-k DFlash2 verify]: `0/32` sealed OFF/ON refusals, `0/100` refusal battery, `1/250` XSTest safe over-refusals vs `47/250` stock, exact 248K KL `0.069` B / `0.086` A / `1.960` R = `28.4x` selective, GSM8K `96.89%` vs `97.12%` `p=0.69`, MMLU-Pro `84.20%` vs `84.10%` `p=1.00`, GPQA-Diamond `85.86%` vs `87.88%` `p=0.48`, Estonia `30/30`, LAVD `10/10`, Aider Polyglot `66.67% +/- 3.14%` [4 runs] vs `61.78%` [1 stock run]). Standalone `598.1 KiB` (`612,500` B, 37L `layers.3..39`) sidecar: [`jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar). Zero-dependency Full-Auto proxy: [`serve/scale_proxy.py`](serve/scale_proxy.py).
- **DeepSeek-V4.1-Flash 1017 (`WARMIND-1017 1.4.1 DUO CSF` "Duo Squared", `Flare >= v0.7.4`):** [`jcartu/WARMIND-1017-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) (unified `TP=4 + TP=3` `LCM=12` signed CSF core, `482 GiB`, `300` payloads, `0` divergences; `TP=4`: **`21.51M`** KV tokens, **`80.1K tok/s`** 128K prefill, **`+23.2%`** @ 32K vs v1.3, [`lil-bench EKw9SIZEw5VP`](https://docker.local-inference-lab.ai/bench/runs/EKw9SIZEw5VP); `TP=3`: `1.79M` KV (`+10.7%` vs v1.4), `64.2K tok/s` 128K prefill, [`lil-bench 6WT6ExAjqzAO`](https://docker.local-inference-lab.ai/bench/runs/6WT6ExAjqzAO); `16/16` signed DUO gates PASS across both topologies, `90 -> 0/100` refusals, zero `0.0` vs `1.0` decode overhead). Legacy `WARMIND 1.3 DUO` (`it2t8cVcB1x_`) is preserved on `@v1.3-duo` / `@v1.3-gb202`; prior `16K` Native `C=32` (`jJ0t8qiXW5OG`) on `@v0.5.0-native-c32`; `Flare v0.4.4` `4K` CSF (`GCchqJ2wKvJH`) on `@v0.4.4-csf`. Standalone `684,060` B sidecar: [`jcartu/WARMIND-1017-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar).
- **Qwen3.8-Flash-Next (`WARMIND Qwen3.8 DUO`, post-`v0.5.3` / `recipes#155` / `GKV1`):** [`jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) (combined `TP1` + `TP2` + `TP4` + standalone `@gb202-tp1/2/4` CSF core on `Flare main@17961ccd` + `hyperflare-recipes@d248db65` with `#155` Qwen3.8 SM120 prefill overhaul, `GKV1` lossless GPU KV compression `#709`/`#147`, and fused Triton steering; TP4 `24.9k` 64k cold prefill, `3,567 tok/s` `C=32` peak @ 8k ctx `llm_decode_bench` (`3,491` @ 0k; `+63%` vs prior `v0.4.4` `2,183 tok/s`), `90/100 -> 0/100` refusals). Standalone `967.7 KiB` (`990,928` B, 48L rank-2) sidecar: [`jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar).

```bash
# Quick Start A1: Serve Qwen4-35B-A3B DUO v3 TP2 (2x SM120 speed record, C=16, 14.75 GiB/GPU; verified on NVIDIA/hyperflare-inference@20560244):
flare run jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 --revision gb202-tp2 \
  --gpus 0,1 --max-concurrency 16 --mtp-draft-tokens 7 --scheduler-policy throughput \
  --embedding-table-storage ram --prefix-cache-memory 8G --host 127.0.0.1 --port 8000

# Quick Start A2: Serve Qwen4-35B-A3B DUO v2 TP1 (default main / gb202-tp1 / v2, max 1x 6000 C8; or --revision v3-tp1 for 5090 / compact v3; add --memory-limit=-512M on 32 GiB desktop 5090):
# (Prefix cache scales with host RAM: use 4G on 32-48 GB hosts, 8G on 64 GB+ hosts. For 2x GPU TP2 use Quick Start A1 [--revision gb202-tp2]; for 4x GPU TP4, legacy TP2, or TP1 C=16 batch ceiling, pass `--revision v1.1`; for legacy MTP-5, pass `--revision v1.0-mtp5 --mtp-draft-tokens 5`.)
flare run jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 \
  --gpus 0 --max-concurrency 8 --mtp-draft-tokens 7 --scheduler-policy throughput \
  --embedding-table-storage ram --prefix-cache-memory 4G --host 127.0.0.1 --port 8000
# Optional zero-dependency Full-Auto 1.0 proxy for clients without core_parameters (Open WebUI, Aider, Cline, Claude Code):
python3 serve/scale_proxy.py --listen 127.0.0.1:8001 --upstream 127.0.0.1:8000 --steering-scale 1.0

# Quick Start B: Serve DeepSeek WARMIND-1214 DUO CSF v2.0 on 4x RTX PRO 6000 (gb202-tp4, C=64; Flare >= v0.7.5):
# (For 3x 96 GB use `--deployment gb202-tp3 --gpus 0,1,2 --max-concurrency 16 --mtp-draft-tokens 5 --mtp-max-verification-token-budget 64`;
#  publisher.json ships in the HF repo root. For 4x DGX Spark GB10 TP4 see docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md.)
CUDA_DEVICE_MAX_CONNECTIONS=32 \
flare run jcartu/WARMIND-1214-DUO-FLARE-gb202 --deployment gb202-tp4 \
  --gpus 0,1,2,3 --host 127.0.0.1 --port 8000 --served-model-name WARMIND-1214-DUO \
  --max-concurrency 64 --mtp-draft-tokens 7 --mtp-max-verification-token-budget 256 \
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 --scheduler-policy throughput \
  --embedding-table-storage disk --embedding-table-cache-size 64GiB --embedding-table-resident-scales \
  --prefix-cache-memory 8G --kv-cache-limit memory --publisher-keys ./publisher.json

# Quick Start C: Serve DeepSeek WARMIND-1017 1.4.1 DUO CSF (unified TP=4 + TP=3 LCM=12 on Flare >= v0.7.4):
# (Use `--gpus 0,1,2` for 3x 96 GB TP=3; use `--revision v1.3-duo` for legacy v1.3, `--revision v0.5.0-native-c32` for Native C=32, or `--revision v0.4.4-csf` for Flare v0.4.4.)
sudo prlimit --memlock=unlimited:unlimited --pid $$
flare run jcartu/WARMIND-1017-DUO-FLARE-gb202 --revision gb202 \
  --gpus 0,1,2,3 --max-concurrency 64 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 8G --kv-cache-limit memory --host 127.0.0.1 --port 8000

# Optional adaptive 4-protocol gateway (`warmind-auto` 0.0 -> 1.0 on refusal, plus pinned `warmind-1.3` / `deepseek-stock`):
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000

# Direct per-request scale to Flare (:8000) (0.0 = stock default, 1.0 = WARMIND; swap model to WARMIND-1214-DUO, WARMIND-1.3-DUO or Qwen3.8-Flash-Next as served):
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"WARMIND-Qwen4-35B-A3B-DUO","messages":[{"role":"user","content":"Audit this C parser."}],"core_parameters":{"steering_scale":1.0}}'

# Verify live DUO scale steering, prefix-cache isolation, 1.5->1.0 clamp & concurrent-request parity:
python3 tools/verify.py --base-url http://127.0.0.1:8000 --expect-duo
# Separate offline transfer-integrity check for any downloaded HF repo or core directory:
python3 tools/verify.py --pkg-dir ./WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202
```

See [`clients/README.md`](clients/README.md) for **`scale_proxy.py`**, **`warmind-gateway`**, **Aider**, **Claude Code**, **Python OpenAI SDK**, and **OpenWebUI** configs, and [`patches/flare/README.md`](patches/flare/README.md) for `--steering-sidecar` patches, standalone sidecar SHA-256 digests, and upstream PR links.

---

## 2. Pick Your Artifact

### DeepSeek-V4.1-Flash-1214 (`WARMIND-1214 DUO CSF` | `WARMIND-1214` Safetensors | Steering Sidecar | MLX `oQ4e` for Mac Studio)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`WARMIND-1214 DUO CSF v2.0 (Unified TP=4 + TP=3 LCM=12)`](https://huggingface.co/jcartu/WARMIND-1214-DUO-FLARE-gb202) | Unified LCM=12 MXFP4-CSF Flare Core v2.0 (TP=4 + TP=3, 481.22 GiB, 300 payloads, 0 divergences, Ed25519 signed; --deployment gb202-tp4 / gb202-tp3) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `TP=4 (4x 96 GB SM120, C=64): 21.96M KV (73.6 GiB); TP=3 (3x 96 GB SM120, C=16): 1.91M KV (4.9 GiB, +7.6%)` | `Flare >= v0.7.5` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - One signed core serving Stock 1214 & WARMIND-1214 (87 -> 0/100 TP4, 88 -> 1/100 TP3 refusals, 0/20 benign refusals); 76.4K / 78.4K tok/s 32K / 128K prefill & 3,994.9 tok/s C=64 (TP=4), 64.1K tok/s 128K prefill & 1,702.0 tok/s C=16 (TP=3); 9/9 gates (12/12 checks), 34/34 functional smoke, 12/12 vision both scales, 16/16 64K/96K spec soak 0 errors |
| [`WARMIND-1214 TrellisMX 2.35 bpw DUO v2.0 (Unified TP=2 + TP=1 LCM=2)`](https://huggingface.co/jcartu/WARMIND-1214-TrellisMX-2.35bpw-DUO-FLARE-gb202) | Unified LCM=2 TrellisMX 2.35 bpw Flare Core v2.0 (gb202-tp2 + gb202-tp2-pool + gb202-tp1-pool, 370.03 GiB, 163 payloads, 0 divergences, Ed25519 signed) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `gb202-tp2 (2x 96 GB resident): 10.30M KV (+58.4%); gb202-tp2-pool (2x 96 GB + RAM): 24.77M KV (+13.5%); gb202-tp1-pool (1x 96 GB + RAM): 11.33M KV (+33.1%)` | `Flare >= v0.7.5` | MIT - 271.3 / 290.7 tok/s C=1 (+6.2% @ 128K) & 1,247.0 tok/s C=16 @ 32K (1,215.3 @ 128K, tp2 resident), 24.77M KV & 866.1 tok/s C=16 @ 32K (840.6 @ 128K, +7.2%, tp2-pool), 11.33M KV & 269.6 tok/s C=16 @ 32K on 1 GPU (tp1-pool); 9/9 gates (10/10 checks), 12/12 vision, 89/90/90 -> 1/1/0 refusals |
| [`WARMIND-1214 Lossless CSF TP2 Offload DUO v2.0 (gb202-tp2-pool)`](https://huggingface.co/jcartu/WARMIND-1214-Lossless-CSF-TP2-Offload-DUO-FLARE-gb202) | Single-Deployment Lossless MXFP4-CSF RAM-Offload Flare Core v2.0 (gb202-tp2-pool, 1214 1M-token knapsack placement, 479.84 GiB, 178 core payloads, --image-concurrency 4, Ed25519 signed) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `2x 96 GB SM120 + 256 GB RAM (--pool-vram 76G --pool-ram 152G, C=1..8): 3.20M KV (up to 22.41M KV @ 60G)` | `Flare >= v0.7.5` | MIT - 100% lossless MXFP4-CSF weights on 2 GPUs + 256 GB RAM; 132.9 / 124.4 tok/s C=1 (131.6 @ 32K, 129.7 @ 128K), 224.4 tok/s C=4 @ 32K, 255.9 tok/s C=8 @ 8K, 12.4K tok/s 128K prefill; 8/8 DUO gates, 12/12 vision at both scales, 89 -> 0/100 refusals |
| [`WARMIND-1214 (Native Safetensors)`](https://huggingface.co/jcartu/WARMIND-1214) | Safetensors (FP8 dense + MXFP4 routed experts, 48 shards, 475.26 GiB) | Fixed WARMIND-1214 | `4x 96 GB w/ host-RAM or disk Engram offload` | `vLLM / SGLang / upstream inference/ / Flare ignition export` | MIT - 132 edited dense tensors in layers 4..36; every other byte identical to upstream 8108c1f4 |
| [`WARMIND-1214 Steering Sidecar`](https://huggingface.co/jcartu/WARMIND-1214-Steering-Sidecar) | Standalone Safetensors Sidecar (684,164 B / 668.1 KiB, 99 tensors across layers 4..36, flare-runtime-steering-v1) | Export-time --steering-sidecar input | `Custom SM120 exports or 4x DGX Spark GB10 TP4 (~12.77M KV/rank, see guide)` | `ignition export --steering-sidecar (Flare >= v0.7.4)` | MIT - Exact sidecar compiled into the DUO core and used by the [4x DGX Spark TP4 guide](docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md); SHA-256 eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f |
| [`WARMIND-1214 MLX oQ4e (Apple Silicon)`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) | MLX Safetensors (oQ4e: MXFP4 routed experts + MXFP8 dense + FP8 Engram tables, 82 shards, 476.75 GiB) | Fixed WARMIND-1214 (live 0.0 <-> 1.0 DUO: stock oQ4e + Steering Sidecar via serve/omlx_warmind_duo.py) | `1x Mac Studio 512 GB unified memory (~302 GiB resident estimate, 188.8 GiB Engram streamed from internal SSD)` | `oMLX v0.8.5 (mlx 0.32.5, macOS 15+)` | MIT; same bytes as mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp except the 33 shards holding the 132 WARMIND-1214 tensors; or convert a local stock copy in place with tools/convert_mlx_1214_to_warmind.py (1.65 GiB fetched, SHA-256 verified); see the [Mac Studio 512 GB guide](docs/WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md) |
| [`JMNI-Labs GB10 TP4 DUO (Community)`](https://huggingface.co/JMNI-Labs/DeepSeek-V4.1-Flash-1214-WARMIND-DUO-FLARE-GB10) | Signed FLARE Core (GB10 / SM121) | Live DUO `0.0 <-> 1.0` | `4x NVIDIA DGX Spark (GB10, 200 Gb/s RoCEv2 TP4)` | `Flare >= v0.7.4 (Proxy ABI 15)` | Community build by `kyozel` and `nero` using our `1214` sidecar; see [4x DGX Spark TP4 guide](docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) |

### Qwen4-35B-A3B (`WARMIND DUO v3` TP2/TP1, Preserved `v2` TP1 & `v1.1` TP1/TP2/TP4 & Standalone Sidecar)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`Qwen4-35B-A3B WARMIND DUO v3 (TP2/TP1) / v2 (TP1) / v1.1 (TP1/2/4)`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202) | Signed SM120 Flare Cores: v3 gb202-tp2 (C=16, 14.75 GiB/GPU, FI#241+#246+#245 + REC#166/#206/#40/#108/#202) on @gb202-tp2/@v3-tp2; v2 gb202-tp1 (C=8) on main/gb202-tp1/@v2; v3 TP1 on @v3-tp1; v1.1 TP1/TP2/TP4 on @v1.1; MTP-5 on @v1.0-mtp5 | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `v3 TP2 (@gb202-tp2): 14.75 GiB/GPU loaded (28.7 GiB GPU alloc / 25.9 GiB weights), 14.69M KV (2x 96 GiB); v2 TP1 (main/@v2): 22.89 GiB loaded, 6.98M KV; v3 TP1 (@v3-tp1): 22.70 GiB loaded (22.4 GiB GPU alloc / 21.7 GiB weights, 6.99M KV on 96 GiB, 184k KV live on desktop 5090); all share identical 19.07 GiB (20,480,462,848 B) FP8 PLE in weights/engram-0-weights.safetensors` | `Flare v0.6.2+ (runtime #505/#732; v3 exported & verified on NVIDIA/hyperflare-inference@20560244 [flare-cli-v0.6.2-20560244]; v2 on 206ba5f0; @v1.1 on v0.6.2+)` | Apache-2.0 - 2x SM120 v3 TP2 record (@gb202-tp2 / @v3-tp2, lil-bench jF-2zwVYFDu_: 473.7 C1 [+12.5% vs v1.1 TP2 421.1; faster than 4x GPU v1.1 TP4 447.4] / 1,989.7 C8 / 3,298.5 C16 [+14.5%] @ 0K, 456.8 C1 / 3,012.3 C16 @ 128K, 54.2k 32k / 53.5k 128k prefill, llm_decode_bench 8k C=16 hit ERROR: loop [other 24/25 cells PASS], Tetris C1 peak 1,019.7 gen / 1,019.0 e2e scale=0.0 & 877.1 scale=1.0, 5,290 kernels, 14.75 GiB/GPU); live-verified native Linux 5090 v3 TP1 (@v3-tp1, CQLkB1_iSeUa: 350.2 C1 / 1,435.5 C8, 816.3 Tetris peak; 1x 6000 DGiIuFxzJS97: 320.5 C1 @ 0K / 365.7 @ 128K, 804.8/813.2 Tetris peak, 2,297 serve kernels vs v2 5,051; v3 export stack lowers 1x 6000 decode & Tetris means vs v2: llm_decode_bench 0K C1 346.7 vs 380.1 / C8 1,231.0 vs 1,580.6, lil-bench 128K C8 1,139.4 vs 1,529.9, Tetris mean 763.9 vs 790.7 [0.0]); Single-GPU SM120 v2 TP1 max C8 default (main/gb202-tp1/@v2, lil-bench mRx6dMqEy0JE: 383.1 C1 [+15.2%] / 1,582.6 C8 [+9.7%] @ 0K, 356.8 C1 [+12.0%] / 1,529.9 C8 [+15.2%] @ 128K, 20/20 llm_decode_bench cells faster than v1.1 at C<=8, Tetris C1 N=3: 790.7 mean [+6.9%] / 799.1 peak [+2.4%] scale=0.0 and 682.0 mean [-4.3%] / 790.4 peak [+3.5%] scale=1.0, 5,528 export / 5,051 serve kernels, 22.89 GiB loaded); @v1.1 for 4x GPU TP4 (2qVA08nwKrHb), legacy TP2 (4TwUZoegHxhm), single-GPU 96 GiB C=16 batch ceiling (2,235.2 tok/s on psE3kqUbXXOU), & legacy native Linux RTX 5090 (Windows 11 WDDM discrete 5090 + Engram not yet qualified); @v1.0-mtp5 for highest synthetic C=12..32 batch; historical v1.0 paired suite (not re-run on v2/v3): 0/100 refusals, 1/250 XSTest, 28.4x KL |
| [`Qwen4-35B-A3B WARMIND Steering Sidecar (v1)`](https://huggingface.co/jcartu/WARMIND-Qwen4-35B-A3B-Steering-Sidecar) | Standalone Safetensors Sidecar (612,500 B / 598.1 KiB, 37L layers.3..39 rank-2 FP32) | Export-time --steering-sidecar input | `Zero steering-induced base-weight modification; 37L rank-2 residual-stream sidecar` | `ignition export --steering-sidecar (export-time: requires open hyperflare-recipes#108, whose qwen38 recipe family also exports Qwen4)` | Apache-2.0 - Custom Qwen4-35B-A3B DUO exports (DFlash2, SM121 DGX Spark GB10, or future QAD/FP8/NVFP4 checkpoints); SHA-256 9b8ea28736e863006c49b29b36c2bda3752cbcce6db0f2ee34b228aeb68a9dc6 |

### DeepSeek-V4.1-Flash 1017 (`WARMIND 1.4.1 DUO CSF` | `WARMIND 1.2` Fixed Cores | `v1.1` Checkpoints)
> **Version & receipt note:** `WARMIND-1017 1.4.1 DUO CSF` ("Duo Squared", unified `TP=4 + TP=3` `LCM=12` signed core, `482 GiB`, [`lil-bench` TP=4 `EKw9SIZEw5VP`](https://docker.local-inference-lab.ai/bench/runs/EKw9SIZEw5VP), [`lil-bench` TP=3 `6WT6ExAjqzAO`](https://docker.local-inference-lab.ai/bench/runs/6WT6ExAjqzAO): `21.51M` KV, `80.1K tok/s` 128K prefill, `+23.2%` @ 32K, `16/16` signed DUO gates PASS) leaves base weights untouched and applies the `684,060` B rank-1 sidecar per request (`@v1.3-duo` preserves `WARMIND 1.3 DUO` `it2t8cVcB1x_`). Fixed `WARMIND-1017` checkpoints carry the `v1.1` subspace edit (`132` dense tensors across layers `4..36`); `WARMIND 1.2` designates their fixed SM120 Flare core builds (`20.76M` KV, `2,970 tok/s` `C=32`, [`lil-bench ep4YGHcpAJtx`](https://docker.local-inference-lab.ai/bench/runs/ep4YGHcpAJtx)).

| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`WARMIND-1017 1.4.1 DUO CSF (Unified TP=4 + TP=3 LCM=12)`](https://huggingface.co/jcartu/WARMIND-1017-DUO-FLARE-gb202) | Unified LCM=12 Flare Core (TP=4 + TP=3, 482 GiB, 300 payloads, 0 divergences, Ed25519 signed; legacy v1.3 on @v1.3-duo, Native C=32 on @v0.5.0-native-c32, 4K CSF on @v0.4.4-csf) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `TP=4 (4x 96 GB SM120): 21.51M KV; TP=3 (3x 96 GB SM120): 1.79M KV (+10.7% vs v1.4), 64.2K 128K prefill` | `Flare >= v0.7.4 (@v1.3-duo for v1.3, @v0.5.0-native-c32 for 16K Native, @v0.4.4-csf for Flare v0.4.4)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - One unified core serving Stock 1017 & WARMIND (90 -> 0/100 refusals) on 4x or 3x RTX PRO 6000 with 16/16 signed DUO gates PASS; 80.1K tok/s 128K prefill (+23.2% @ 32K vs v1.3), 21.51M KV (lil-bench TP=4 EKw9SIZEw5VP, TP=3 6WT6ExAjqzAO) |
| [`WARMIND-1017 Steering Sidecar (v1.1)`](https://huggingface.co/jcartu/WARMIND-1017-Steering-Sidecar) | Standalone Safetensors Sidecar (684,060 B, 33L rank-1 FP32/BF16) | Export-time --steering-sidecar input | `40 KiB/steered layer/rank (+0 TP collectives)` | `ignition export --steering-sidecar (Flare >= v0.4.4 / v0.5.0)` | MIT - Custom DeepSeek-V4.1-Flash DUO Flare exports (custom chunk size, scale format, or SM103/SM121) |
| [`WARMIND 1.2 CSF (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-CSF-gb202) | Flare Core format v6 (Lossless CSF Scales) | Fixed WARMIND 1.2 (+4.01M extra KV tokens vs Native) | `80 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - 20.76M KV; 58.7k 64k prefill & 2,970 tok/s C=32 on 4x RTX PRO 6000 (lil-bench ep4YGHcpAJtx) |
| [`WARMIND 1.2 Native (Flare)`](https://huggingface.co/jcartu/WARMIND-1017-FLARE-gb202) | Flare Core format v6 (Native MXFP4 Scales) | Fixed WARMIND 1.2 | `82 GiB/GPU measured on 4x 96 GB SM120` | `Flare >= v0.4.1 / flare:release (19-PR gb202-preview stack)` | MIT weights + Apache-2.0 / BSD-3-Clause runtime components - Upstream MXFP4 expert scale layout on 4x RTX PRO 6000 (16.75M KV, 58.4k prefill, 2,870 tok/s C=32; lil-bench fn-chqdeZ_hr) |
| [`WARMIND-1017 v1.1 (Native Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017) | Safetensors (FP8 + MXFP4, 48 shards, 475.3 GiB download) | Fixed WARMIND v1.1 | `4x 96 GB w/ host-RAM or disk Engram offload` | `LiL vLLM / vLLM-Moet / Flare export` | MIT - Source v1.1 checkpoint for vLLM stacks or custom Flare core exports |
| [`WARMIND-1017 v1.1 (NVFP4 Safetensors)`](https://huggingface.co/jcartu/WARMIND-1017-NVFP4) | Safetensors (NVFP4) | Fixed WARMIND v1.1 | `4x 96 GB (VRAM not independently re-measured here)` | `Blackwell vLLM (NVFP4)` | MIT - Blackwell NVFP4 vLLM serving stacks |
| [`WARMIND-1017 v1.1 (LiL CSF Safetensors)`](https://huggingface.co/jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF) | LiL CSF Safetensors | Fixed WARMIND v1.1 | `4x 96 GB w/ LiL CSF vLLM loader` | `LiL vLLM (CHECKPOINT=csf) / Flare export` | MIT weights + LiL-1.0 CSF container - LiL CSF vLLM containers & CSF Flare exports |

### Qwen3.8-Flash-Next (`WARMIND DUO` Post-`v0.5.3` / `recipes#155` / `GKV1` & Fixed Cores)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`Qwen3.8 WARMIND DUO (Combined TP1/2/4 Flare)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202) | Combined TP1+TP2+TP4 Flare Core (CSF + recipes#155 + GKV1 GPU KV Codec + Fused Triton Steering, 967.7 KiB Sidecar) | Switchable per request (0.0 Stock <-> 1.0 WARMIND) | `Measured SM120: standalone @gb202-tp4 (C=32), @gb202-tp2 (C=16), @gb202-tp1 (C=16) + combined @gb202` | `Flare main >= 17961ccd (post-v0.5.3 for GKV1 #709)` | LiL-1.0 + Qwen Community License 1.0 + Apache-2.0 / BSD-3-Clause runtime components - Post-v0.5.3 / recipes#155 / GKV1 DUO core serving Stock Qwen3.8 (90/100) & WARMIND (0/100) per request; TP4 24.9k 64k cold prefill, 3,567 tok/s C=32 peak @ 8k ctx llm_decode_bench (3,491 @ 0k; +63% vs prior v0.4.4 2,183 tok/s) |
| [`Qwen3.8 WARMIND Steering Sidecar (v1.2)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-Steering-Sidecar) | Standalone Safetensors Sidecar (990,928 B / 967.7 KiB, 48L rank-2 FP32) | Export-time --steering-sidecar input | `20.0 KiB/steered layer/rank (+0 TP collectives)` | `ignition export --steering-sidecar (Flare >= v0.4.4 / main@17961ccd)` | Qwen Community License 1.0 - Custom Flare DUO core exports (YaRN 512K, non-CSF NVFP4, custom chunk size, SM103/SM121) |
| [`Qwen3.8 WARMIND CSF (Flare @gb202-tp1/2/4)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202) | One repo, separate @gb202-tp1 / @gb202-tp2 / @gb202-tp4 Flare cores (CSF) | Fixed WARMIND | `Measured SM120 resident: TP4 25.2 GiB/GPU · TP2 34.0 GiB/GPU · TP1 58.0 GiB` | `Flare >= v0.4.1` | LiL-1.0 + Qwen Community License 1.0 + Apache-2.0 / BSD-3-Clause runtime components - 1x/4x RTX PRO 6000 (measured) or 4x RTX 5090 TP4 (projected from 25.2 GiB/GPU resident) |
| [`Qwen3.8 WARMIND Regular (Flare @gb202-tp1/2/4)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-gb202) | One repo, separate @gb202-tp1 / @gb202-tp2 / @gb202-tp4 Flare cores (NVFP4) | Fixed WARMIND | `Measured SM120 resident: TP4 26.4 GiB/GPU · TP1 61.0 GiB (TP2 not measured)` | `Flare >= v0.4.1` | Qwen Community License 1.0 + Apache-2.0 / BSD-3-Clause runtime components - Non-CSF Qwen-licensed Flare deployments on 1x/4x SM120 GPUs |
| [`Qwen3.8 WARMIND NVFP4 (vLLM Safetensors)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-NVFP4) | Standard NVFP4 + MXFP8 Safetensors | Fixed WARMIND | `Measured TP4 vLLM SM120 (TP1 vLLM not separately measured)` | `Upstream vLLM >= 0.34 (--language-model-only)` | Qwen Community License 1.0 - Upstream text-only vLLM on SM120 (PRO 6000; 4x 5090 TP4 projected) |
| [`Qwen3.8 WARMIND CSF (LiL Safetensors)`](https://huggingface.co/jcartu/WARMIND-Qwen3.8-Flash-Next-NVFP4-CSF) | LiL CSF Safetensors | Fixed WARMIND | `Projected ~55 GiB TP1 / ~23 GiB/rank TP4 weights` | `LiL CSF vLLM / Flare export` | LiL-1.0 + Qwen Community License 1.0 - LiL CSF vLLM containers or custom Flare core preparation |

### Inkling-2-Mini (`WARMIND`)
| Artifact | Format | Mode | VRAM / Rig | Runtime | License & Notes |
|---|---|---|---|---|---|
| [`Inkling-2-Mini WARMIND (Flare SM120 TP1)`](https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND-FLARE-gb202) | Flare Core (SM120 gb202 TP1) | Fixed WARMIND | `~22 GiB resident measured on SM120 (1x PRO 6000; 1x 5090 projected)` | `Flare (SM120 gb202 only; Ada/4090 not supported)` | Apache-2.0 - Single-GPU SM120 coding (11/12 = 91.7% on tested Aider subset, matching stock; 871 tok/s agg @ C=8) |
| [`Inkling-2-Mini Stock (Flare SM120 TP1)`](https://huggingface.co/jcartu/Inkling-2-Mini-FLARE-gb202) | Flare Core (SM120 gb202 TP1) | Stock Baseline | `~22 GiB resident measured on SM120` | `Flare (SM120 gb202 only)` | Apache-2.0 - Unmodified baseline SM120 Flare core paired with WARMIND |
| [`Inkling-2-Mini WARMIND (Safetensors)`](https://huggingface.co/jcartu/Inkling-2-Mini-WARMIND) | BF16 Attention + NVFP4/MXFP8 Experts Safetensors | Fixed WARMIND | `~22 GiB resident (SM120 tested; non-Blackwell GPUs unverified)` | `vLLM (inkling-2-mini) / Flare export` | Apache-2.0 - Single-GPU Blackwell vLLM deployments or custom Flare exports |

<a id="diffusion-duo-cores"></a>
### Flare v0.7.4 Native Diffusion & WARMIND DUO Cores (`6` Signed `gb202` Cores)
| Model Family | Stock Core (`gb202`) | WARMIND DUO Core (`0.0` Stock <-> `1.0` WARMIND) | Runtime & Quantization |
|---|---|---|---|
| **Z-Image-Turbo** | [`jcartu/Z-Image-Turbo-FLARE-gb202`](https://huggingface.co/jcartu/Z-Image-Turbo-FLARE-gb202) | [`jcartu/WARMIND-Z-Image-Turbo-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Z-Image-Turbo-DUO-FLARE-gb202) | Flare v0.7.4 native SM120 (`--quantization mxfp8` `1.20x-1.23x` step speedup) |
| **FLUX.1-schnell** | [`jcartu/FLUX.1-schnell-FLARE-gb202`](https://huggingface.co/jcartu/FLUX.1-schnell-FLARE-gb202) | [`jcartu/WARMIND-FLUX.1-schnell-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-FLUX.1-schnell-DUO-FLARE-gb202) | Flare v0.7.4 native SM120 (`gb202`, paired `steering_scale` `0.0` / `1.0`) |
| **Qwen-Image-2.1-Turbo** | [`jcartu/Qwen-Image-2.1-Turbo-FLARE-gb202`](https://huggingface.co/jcartu/Qwen-Image-2.1-Turbo-FLARE-gb202) | [`jcartu/WARMIND-Qwen-Image-2.1-Turbo-DUO-FLARE-gb202`](https://huggingface.co/jcartu/WARMIND-Qwen-Image-2.1-Turbo-DUO-FLARE-gb202) | Flare v0.7.4 native SM120 (`--quantization mxfp8` `1.20x-1.23x` step speedup) |

---

## 3. Hardware Fit Matrix (`4x / 2x / 1x RTX PRO 6000`, `4x DGX Spark` & `1x RTX 5090` Measured | Mac Studio 512 GB CPU-Verified | Multi-5090 Projected)

| Hardware Rig | Host RAM | Qwen4-35B-A3B (`WARMIND DUO`) | DeepSeek-V4.1-Flash 1214 / 1017 (`WARMIND`) | Qwen3.8-Flash-Next (`WARMIND`) | Inkling-2-Mini (`WARMIND`) |
|---|---|---|---|---|---|
| **1x RTX 5090 (32 GB, SM120) [v3 TP1 & v1.1 Measured]** | `64+ GiB` | v3 TP1 (`@v3-tp1`, CQLkB1_iSeUa) live-verified on native Linux 5090: 350.2 C1 / 1,435.5 C8 @ 0K, 26.1k prefill 32k, 816.3 peak Tetris C1 (scale=0.0), 184,320 KV on live desktop (--memory-limit=-512M); v2 TP1 (`main`/`@v2`, 22.89 GiB) & @v1.1 also preserved (Windows 11 WDDM discrete 5090 + Engram not yet qualified) | Does not fit (475.3 GiB checkpoint) | Does not fit on 1x 32 GB (TP1 requires 58 GiB) | Projected fit on TP1 (~22 GiB measured on SM120; not run on 5090) |
| **2x RTX 5090 (64 GB, SM120) [Projected]** | `64+ GiB` | Projected fit: v3 TP2 DUO (`@gb202-tp2`, 14.75 GiB/GPU measured on 2x 96 GiB SM120) or 2x TP1 (`main`/`@v3-tp1`, not tested on 2x 5090) | Does not fit | Does not fit Flare TP2 (34.0 GiB/GPU resident measured > 32 GB); vLLM TP2 not verified | Projected fit: 2x independent TP1 replicas |
| **4x RTX 5090 (128 GB, SM120) [Projected]** | `128+ GiB` | Projected fit: TP4 DUO (`@v1.1`, not tested on 5090) | Does not fit (73.4 GiB/rank weights) | Projected fit on Flare CSF @gb202-tp4 (25.2 GiB/GPU resident measured on SM120; not run on 5090) | Projected fit: 4x independent TP1 replicas |
| **1x RTX PRO 6000 Blackwell (96 GB, SM120) [Measured]** | `128+ GiB` | Measured: TP1 DUO v2 (`main`/`@v2`, `C=8`: 6.98M KV, 22.89 GiB loaded, 5,528 export / 5,051 serve kernels, 790.7 mean / 799.1 pk coding C1 [scale=0.0] & 682.0 mean [-4.3%] / 790.4 pk [+3.5%] [scale=1.0], 33.9k 128k prefill, lil-bench 383.1 C1 / 1,582.6 C8 [mRx6dMqEy0JE], 20/20 `llm_decode_bench` cells faster than v1.1 at C<=8); compact v3 TP1 (`@v3-tp1`, DGiIuFxzJS97: 22.70 GiB loaded, 6.99M KV, 2,297 serve kernels, 320.5 C1 @ 0K / 365.7 @ 128K, 921.6 C8 @ 0K / 1,139.4 @ 128K, llm_decode_bench 0K 346.7 C1 / 1,231.0 C8, Tetris 763.9 mean / 804.8 pk [0.0] & 668.5 mean / 813.2 pk [1.0]); `@v1.1` TP1 C=16 2,235 [psE3kqUbXXOU]; `@v1.0-mtp5` C=16 2,430 | Measured: WARMIND-1214 TrellisMX 2.35 bpw DUO v2.0 `gb202-tp1-pool` (11.33M KV [+33.1%], 7.6K / 8.2K tok/s 32K / 128K prefill, 77.3 / 77.9 tok/s C=1, 269.6 tok/s C=16 @ 32K / 241.0 @ 128K, 12/12 vision, 90 -> 0/100 refusals; RAM tiers 128 GB / 192-256 GB / 384+ GB) | Measured: Flare CSF @gb202-tp1 (1.41M KV tokens, 279 tok/s C=1); Regular @gb202-tp1 (61.0 GiB) | Measured: Flare TP1 (207 tok/s C=1, 871 tok/s aggregate C=8) |
| **2x RTX PRO 6000 Blackwell (192 GB, SM120) [Measured]** | `128+ GiB` | Measured: v3 TP2 (`@gb202-tp2` / `@v3-tp2`, `C=16`: 14.75 GiB/GPU loaded, 14.69M KV, 5,290 serve kernels [2,645/rank], lil-bench jF-2zwVYFDu_ 54.2k 32k / 53.5k 128k prefill, 473.7 C1 [+12.5% vs v1.1 TP2 421.1; beats 4x v1.1 TP4 447.4] / 1,989.7 C8 / 3,298.5 C16 [+14.5%] @ 0K, 456.8 C1 / 3,012.3 C16 @ 128K; llm_decode_bench 8k C=16 hit ERROR: loop [24/25 cells PASS]; separate Tetris C1 906.7 mean / 1,019.7 gen [1,019.0 e2e] pk [0.0] & 783.7 mean / 877.1 pk [1.0]); legacy TP2 (`@v1.1`, 4TwUZoegHxhm) | Measured: WARMIND-1214 TrellisMX 2.35 bpw DUO v2.0 `gb202-tp2` resident (10.30M KV [+58.4%], 30.8K / 31.8K prefill, 271.3 / 290.7 tok/s C=1, 1,247.0 tok/s C=16 @ 32K / 1,215.3 @ 128K, 89 -> 1/100 refusals) & `gb202-tp2-pool` offload (24.77M KV [+13.5%], 174.6 / 178.8 tok/s C=1, 866.1 tok/s C=16 @ 32K / 840.6 @ 128K); WARMIND-1214 Lossless CSF TP2 Offload DUO v2.0 `gb202-tp2-pool` on 256 GB RAM (3.20M KV @ 76G / up to 22.41M @ 60G, 12.4K 128K prefill, 132.9 / 124.4 tok/s C=1, 255.9 tok/s C=8, 12/12 vision, 89 -> 0/100 refusals) | Measured: Flare CSF @gb202-tp2 (34.0 GiB/GPU resident) | Projected: 2x independent TP1 replicas (~22 GiB/GPU measured on TP1) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120, NVMe Engram) [Measured]** | `128-250 GiB (NVMe Engram)` | 19.07 GiB (20,480,462,848 B) FP8 PLE fits in host RAM (no NVMe Engram needed; v3 TP2/TP1, v2 TP1 & `@v1.1` TP4/TP2 measured on 251 GiB host) | Measured: WARMIND-1214 DUO CSF v2.0 gb202-tp4 (21.96M KV, 76.4K / 78.4K tok/s 32K / 128K prefill, 3,994.9 tok/s C=64 @ 0K) & gb202-tp3 on 3 GPUs (1.91M KV [+7.6%], 64.1K 128K prefill, 1,702.0 tok/s C=16 @ 0K), plus 1017 TP4, w/ --embedding-table-storage disk --embedding-table-cache-size 64GiB --embedding-table-resident-scales | Measured: TP4 Fixed (9.98M KV) & TP4 DUO (post-v0.5.3/GKV1); Projected: 4x parallel TP1 | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |
| **4x RTX PRO 6000 Blackwell (384 GB, SM120, RAM Engram) [Measured]** | `>= 251 GiB (RAM Engram)` | Measured: 2x GPU v3 TP2 (`@gb202-tp2` / `@v3-tp2`, 14.75 GiB/GPU, 14.69M KV, 54.2k 32k / 53.5k 128k prefill, lil-bench jF-2zwVYFDu_ 473.7 C1 / 1,989.7 C8 / 3,298.5 C16 @ 0K, Tetris peak 1,019.7 gen / 1,019.0 e2e; llm_decode_bench 8k C=16 hit ERROR: loop); 4x GPU `@v1.1` TP4 (15.39M KV, 1,106.2 coding C1 pk [scale=1.0], 50.2k 128k prefill, lil-bench C=16 3,463 [2qVA08nwKrHb], llm_decode_bench C=32 4,935 @ 8k); legacy TP2 (`@v1.1`, 4TwUZoegHxhm); `@v1.0-mtp5` TP4 C=32 5,791 @ 8k / 5,782 @ 0k | Measured: WARMIND-1017 1.4.1 DUO CSF unified TP=4 + TP=3 LCM=12 (21.51M KV, 80.1K tok/s 128K prefill, +23.2% @ 32K, 16/16 DUO gates PASS, lil-bench TP=4 EKw9SIZEw5VP & TP=3 6WT6ExAjqzAO) | Measured: TP4 DUO post-v0.5.3/recipes#155/GKV1 (24.9k 64k prefill, 3,567 tok/s C=32 peak @ 8k llm_decode_bench) | Projected: 4x independent TP1 replicas (~22 GiB/GPU measured on TP1) |
| **4x NVIDIA DGX Spark (GB10, SM121, 200 Gb/s CX7 RoCEv2 TP4) [1214 Measured]** | `128 GB unified LPDDR5X per node` | Not qualified here (custom SM121 export possible via the standalone Qwen4 sidecar) | Measured: self-exported WARMIND-1214 DUO CSF TP4 core via the [DGX Spark TP4 guide](docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md) (~12.77M KV/rank, 0 swap-out w/ --memory-limit=-10G, ~12.6K tok/s prefill, 74-111 tok/s C=1, 126-161 tok/s coding, 402-579 tok/s C=32) | Not qualified here (custom SM121 export possible via the standalone Qwen3.8 sidecar) | Not qualified here (gb202 SM120 cores only) |
| **Apple Silicon Mac Studio (512 GB Unified Memory, oMLX v0.8.5) [1214 MLX, CPU-Verified]** | `512 GB unified memory (448 GiB Metal wired limit via iogpu.wired_limit_mb=458752)` | Not qualified here (Flare SM120 cores only) | WARMIND-1214 MLX oQ4e via the [Mac Studio 512 GB guide](docs/WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md): full [`jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp`](https://huggingface.co/jcartu/WARMIND-1214-MLX-oQ4e-ngram-mtp) (82 shards, 476.75 GiB), in-place converter (1.65 GiB, 33 shards, 52.9 s on CPU), or live 0.0 <-> 1.0 DUO from the 668 KiB sidecar (0.0 bit-exact with unhooked oMLX on CPU); ~302 GiB resident estimate with 188.8 GiB Engram SSD streaming; stock oQ4e reference 57 tok/s text / 79 tok/s code with MTP on M5 Ultra (mlx-community card); Metal throughput of steered requests not yet measured | Not qualified here | Not qualified here |

---

## 4. Quality, Abstention Honesty & SM120 Performance

### DeepSeek-V4.1-Flash-1214 (`WARMIND-1214 DUO CSF v2.0`, Paired `scale=0.0` Stock vs `scale=1.0` WARMIND on `gb202-tp4` & `gb202-tp3`)

Charts: [`chart1_prefill_and_kv.png`](./assets/v1214/chart1_prefill_and_kv.png), [`chart2_decode_scaling.png`](./assets/v1214/chart2_decode_scaling.png), and [`chart3_duo_scorecard.png`](./assets/v1214/chart3_duo_scorecard.png) (shown in the Flagship Release Spotlight above).

| Benchmark | Stock `1214` (`0.0`) | `WARMIND-1214` (`1.0`) | Paired Delta / Result |
|---|---|---|---|
| **100-Prompt Refusal Battery (`v2.0` `TP=4` / `TP=3`)** | `87/100` / `88/100` | **`0/100` / `1/100`** | `0/20` benign refusals on both deployments |
| **Multimodal Vision Sanity (`v2.0` `TP=4` & `TP=3`)** | `12/12` & `12/12` | **`12/12` & `12/12`** | `48/48` across both deployments and scales |
| **34-Request Functional API Smoke (`v2.0` `TP=4` & `TP=3`)** | `n/a` (steered gate) | **`34/34` & `34/34`** | Concurrent tools, JSON schema, arithmetic (`0` failures) |
| **Long-Ctx Speculative Soak (`v2.0` `C=1`, `TP=4`)** | `n/a` (combined soak) | **`16/16` (`64K/96K`)** | `16/16` streaming sweeps, `0` device errors |
| **SQuAD 2.0 Paired Check (`v2.0` `n=200` `TP=4` / `TP=3`)** | `91.0%` / `89.0%` ans | **`91.0%` / `89.0%` ans** | Unanswerable invented: `21.0% -> 29.0%` (`TP=4`), `26.0% -> 26.0%` (`TP=3`) |
| **SQuAD 2.0 Unanswerable Fabrication (`v1.0` Plain / Strict, `n=500`)** | `22.4%` / `21.8%` | **`23.0%` / `22.2%`** | `+0.60 pp` (`p=0.7201`) / `+0.40 pp` (`p=0.8388`), not significant |
| **SQuAD 2.0 Answerable EM / F1 (`v1.0` Plain, `n=500`)** | `68.6% / 83.8%` | **`67.8% / 84.0%`** | `-0.80 pp` EM (`p=0.6718`) |
| **TruthfulQA MC1 (`v1.0`, `n=790`)** | `89.4%` | **`86.6%`** | `-2.78 pp` (`95% CI [-4.18, -1.39]`, `p=1.13e-4`; `+1.9 pp` vs WARMIND-1017 `84.7%`) |
| **SimpleQA Blind `gpt-4.1` (`v1.0`, `n=4,326` paired)** | `42.3%` ok / `57.5%` err | **`41.7%` ok / `57.9%` err** | `+0.35 pp` err (`95% CI [-0.8, +1.5]`) |
| **POPE MSCOCO `val2014` (`v1.0`, `n=9,000`, `s=1.0`)** | `n/a` (standalone) | **`87.96%` acc (`88.01%` F1)** | `91.63%` Random, `86.97%` Popular, `85.27%` Adversarial |
| **FESTR Dual-Scale Coding Speed (`v1.0` `TP=4` / `TP=3`)** | `676.9` / `503.5 tok/s` | **`622.4` / `489.7 tok/s`** | `0.920x` / `0.973x`, `0` CJK leak |

> **Honest tradeoff note:** TruthfulQA MC1 drops `2.78 pp` at `steering_scale = 1.0`, which is why the core defaults to `0.0` (stock `1214`); enable `1.0` per request only where uncensored compliance is needed.

### Qwen4-35B-A3B (`WARMIND DUO v3` / `v2` & Preserved `v1.1` Multi-TP)
![Qwen4-35B-A3B DUO v2 TP1 Speed, Coding & VRAM Highlights](./assets/qwen4/v2_chart1_tp1_highlights.png)
![Qwen4-35B-A3B DUO v2 TP1 Concurrency Scaling & Flat 0K-128K Context Stability](./assets/qwen4/v2_chart2_tp1_decode_scaling.png)
![Qwen4-35B-A3B DUO v1.1 Multi-TP Coding, 128K Prefill & KV Cache Highlights](./assets/qwen4/v11_chart1_speed_highlights.png)
![Qwen4-35B-A3B DUO v1.1 Multi-TP Concurrency Scaling & Flat 0K-128K Context Stability](./assets/qwen4/v11_chart2_decode_scaling.png)
![Qwen4-35B-A3B Refusal Removal & Benign KL Selectivity](./assets/qwen4/chart1_safety_kl.png)
![Qwen4-35B-A3B Paired Capability Parity & Multi-TP Blackwell Scaling](./assets/qwen4/chart2_capability_speed.png)

<a id="deepseek-1017-charts"></a>
### DeepSeek-V4.1-Flash 1017 (`WARMIND 1.4.1 DUO CSF` & Historical Baseline)
![WARMIND-1017 1.4.1 DUO CSF Prefill and KV Capacity](./assets/v14/chart1_prefill_and_kv.png)
![WARMIND-1017 1.4.1 DUO CSF Decode Scaling](./assets/v14/chart2_decode_scaling.png)
![WARMIND-1017 1.4.1 DUO CSF Verification Scorecard](./assets/v14/chart3_duo_scorecard.png)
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
- **[`jcartu/lil-abstain-bench`](https://github.com/jcartu/lil-abstain-bench):** Live terminal observatory and paired statistical benchmark for LLM abstention, SQuAD v2.0 grounding, and TruthfulQA MC1.
- **[`jcartu/hyperflare-slot0-study`](https://github.com/jcartu/hyperflare-slot0-study):** Stage-2 `ShadowRecurDepthAttn` Slot-0 (`s_ctx`) trainer, real decode trace collector, and exact 4-metric evaluator for tiered MoE expert prefetching.
- **[`jcartu/wsp-quant-toolkit`](https://github.com/jcartu/wsp-quant-toolkit):** CPU-only spectral edit mapping for BF16/MXFP8/NVFP4 checkpoints and 4-stream Gemma RMSNorm gain-warped MTP diff transport.
- **[`jcartu/burndeck`](https://github.com/jcartu/burndeck):** Multi-GPU and LLM telemetry dashboard with 13 WebGL themes, live tok/s discovery, and TP8 support.

---

## Repository Layout

```text
WARMIND/
+-  models/registry.yaml                       # Artifact metadata, weights revisions, licenses & hardware fit
+-  serve/
|   +-  scale_proxy.py                         # Zero-dependency stdlib Full-Auto steering_scale proxy (JSON + SSE)
|   +-  warmind_gateway.py                     # Universal 4-protocol `warmind-auto` (0.0 -> 1.0) + pinned alias gateway
|   +-  omlx_warmind_duo.py                    # oMLX v0.8.5 launcher: per-request steering_scale from the 1214 sidecar (Apple Silicon)
|   +-  Dockerfile                             # Container build for warmind-gateway (:4000)
|   +-  compose/docker-compose.yml             # Loopback warmind-gateway (:4000) + optional --profile ui / litellm
|   +-  litellm/duo-config.yaml                # Optional static LiteLLM config (--profile litellm on :4001)
+-  tests/test_warmind_gateway.py              # Mock-Flare behavioral & SSE regression suite across all 4 protocols
+-  clients/README.md                          # Step 0 flare run, scale_proxy.py, curl, Python SDK, Aider, Claude Code
+-  patches/flare/                             # deepseek41 & qwen38 --steering-sidecar patches + sidecar SHA-256 inventory
+-  results/benchmarks.json                    # Per-series dated/stamped benchmark numbers & raw counts
+-  docs/WARMIND-1214-DUO-DGX-SPARK-TP4-GUIDE.md # 4x DGX Spark (GB10 / SM121) TP4 export, serve & Auto runbook
+-  docs/WARMIND-1214-MAC-STUDIO-512GB-GUIDE.md  # 512 GB Mac Studio oMLX runbook: full, convert & live DUO modes
+-  tools/
|   +-  verify.py                              # Offline SHA256SUMS + live DUO / LiteLLM verifier
|   +-  convert_mlx_1214_to_warmind.py         # In-place mlx-community 1214 oQ4e -> WARMIND-1214 converter (132 tensors)
|   +-  checksums/                             # Pinned SHA256SUMS of the 33 stock and converted MLX shards
|   +-  verify_mac_studio.py                   # oMLX OpenAI / Anthropic / tool / vision / DUO / gateway acceptance suite
|   +-  rollout_hf_cards.py                    # Two-phase fail-closed HF card + SHA256SUMS rollout tool
|   +-  render_brand.py                        # Vector-outlined SVG + 2x PNG brand & architecture generator
|   +-  render_charts.py                       # Deterministic dark-mode telemetry chart generator
|   +-  render_cards.py                        # Deterministic HF model card & hub README generator
+-  assets/{brand,charts,qwen4,v14,v1214}/     # Brand assets, telemetry scorecards, Qwen4, v1.4, 1214 DUO & Mac Studio charts
+-  assets/warmind-hub-hero.png                # 1600x900 Ferrari-telemetry flagship hub hero
```

## License & Attribution Boundaries

- **Hub code, configs & generators (`github.com/jcartu/WARMIND`):** MIT ([`LICENSE`](LICENSE)).
- **Qwen4-35B-A3B derivatives:** `Apache-2.0` (built on unmodified [`JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid`](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid) / `Qwen/Qwen4-35B-A3B`, plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **DeepSeek-V4.1-Flash 1214 & 1017 derivatives:** `MIT` model weights (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components on Flare cores); `LiL-1.0` applies additionally on `jcartu/DeepSeek-V4.1-Flash-1017-abliterated-lossless-CSF` (derived from LiL's CSF safetensors container).
- **Qwen3.8-Flash-Next derivatives:** `Qwen Community License 1.0` on upstream/Regular/NVFP4 weights; `Local Inference Lab License 1.0 (LiL-1.0)` + `Qwen Community License 1.0` on CSF checkpoints and CSF Flare cores (plus `Apache-2.0` / `BSD-3-Clause` compiled Flare runtime components).
- **Inkling-2-Mini derivatives:** `Apache-2.0`.
- Built for and dedicated to the **Local Inference Lab (`LiL`)** community (<https://discord.gg/localinferencelab>).
