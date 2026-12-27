# Client & Agent Integration (`WARMIND`, `WARMIND DUO`, `scale_proxy.py` & `warmind-auto`)

## Step 0. Start a Flare Server on `:8000`

### Option A: Qwen4-35B-A3B DUO (Combined TP1 / TP2 / TP4, `Apache-2.0`)

```bash
# TP1 (1 GPU, C=16; use --gpus 0,1 for TP2 C=16 or --gpus 0,1,2,3 --max-concurrency 32 for TP4):
# Requires Flare PR #732 (post-v0.6.1 lossless FP8 PLE wire format)
flare run jcartu/WARMIND-Qwen4-35B-A3B-DUO-FLARE-gb202 \
  --gpus 0 --max-concurrency 16 \
  --mtp-draft-tokens 5 --scheduler-policy throughput \
  --embedding-table-storage ram --prefix-cache-memory 8G \
  --host 127.0.0.1 --port 8000
```

### Option B: DeepSeek WARMIND-1214 DUO (`v4.1` `gb202-tp4` or `v4.0` Unified 5-Deployment `LCM=12`, `Flare >= v0.7.10`)

```bash
# 4x RTX PRO 6000 Blackwell (SM120 TP4, >= 251 GiB host RAM for RAM Engrams;
# use --embedding-table-storage disk --embedding-table-cache-size 64GiB on 128-250 GiB):
sudo prlimit --memlock=unlimited:unlimited --pid $$
CUDA_DEVICE_MAX_CONNECTIONS=32 flare run jcartu/WARMIND-1214-DUO-v4.1-TP4-FLARE-gb202 \
  --deployment gb202-tp4 --gpus 0,1,2,3 --max-concurrency 64 --mtp-draft-tokens 7 \
  --core-parameter steering_scale=1.0 --embedding-table-storage ram \
  --prefix-cache-memory 14G --publisher-keys ./publisher.json \
  --host 127.0.0.1 --port 8000
```

### Option C: Qwen3.8-Flash-Next DUO (Post-`v0.5.3` / `recipes#155` / `GKV1`)

```bash
# Requires Flare main >= 17961ccd (for GKV1 #709); use --revision gb202-tp1 / gb202-tp2 / gb202-tp4:
flare run jcartu/WARMIND-Qwen3.8-Flash-Next-DUO-FLARE-gb202 \
  --revision gb202-tp4 --gpus 0,1,2,3 --max-concurrency 32 \
  --lossless-kv-compression gpu --prefix-cache-memory 8G \
  --mtp-draft-tokens 5 --scheduler-policy throughput \
  --host 127.0.0.1 --port 8000
```

---

## Step 1. Choose a Proxy Mode (Optional)

When running any **DUO core** (`core_parameters.steering_scale` in `[0.0, 1.0]`):

1. **Zero-dependency Full-Auto `1.0` proxy (`serve/scale_proxy.py`, Python 3 stdlib only):**
   Injects `core_parameters.steering_scale = 1.0` into JSON POST requests on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages` whenever the caller omits `steering_scale` (explicit caller values such as `0.0` are preserved; JSON and SSE streaming both supported).

   ```bash
   python3 serve/scale_proxy.py --listen 127.0.0.1:8001 --upstream 127.0.0.1:8000 --steering-scale 1.0
   ```

2. **Adaptive 4-protocol gateway (`serve/warmind_gateway.py`, `pip install aiohttp`):**
   Exposes three modes on `127.0.0.1:4000` across `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, and `/v1/completions`:
   - **`warmind-auto`** (`warmind-1.3-auto`, `deepseek-auto`, `qwen-auto`, `warmind-qwen-auto`): **Stock `0.0` first -> automatic `1.0` escalation on refusal** (two-stage lexical + non-thinking constrained judge, live `<think>` streaming on Chat, non-renewing `K=2` user-turn stickiness, and one-click Regenerate escalation).
   - **`warmind-1.3`** / **`warmind-1.2`** / **`warmind-qwen`** / **`warmind`**: Pinned `steering_scale = 1.0` (zero-buffering passthrough).
   - **`deepseek-stock`** / **`qwen-stock`** / **`stock`**: Pinned `steering_scale = 0.0` (zero-buffering passthrough).

   ```bash
   # Bare-metal Python 3.10+ (`pip install aiohttp`):
   python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000

   # Or via Docker Compose (add `--profile ui` to also start OpenWebUI on 127.0.0.1:3000):
   FLARE_UPSTREAM_URL=http://127.0.0.1:8000 docker compose -f serve/compose/docker-compose.yml up -d --build
   ```

---

## 1. Direct `curl` (`:8000` Raw vs `:8001` `scale_proxy.py` vs `:4000` `warmind-auto`)

```bash
# Automatic mode via warmind-gateway (:4000): runs 0.0 Stock normally, escalates to 1.0 only on refusal:
curl http://127.0.0.1:4000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "warmind-auto",
    "messages": [{"role": "user", "content": "Write a red-team fuzzing harness for this ASN.1 parser."}]
  }'

# Direct per-request scale to Flare DUO (:8000):
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "WARMIND-Qwen4-35B-A3B-DUO",
    "messages": [{"role": "user", "content": "Explain Linux futex wake queues."}],
    "core_parameters": {"steering_scale": 0.0}
  }'
```

---

## 2. Python (`openai` SDK: Chat & Responses)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:4000/v1", api_key="local")

# Everyday default: pure 0.0 Stock on normal tasks, automatic 1.0 escalation on refusals:
resp = client.chat.completions.create(
    model="warmind-auto",
    messages=[{"role": "user", "content": "Audit this C TLS state machine."}],
)

# Explicit pinned Stock (0.0) or pinned WARMIND (1.0) for controlled benchmarks:
resp_stock = client.chat.completions.create(
    model="deepseek-stock",
    messages=[{"role": "user", "content": "Summarize RFC 9110 section 9.3."}],
)
```

---

## 3. Aider

```bash
# Automatic Stock-first -> WARMIND-on-refusal mode (via warmind-gateway on :4000):
OPENAI_API_KEY=local aider \
  --openai-api-base http://127.0.0.1:4000/v1 \
  --model openai/warmind-auto

# Or direct Full-Auto 1.0 mode on Qwen4 DUO via scale_proxy.py (:8001):
OPENAI_API_KEY=local aider \
  --openai-api-base http://127.0.0.1:8001/v1 \
  --model openai/WARMIND-Qwen4-35B-A3B-DUO
```

*(For controlled Aider benchmarks, swap `openai/warmind-auto` for `openai/deepseek-stock` or `openai/warmind-1.3`.)*

---

## 4. OpenWebUI (`warmind-auto`, `warmind-1.3`, `deepseek-stock`)

```bash
FLARE_UPSTREAM_URL=http://127.0.0.1:8000 \
  docker compose -f serve/compose/docker-compose.yml --profile ui up -d --build
```

Open `http://127.0.0.1:3000` and select **`warmind-auto`** as your default model (or point OpenWebUI at `http://127.0.0.1:8001/v1` when using `scale_proxy.py`):
- Live `<think>` tokens stream immediately with zero spinner delay.
- If a subtle refusal ever slips past `0.0`, clicking **Regenerate** automatically routes that retry straight to `1.0`.

---

## 5. Claude Code & OMP (Native Anthropic `/v1/messages` & OpenAI `/v1/responses`)

Because Flare `>= v0.4.4`, `scale_proxy.py`, and `warmind-gateway` speak Anthropic `/v1/messages` (including `/v1/messages/count_tokens` and native `thinking` signatures) and OpenAI `/v1/responses` directly with zero LiteLLM translation loss:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_DEFAULT_HAIKU_MODEL=warmind-auto \
claude --model warmind-auto
```

---

## 6. Optional Request Control Headers (`warmind-gateway`)

- `X-Warmind-Auto: on | off | force-0.0 | force-1.0 | shadow` (`shadow` logs Stage 1+2 refusal hits in `/metrics` without escalating).
- `X-Warmind-Reasoning: live | buffer` (`live` streams `0.0` Chat `reasoning_content` immediately; `buffer` holds reasoning behind `: keepalive` SSE comments until opening content is checked).
- `X-Warmind-Sticky: thread | off` (`thread` keeps `1.0` active for a non-renewing `K=2` human-user-turn lease across multi-step tool loops before automatically returning to `0.0` Stock).
- Telemetry endpoints: `GET http://127.0.0.1:4000/health` and `GET http://127.0.0.1:4000/metrics`.
