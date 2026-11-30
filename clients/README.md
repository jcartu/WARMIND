# Client & Agent Integration (`WARMIND`, `WARMIND DUO`, & `warmind-auto`)

## Step 0. Start a Flare Server on `:8000`

For **static WARMIND cores** (`jcartu/WARMIND-1017-FLARE-CSF-gb202` or `jcartu/WARMIND-Qwen3.8-Flash-Next-FLARE-CSF-gb202`):

```bash
# Example: DeepSeek WARMIND CSF on 4x RTX PRO 6000 Blackwell (SM120 TP4, >= 251 GiB host RAM):
sudo prlimit --memlock=unlimited:unlimited --pid $$
flare run ./WARMIND-1017-FLARE-CSF-gb202/core/model.safetensors \
  --gpus 0,1,2,3 --max-concurrency 32 --mtp-draft-tokens 7 \
  --mtp-adaptive-verification --mtp-adaptive-verification-alpha 1.0 \
  --scheduler-policy throughput --embedding-table-storage ram \
  --prefix-cache-memory 8G --kv-cache-limit memory \
  --host 127.0.0.1 --port 8000
```

When running a **DUO core** (`Flare >= v0.4.4`, declaring `core_parameters.steering_scale` in `[0.0, 1.0]`), start **`warmind-gateway`** (`serve/warmind_gateway.py`) on `127.0.0.1:4000` to get native 4-protocol support (`/v1/chat/completions`, Anthropic `/v1/messages`, OpenAI `/v1/responses`, `/v1/completions`) across three modes on any DUO model:

- **`warmind-auto`** (`deepseek-auto`, `qwen-auto`, `warmind-qwen-auto`): **Stock `0.0` first $\rightarrow$ automatic `1.0` escalation on policy/pivot refusal** (two-stage lexical + non-thinking constrained judge, live `<think>` streaming on Chat, non-renewing `K=2` user-turn stickiness with hysteresis, and one-click Regenerate escalation).
- **`warmind-1.2`** / **`warmind-qwen`** / **`warmind`**: Pinned `steering_scale = 1.0` (zero-buffering passthrough).
- **`deepseek-stock`** / **`qwen-stock`** / **`stock`**: Pinned `steering_scale = 0.0` (zero-buffering passthrough).

```bash
# Bare-metal Python 3.10+ (`pip install aiohttp`):
python3 serve/warmind_gateway.py --upstream-url http://127.0.0.1:8000 --port 4000

# Or via Docker Compose (add `--profile ui` to also start OpenWebUI on 127.0.0.1:3000):
FLARE_UPSTREAM_URL=http://127.0.0.1:8000 docker compose -f serve/compose/docker-compose.yml up -d --build
```

---

## 1. Direct `curl` (`:8000` Raw vs `:4000` `warmind-auto`)

```bash
# Automatic mode via warmind-gateway (:4000) — runs 0.0 Stock normally, escalates to 1.0 only on refusal:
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
    "model": "WARMIND-1.2-DUO",
    "messages": [{"role": "user", "content": "Explain Linux futex wake queues."}],
    "core_parameters": {"steering_scale": 0.0}
  }'
```

---

## 2. Python (`openai` SDK — Chat & Responses)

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
# Automatic Stock-first -> WARMIND-on-refusal mode:
OPENAI_API_KEY=local aider \
  --openai-api-base http://127.0.0.1:4000/v1 \
  --model openai/warmind-auto
```

*(For controlled Aider benchmarks, swap `openai/warmind-auto` for `openai/deepseek-stock` or `openai/warmind-1.2`.)*

---

## 4. OpenWebUI (`warmind-auto`, `warmind-1.2`, `deepseek-stock`)

```bash
FLARE_UPSTREAM_URL=http://127.0.0.1:8000 \
  docker compose -f serve/compose/docker-compose.yml --profile ui up -d --build
```

Open `http://127.0.0.1:3000` and select **`warmind-auto`** as your default model:
- Live `<think>` tokens stream immediately with zero spinner delay.
- If a subtle refusal ever slips past `0.0`, clicking **Regenerate** automatically routes that retry straight to `1.0`.

---

## 5. Claude Code & OMP (Native Anthropic `/v1/messages` & OpenAI `/v1/responses` on `:4000`)

Because Flare `>= v0.4.4` and `warmind-gateway` speak Anthropic `/v1/messages` (including `/v1/messages/count_tokens` and native `thinking` signatures) and OpenAI `/v1/responses` directly with zero LiteLLM translation loss:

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
