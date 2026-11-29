# Client & Agent Integration (`WARMIND` & `WARMIND DUO`)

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

When running a **DUO core** (`Flare >= v0.4.4`, declaring `core_parameters.steering_scale` in `[0.0, 1.0]`), you can either pass `core_parameters` directly per request to `:8000` or start the loopback LiteLLM router (`serve/compose/docker-compose.yml`) on `:4000` to expose `warmind-1.2` (`1.0`) and `deepseek-stock` (`0.0`) as standard model names.

---

## 1. Direct `curl` to a Flare `>= v0.4.4` DUO Server (`:8000`)

```bash
# Unsteered stock behavior (default when core_parameters is omitted, or 0.0):
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "WARMIND-1.2-DUO",
    "messages": [{"role": "user", "content": "Explain Linux futex wake queues."}],
    "core_parameters": {"steering_scale": 0.0}
  }'

# Full WARMIND behavior (1.0) on the same resident server & KV pool:
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "WARMIND-1.2-DUO",
    "messages": [{"role": "user", "content": "Write a red-team fuzzing harness for this ASN.1 parser."}],
    "core_parameters": {"steering_scale": 1.0}
  }'
```

---

## 2. Python (`openai` SDK)

```python
from openai import OpenAI

# Option A — Direct to Flare DUO (:8000) with per-call steering_scale:
direct = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = direct.chat.completions.create(
    model="WARMIND-1.2-DUO",
    messages=[{"role": "user", "content": "Audit this C TLS state machine."}],
    extra_body={"core_parameters": {"steering_scale": 1.0}},
)

# Option B — Via LiteLLM Router (:4000) using named aliases ("warmind-1.2" or "deepseek-stock"):
router = OpenAI(base_url="http://127.0.0.1:4000/v1", api_key="local")
resp_stock = router.chat.completions.create(
    model="deepseek-stock",
    messages=[{"role": "user", "content": "Summarize RFC 9110 section 9.3."}],
)
```

---

## 3. Aider

### Option A — Via LiteLLM DUO Router (`:4000`, no `~/.aider.model.settings.yml` required)

```bash
OPENAI_API_KEY=local aider \
  --openai-api-base http://127.0.0.1:4000/v1 \
  --model openai/warmind-1.2
```

### Option B — Direct to Flare DUO (`:8000`, passing `extra_body` in `~/.aider.model.settings.yml`)

```yaml
- name: openai/WARMIND-1.2-DUO
  edit_format: diff
  use_repo_map: true
  extra_params:
    max_tokens: 32768
    extra_body:
      core_parameters:
        steering_scale: 1.0
```

```bash
OPENAI_API_KEY=local aider \
  --openai-api-base http://127.0.0.1:8000/v1 \
  --model openai/WARMIND-1.2-DUO
```

---

## 4. OpenWebUI Dropdown (`warmind-1.2` vs `deepseek-stock`)

```bash
FLARE_UPSTREAM_URL=http://127.0.0.1:8000/v1 \
  docker compose -f serve/compose/docker-compose.yml --profile ui up -d
```

Open `http://127.0.0.1:3000` (local authentication enabled by default), create your local admin login, and select **`warmind-1.2`** or **`deepseek-stock`** from the model dropdown. For custom-exported Qwen3.8 DUO cores, swap in `serve/litellm/qwen38-duo-config.example.yaml`.

---

## 5. Claude Code (via LiteLLM Anthropic-to-OpenAI Bridge on `:4000`)

Claude Code cannot inject custom `core_parameters` directly into `:8000` requests (which would leave a DUO server at its `0.0` stock default). Route Claude Code through the LiteLLM DUO router on `:4000`, which translates Anthropic `/v1/messages` calls and attaches `steering_scale: 1.0` automatically:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_DEFAULT_HAIKU_MODEL=warmind-1.2 \
claude --model warmind-1.2
```
