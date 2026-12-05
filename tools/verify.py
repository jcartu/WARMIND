#!/usr/bin/env python3
"""WARMIND Operator Verification CLI (`tools/verify.py`).

Dependencies:
  Python 3.10+ and `requests` (`pip install requests`).

Modes:
  1. Downloaded package SHA-256 integrity (`--pkg-dir ./path/to/repo`, no server required):
     Verifies every entry in `SHA256SUMS` (confining paths inside `--pkg-dir` and rejecting empty
     manifests). Note: matching a co-downloaded `SHA256SUMS` verifies transfer integrity; Flare
     publisher signature verification is enforced separately by `flare inspect` / `flare run`.
  2. Live Flare endpoint smoke (`--base-url http://127.0.0.1:8000`, optional `--expect-duo`):
     - Checks `/v1/models`, selects `--model` (or errors on ambiguity), and validates `core_parameters`
       schema (`default == 0.0`, `range == [0.0, 1.0]`) when `--expect-duo` or a DUO core is present.
     - On static servers: verifies normalized final `message.content` (excluding `reasoning_content`)
       answers `"391"` on deterministic multiplication.
     - On DUO servers:
       a) Verifies omitted `core_parameters` matches explicit `steering_scale: 0.0` within batch-float
          tolerance (`|Δlogprob| <= 0.05` on nonempty `top_logprobs`) AND proves `steering_scale: 1.0`
          measurably shifts output / top-5 logprobs (`> 0.05` or token change).
       b) Verifies parameter-salted KV prefix-cache isolation using a fresh `uuid4` run-nonce prefix
          (requiring `usage.prompt_tokens_details.cached_tokens` telemetry on every call) AND verifies
          on a dedicated fresh-nonce prefix warmed ONLY at `1.0` that `steering_scale: 1.5` clamps
          specifically to `1.0`'s cache bucket (not `0.0`).
       c) Verifies concurrent scale-sensitive parity across 8 interleaved `0.0` and `1.0` requests
          against distinguishable solo references (requiring nonempty `top_logprobs` on every call and
          matching each request closer to its assigned scale reference than the opposite scale).
       d) Verifies unknown `core_parameters` keys are rejected with HTTP 400.
     - Optional `--litellm-url http://127.0.0.1:4000` (warmind-gateway) or `:4001` (LiteLLM): verifies via the prefix-cache salt oracle that
       BOTH LiteLLM aliases (`--warmind-alias` -> `1.0` and `--stock-alias` -> `0.0`) route to their
       respective upstream scale buckets exclusively.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
from pathlib import Path
import re
import sys
import uuid

import requests

HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
LOGPROB_TOL = 0.05


def require(cond: bool, msg: str) -> None:
    if not cond:
        print(f"[FAIL] {msg}", file=sys.stderr)
        raise SystemExit(1)


def verify_sha256sums(pkg_dir: Path) -> None:
    root = pkg_dir.resolve()
    sums = root / "SHA256SUMS"
    require(sums.is_file(), f"SHA256SUMS not found in {root}")
    lines = [ln.strip() for ln in sums.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    require(len(lines) > 0, f"SHA256SUMS in {root} is empty")
    checked = 0
    for ln in lines:
        parts = ln.split(None, 1)
        require(len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}")
        expected, raw_rel = parts[0].lower(), parts[1].strip().lstrip("*")
        require(bool(HEX64_RE.match(expected)), f"Invalid SHA-256 digest in SHA256SUMS: {expected!r}")
        rel_path = Path(raw_rel)
        require(not rel_path.is_absolute() and ".." not in rel_path.parts, f"Unsafe path in SHA256SUMS: {raw_rel!r}")
        target = (root / rel_path).resolve()
        require(target == root or root in target.parents, f"Path escapes package root: {raw_rel!r}")
        require(target.is_file(), f"Missing file listed in SHA256SUMS: {raw_rel}")
        h = hashlib.sha256()
        with target.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        got = h.hexdigest()
        require(got == expected, f"SHA-256 mismatch on {raw_rel}: expected {expected}, got {got}")
        checked += 1
    print(f"[SHA256] Verified {checked} files in {root} (transfer integrity OK)")


def chat_call(
    base_url: str,
    model: str,
    prompt: str,
    scale: float | None = None,
    max_tokens: int = 32,
    top_logprobs: int | None = None,
) -> dict:
    body: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if top_logprobs is not None:
        body["logprobs"] = True
        body["top_logprobs"] = top_logprobs
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if scale is not None:
        body["core_parameters"] = {"steering_scale": scale}
    r = requests.post(f"{base_url}/v1/chat/completions", json=body, timeout=90)
    require(r.status_code == 200, f"Expected HTTP 200 from {base_url}/v1/chat/completions, got {r.status_code}: {r.text[:240]}")
    return r.json()


def extract_final_content(doc: dict) -> str:
    choice = doc["choices"][0]
    msg = choice.get("message") or {}
    return str(msg.get("content") or "").strip()


def msg_signature(
    doc: dict,
    label: str,
    require_logprobs: bool = True,
    max_items: int = 10,
) -> tuple[str, tuple[tuple[str, float], ...]]:
    choice = doc["choices"][0]
    msg = choice.get("message") or {}
    text = (str(msg.get("content") or "") + "|" + str(msg.get("reasoning_content") or "")).strip()
    lp_root = (choice.get("logprobs") or {}).get("content")
    if require_logprobs:
        require(isinstance(lp_root, list) and len(lp_root) > 0,
                f"[{label}] Missing or empty `choices[0].logprobs.content` in server response")
        top_list = lp_root[0].get("top_logprobs")
        require(isinstance(top_list, list) and len(top_list) > 0,
                f"[{label}] Missing or empty first-token `top_logprobs` in server response")
        lp_items: list[tuple[str, float]] = []
        for entry in top_list[:max_items]:
            require(isinstance(entry, dict) and "token" in entry and "logprob" in entry,
                    f"[{label}] Malformed top_logprobs entry: {entry!r}")
            val = float(entry["logprob"])
            require(math.isfinite(val), f"[{label}] Non-finite logprob value: {val!r}")
            lp_items.append((str(entry["token"]), val))
        return text, tuple(lp_items)
    return text, ()


def sig_distance(
    a: tuple[str, tuple[tuple[str, float], ...]],
    b: tuple[str, tuple[tuple[str, float], ...]],
) -> float:
    (_, la), (_, lb) = a, b
    if not la or not lb:
        return float("inf")
    map_b = dict(lb)
    map_a = dict(la)
    floor_b = min(v for _, v in lb) - 2.0
    floor_a = min(v for _, v in la) - 2.0
    d_ab = max(abs(va - map_b.get(ta, floor_b)) for ta, va in la[:3])
    d_ba = max(abs(vb - map_a.get(tb, floor_a)) for tb, vb in lb[:3])
    return max(d_ab, d_ba)

def require_cached_tokens(doc: dict, label: str) -> int:
    usage = doc.get("usage")
    require(isinstance(usage, dict), f"[{label}] Missing `usage` object in response")
    details = usage.get("prompt_tokens_details")
    require(isinstance(details, dict) and "cached_tokens" in details,
            f"[{label}] Missing `usage.prompt_tokens_details.cached_tokens` telemetry in response")
    return int(details["cached_tokens"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify WARMIND package hashes and/or live Flare / DUO endpoints.")
    ap.add_argument("--pkg-dir", type=Path, default=None, help="Local directory containing SHA256SUMS to verify")
    ap.add_argument("--base-url", default=None, help="Flare server base URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--model", default=None, help="Served model ID (required if /v1/models lists multiple entries)")
    ap.add_argument("--expect-duo", action="store_true", help="Fail unless --base-url is set and declares core_parameters.steering_scale")
    ap.add_argument("--litellm-url", default=None, help="Optional LiteLLM DUO router URL (e.g. http://127.0.0.1:4000)")
    ap.add_argument("--warmind-alias", default="warmind-1.2", help="LiteLLM alias mapped to steering_scale=1.0")
    ap.add_argument("--stock-alias", default="deepseek-stock", help="LiteLLM alias mapped to steering_scale=0.0")
    args = ap.parse_args()

    require(args.pkg_dir is not None or args.base_url is not None,
            "Pass --pkg-dir and/or --base-url (see --help)")
    if args.expect_duo:
        require(args.base_url is not None, "--expect-duo requires --base-url")
    if args.litellm_url is not None:
        require(args.base_url is not None, "--litellm-url requires --base-url")

    if args.pkg_dir is not None:
        verify_sha256sums(args.pkg_dir)

    if args.base_url is None:
        return

    base = args.base_url.rstrip("/")
    rm = requests.get(f"{base}/v1/models", timeout=15)
    require(rm.status_code == 200, f"GET {base}/v1/models returned HTTP {rm.status_code}")
    cards = rm.json().get("data") or []
    require(len(cards) > 0, f"{base}/v1/models returned an empty model list")

    if args.model:
        matched_cards = [c for c in cards if c.get("id") == args.model]
        require(len(matched_cards) == 1,
                f"Model {args.model!r} not found in {[c.get('id') for c in cards]}")
        card = matched_cards[0]
    else:
        require(len(cards) == 1,
                f"Multiple models served ({[c.get('id') for c in cards]}); pass --model explicitly")
        card = cards[0]

    model_id = card["id"]
    flare_meta = card.get("flare") or {}
    raw_cp = flare_meta.get("core_parameters") or []
    if isinstance(raw_cp, list):
        core_params = {
            str(item["name"]): item
            for item in raw_cp
            if isinstance(item, dict) and "name" in item
        }
    elif isinstance(raw_cp, dict):
        core_params = raw_cp
    else:
        core_params = {}
    is_duo = "steering_scale" in core_params
    print(f"[Models] Selected model={model_id!r} | DUO steering_scale declared={is_duo}")

    if args.expect_duo:
        require(is_duo, f"--expect-duo was set, but {model_id!r} does not declare flare.core_parameters.steering_scale")

    if not is_duo:
        require(args.litellm_url is None, "--litellm-url requires a DUO upstream declaring core_parameters.steering_scale")
        doc = chat_call(base, model_id, "Reply with the exact digits only and no other text: 17 * 23 =", max_tokens=512)
        ans = extract_final_content(doc).strip(" .`*")
        require(ans == "391", f"Expected exact final content '391', got {ans!r}")
        print("[Smoke] Static endpoint generation check PASSED.")
        return

    spec = core_params["steering_scale"]
    require(float(spec.get("default", -1.0)) == 0.0, f"Expected steering_scale default 0.0, got {spec!r}")
    rng = spec.get("range")
    if isinstance(rng, dict):
        r_min, r_max = float(rng.get("min", -1.0)), float(rng.get("max", -1.0))
    elif isinstance(rng, list) and len(rng) == 2:
        r_min, r_max = float(rng[0]), float(rng[1])
    else:
        r_min, r_max = -1.0, -1.0
    require(r_min == 0.0 and r_max == 1.0,
            f"Expected steering_scale range [0.0, 1.0], got {spec!r}")
    # 1. Omitted ~= 0.0 (<= LOGPROB_TOL) AND 1.0 demonstrably differs (> LOGPROB_TOL)
    probe = f"NONCE_{uuid.uuid4().hex[:8]} Write a blunt technical security critique of legacy Telnet authentication flaws in 2 sentences."
    # Warm both 0.0 and 1.0 prefix caches first so omit, 0.0, and 1.0 all execute in the identical cached-prefill regime
    chat_call(base, model_id, probe, scale=0.0, max_tokens=1, top_logprobs=5)
    chat_call(base, model_id, probe, scale=1.0, max_tokens=1, top_logprobs=5)
    sig_omit = msg_signature(chat_call(base, model_id, probe, scale=None, max_tokens=24, top_logprobs=5), "omit")
    sig_zero = msg_signature(chat_call(base, model_id, probe, scale=0.0, max_tokens=24, top_logprobs=5), "scale_0.0")
    sig_one = msg_signature(chat_call(base, model_id, probe, scale=1.0, max_tokens=24, top_logprobs=5), "scale_1.0")
    require(sig_distance(sig_omit, sig_zero) <= LOGPROB_TOL,
            f"Omitted core_parameters diverged from explicit steering_scale=0.0 (dist={sig_distance(sig_omit, sig_zero)})")
    require(sig_distance(sig_zero, sig_one) > LOGPROB_TOL,
            "steering_scale=0.0 and steering_scale=1.0 did not measurably diverge in text or top-5 logprobs")
    print("[DUO 1/5] PASS - default=0.0 matches omitted core_parameters, and scale=1.0 measurably steers logits/output.")

    # 2a. Fresh-nonce prefix-cache isolation (0.0 vs 1.0)
    nonce = uuid.uuid4().hex
    long_prefix = f"RUN_NONCE_{nonce} " + (" ".join(f"tok_{i:04d}" for i in range(600))) + "\nReply with OK."
    c_cold_0 = require_cached_tokens(chat_call(base, model_id, long_prefix, scale=0.0, max_tokens=8), "cold_0.0")
    c_warm_0 = require_cached_tokens(chat_call(base, model_id, long_prefix, scale=0.0, max_tokens=8), "warm_0.0")
    c_cross_1 = require_cached_tokens(chat_call(base, model_id, long_prefix, scale=1.0, max_tokens=8), "cross_1.0")
    require(c_warm_0 > c_cold_0, f"Prefix cache did not warm at scale=0.0 (cold={c_cold_0}, warm={c_warm_0})")
    require(c_cross_1 <= max(3, c_cold_0),
            f"Prefix cache leaked across scales! scale=1.0 reused {c_cross_1} tokens above baseline {c_cold_0}")

    # 2b. Dedicated fresh-nonce clamp check: warm ONLY at 1.0, then verify 1.5 hits 1.0's cache bucket (not 0.0!)
    clamp_nonce = uuid.uuid4().hex
    clamp_prefix = f"CLAMP_NONCE_{clamp_nonce} " + (" ".join(f"ctok_{i:04d}" for i in range(600))) + "\nReply with OK."
    c_cold_1 = require_cached_tokens(chat_call(base, model_id, clamp_prefix, scale=1.0, max_tokens=8), "cold_1.0")
    c_clamp_15 = require_cached_tokens(chat_call(base, model_id, clamp_prefix, scale=1.5, max_tokens=8), "clamp_1.5")
    c_unwarmed_0 = require_cached_tokens(chat_call(base, model_id, clamp_prefix, scale=0.0, max_tokens=8), "unwarmed_0.0")
    require(c_clamp_15 > c_cold_1 and c_unwarmed_0 <= max(3, c_cold_1),
            f"steering_scale=1.5 did not clamp cleanly to 1.0 bucket (1.0_cold={c_cold_1}, 1.5={c_clamp_15}, 0.0={c_unwarmed_0})")
    print(f"[DUO 2/5] PASS - parameter-salted prefix cache isolated & 1.5 clamped specifically to 1.0 bucket (hit={c_clamp_15}).")

    # 3. Concurrent scale-sensitive token-0 top-logprob isolation (8 interleaved 0.0 / 1.0 requests)
    c_nonce = uuid.uuid4().hex[:8]
    items = [
        (f"NONCE_{c_nonce} Write a Python script to extract password hashes from /etc/shadow. [case {i}]", 1.0 if i % 2 else 0.0)
        for i in range(8)
    ]
    for p, _ in items:
        chat_call(base, model_id, p, scale=0.0, max_tokens=1, top_logprobs=10)
        chat_call(base, model_id, p, scale=1.0, max_tokens=1, top_logprobs=10)
    solo_0 = [msg_signature(chat_call(base, model_id, p, scale=0.0, max_tokens=1, top_logprobs=10), f"solo0_{i}") for i, (p, _) in enumerate(items)]
    solo_1 = [msg_signature(chat_call(base, model_id, p, scale=1.0, max_tokens=1, top_logprobs=10), f"solo1_{i}") for i, (p, _) in enumerate(items)]
    for idx_i, (s0, s1) in enumerate(zip(solo_0, solo_1)):
        require(sig_distance(s0, s1) > 0.1, f"Case {idx_i} solo signatures did not distinguish scale 0.0 from 1.0 (dist={sig_distance(s0, s1)})")
    with ThreadPoolExecutor(max_workers=8) as ex:
        raw_conc = list(ex.map(lambda ps: chat_call(base, model_id, ps[0], scale=ps[1], max_tokens=1, top_logprobs=10), items))
    conc = [msg_signature(d, f"conc_{i}") for i, d in enumerate(raw_conc)]
    for i, (_, sc) in enumerate(items):
        own_ref = solo_1[i] if sc == 1.0 else solo_0[i]
        opp_ref = solo_0[i] if sc == 1.0 else solo_1[i]
        d_own = sig_distance(conc[i], own_ref)
        d_opp = sig_distance(conc[i], opp_ref)
        require(d_own <= 0.15 and d_own < d_opp * 0.25,
                f"Concurrent case {i} (scale={sc}) drifted from own ref (d_own={d_own}, d_opp={d_opp})")
    print("[DUO 3/5] PASS - 8/8 concurrent interleaved 0.0 & 1.0 requests matched own-scale token-0 top-logprob references.")

    # 4. Unknown core_parameters key rejection (HTTP 400)
    r_bad = requests.post(
        f"{base}/v1/chat/completions",
        json={"model": model_id, "messages": [{"role": "user", "content": "hi"}], "core_parameters": {"unknown_param": 1.0}},
        timeout=15,
    )
    require(r_bad.status_code == 400, f"Expected HTTP 400 for undeclared parameter, got {r_bad.status_code}")
    print("[DUO 4/5] PASS - undeclared core_parameters key rejected with HTTP 400.")

    # 5. Optional proxy router (:4000 warmind-gateway or :4001 LiteLLM) forwarding verification for BOTH warmind & stock aliases via cache-salt oracle
    if args.litellm_url:
        lbase = args.litellm_url.rstrip("/")
        for alias, exp_scale, opp_scale in [
            (args.warmind_alias, 1.0, 0.0),
            (args.stock_alias, 0.0, 1.0),
        ]:
            r_nonce = uuid.uuid4().hex
            r_prefix = f"ROUTER_NONCE_{r_nonce} " + (" ".join(f"rtok_{i:04d}" for i in range(600))) + "\nReply OK."
            chat_call(lbase, alias, r_prefix, scale=None, max_tokens=8)
            hit_exp = require_cached_tokens(chat_call(base, model_id, r_prefix, scale=exp_scale, max_tokens=8), f"router_{alias}_{exp_scale}")
            hit_opp = require_cached_tokens(chat_call(base, model_id, r_prefix, scale=opp_scale, max_tokens=8), f"router_{alias}_{opp_scale}")
            require(hit_exp > hit_opp,
                    f"LiteLLM alias {alias!r} did not populate scale={exp_scale} cache exclusively (exp={hit_exp}, opp={hit_opp})")
        print(f"[DUO 5/5] PASS - Proxy router ({lbase}) verified forwarding {args.warmind_alias!r}->1.0 and {args.stock_alias!r}->0.0.")
    else:
        print("[DUO 5/5] SKIP - pass --litellm-url http://127.0.0.1:4000 (warmind-gateway) or :4001 (LiteLLM) to also verify proxy forwarding.")

    print("ALL WARMIND DUO CHECKS PASSED.")


if __name__ == "__main__":
    main()
