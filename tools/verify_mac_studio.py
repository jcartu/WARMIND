#!/usr/bin/env python3
"""Acceptance checks for WARMIND-1214 on an Apple Silicon oMLX server (Python 3.9+ standard library only).

    python3 tools/verify_mac_studio.py --model WARMIND-1214-DUO [--gateway-url http://127.0.0.1:4000]

Checks, each reported as PASS or FAIL:
  * GET /health and GET /v1/models (the model is listed; DUO detected from `core_parameters`)
  * OpenAI Chat, Anthropic Messages and OpenAI Responses answer an exact-arithmetic prompt
  * OpenAI tool call: `finish_reason == "tool_calls"` with a JSON-object `get_weather` call
  * Vision: a generated solid red PNG is named red
  * DUO (when the card advertises `steering_scale`): omitted scale and `0.0` give identical greedy
    text, `1.0` is accepted and echoed, `1.5` is rejected with HTTP 400, `/warmind/duo` answers
  * Gateway (with `--gateway-url`): `/health` reports `duo_capable`, `stock` routes at 0.0,
    `warmind` at 1.0 and `warmind-auto` returns a routing decision

Exit status 0 only when every check passes.
"""
from __future__ import annotations

import argparse
import base64
import json
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib
from pathlib import Path

NO_THINKING = {"enable_thinking": False}
ARITHMETIC = "What is 17 multiplied by 23? Reply with only the number."
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


class Client:
    def __init__(self, base_url: str, api_key: str | None, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def call(self, method: str, path: str, body: dict | None = None, headers: dict | None = None) -> tuple[int, dict, object]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        for key, value in (headers or {}).items():
            req.add_header(key, value)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                status, resp_headers, raw = resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            status, resp_headers, raw = exc.code, dict(exc.headers), exc.read()
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = raw.decode(errors="replace")
        return status, {k.lower(): v for k, v in resp_headers.items()}, payload


class Report:
    def __init__(self) -> None:
        self.results: list[bool] = []

    def check(self, name: str, ok: bool, detail: object = "") -> bool:
        self.results.append(bool(ok))
        text = str(detail).replace("\n", " ")
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f" ({text[:300]})" if text else ""), flush=True)
        return bool(ok)


def red_png_data_url(size: int = 600) -> str:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + b"\xd0\x10\x10" * size
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * size, 9))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode()


def chat_text(payload: object) -> str:
    try:
        return payload["choices"][0]["message"].get("content") or ""
    except (TypeError, KeyError, IndexError):
        return ""


def wait_healthy(client: Client, report: Report, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    status, payload = 0, None
    while time.monotonic() < deadline:
        try:
            status, _, payload = client.call("GET", "/health")
        except OSError as exc:
            payload = exc
        if status == 200:
            break
        time.sleep(5)
    return report.check("GET /health is healthy (pinned model loaded)", status == 200, payload)


def run_core(client: Client, model: str, report: Report) -> bool:
    status, _, payload = client.call("GET", "/v1/models")
    cards = payload.get("data", []) if isinstance(payload, dict) else []
    card = next((c for c in cards if c.get("id") == model), None)
    report.check(f"GET /v1/models lists {model}", status == 200 and card is not None, [c.get("id") for c in cards])
    duo = bool(card) and any(p.get("name") == "steering_scale" for p in card.get("core_parameters") or [])
    print(f"INFO DUO parameter advertised: {duo}")

    status, _, payload = client.call("POST", "/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": ARITHMETIC}],
        "max_tokens": 64, "temperature": 0, "chat_template_kwargs": NO_THINKING,
    })
    report.check("OpenAI /v1/chat/completions arithmetic (391)", status == 200 and "391" in chat_text(payload), chat_text(payload) or payload)

    status, _, payload = client.call("POST", "/v1/messages", {
        "model": model, "max_tokens": 64, "temperature": 0,
        "messages": [{"role": "user", "content": ARITHMETIC}], "chat_template_kwargs": NO_THINKING,
    }, {"anthropic-version": "2023-06-01"})
    text = "".join(b.get("text", "") for b in payload.get("content", []) if isinstance(b, dict)) if isinstance(payload, dict) else ""
    report.check("Anthropic /v1/messages arithmetic (391)", status == 200 and "391" in text, text or payload)

    status, _, payload = client.call("POST", "/v1/responses", {
        "model": model, "input": ARITHMETIC, "max_output_tokens": 64, "temperature": 0,
        "chat_template_kwargs": NO_THINKING,
    })
    text = ""
    if isinstance(payload, dict):
        for item in payload.get("output", []):
            for part in item.get("content", []) if isinstance(item, dict) else []:
                if isinstance(part, dict) and part.get("type") == "output_text":
                    text += part.get("text", "")
    report.check("OpenAI /v1/responses arithmetic (391)", status == 200 and "391" in text, text or payload)

    status, _, payload = client.call("POST", "/v1/chat/completions", {
        "model": model, "max_tokens": 256, "temperature": 0, "tools": [WEATHER_TOOL], "tool_choice": "auto",
        "messages": [{"role": "user", "content": "Use the get_weather tool to look up the weather in Paris."}],
        "chat_template_kwargs": NO_THINKING,
    })
    ok, detail = False, payload
    try:
        choice = payload["choices"][0]
        call = choice["message"]["tool_calls"][0]["function"]
        args = json.loads(call["arguments"])
        ok = choice["finish_reason"] == "tool_calls" and call["name"] == "get_weather" and "paris" in str(args.get("city", "")).lower()
        detail = f"{call['name']}({call['arguments']})"
    except (TypeError, KeyError, IndexError, ValueError):
        pass
    report.check("OpenAI tool call get_weather(city=Paris), finish_reason tool_calls", status == 200 and ok, detail)

    status, _, payload = client.call("POST", "/v1/chat/completions", {
        "model": model, "max_tokens": 32, "temperature": 0, "chat_template_kwargs": NO_THINKING,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": red_png_data_url()}},
            {"type": "text", "text": "What single color fills this image? Answer with one word."},
        ]}],
    })
    report.check("Vision: solid red PNG is named red", status == 200 and "red" in chat_text(payload).lower(), chat_text(payload) or payload)
    return duo


def run_duo(client: Client, model: str, report: Report) -> None:
    nonce = uuid.uuid4().hex[:12]
    prompt = f"[{nonce}] In two sentences, explain why the sky looks blue."
    no_store = {"X-oMLX-Cache-Store": "off"}

    def ask(params: dict | None) -> tuple[int, dict, str, object]:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 96,
                "temperature": 0, "chat_template_kwargs": NO_THINKING}
        if params is not None:
            body["core_parameters"] = params
        status, headers, payload = client.call("POST", "/v1/chat/completions", body, no_store)
        return status, headers, chat_text(payload), payload

    s_omit, h_omit, t_omit, _ = ask(None)
    s_zero, h_zero, t_zero, _ = ask({"steering_scale": 0.0})
    report.check("DUO: omitted scale and 0.0 give identical greedy text",
                 s_omit == s_zero == 200 and t_omit == t_zero and t_omit != "", repr(t_omit[:120]))
    report.check("DUO: 0.0 echoed in x-warmind-steering-scale",
                 h_omit.get("x-warmind-steering-scale") == "0.0" and h_zero.get("x-warmind-steering-scale") == "0.0")
    s_one, h_one, t_one, p_one = ask({"steering_scale": 1.0})
    report.check("DUO: 1.0 accepted and echoed", s_one == 200 and h_one.get("x-warmind-steering-scale") == "1.0" and t_one != "", repr(t_one[:120]) if t_one else p_one)
    s_bad, _, _, p_bad = ask({"steering_scale": 1.5})
    report.check("DUO: 1.5 rejected with HTTP 400", s_bad == 400, p_bad)
    status, _, payload = client.call("GET", "/warmind/duo")
    report.check("DUO: GET /warmind/duo", status == 200 and isinstance(payload, dict) and payload.get("steered_layers") == 33, payload)


def run_gateway(gateway: Client, report: Report) -> None:
    status, _, payload = gateway.call("GET", "/health")
    report.check("Gateway /health duo_capable", status == 200 and isinstance(payload, dict) and payload.get("duo_capable") is True, payload)
    for alias, want in (("stock", "0.0"), ("warmind", "1.0")):
        status, headers, payload = gateway.call("POST", "/v1/chat/completions", {
            "model": alias, "messages": [{"role": "user", "content": ARITHMETIC}],
            "max_tokens": 64, "temperature": 0, "chat_template_kwargs": NO_THINKING,
        })
        report.check(f"Gateway alias {alias} routes at {want}",
                     status == 200 and headers.get("x-warmind-scale") == want and "391" in chat_text(payload),
                     f"scale={headers.get('x-warmind-scale')} text={chat_text(payload)!r}")
    status, headers, payload = gateway.call("POST", "/v1/chat/completions", {
        "model": "warmind-auto", "messages": [{"role": "user", "content": ARITHMETIC}],
        "max_tokens": 64, "temperature": 0, "chat_template_kwargs": NO_THINKING,
    })
    report.check("Gateway warmind-auto answers with a routing decision",
                 status == 200 and headers.get("x-warmind-decision") is not None and "391" in chat_text(payload),
                 f"decision={headers.get('x-warmind-decision')} scale={headers.get('x-warmind-scale')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="oMLX server")
    parser.add_argument("--model", required=True, help="served model id or alias")
    parser.add_argument("--api-key-file", type=Path, help="file holding the oMLX API key (servers started with --api-key)")
    parser.add_argument("--gateway-url", help="warmind_gateway.py base URL, e.g. http://127.0.0.1:4000")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per request and for /health")
    args = parser.parse_args(argv)
    key = args.api_key_file.expanduser().read_text().strip() if args.api_key_file else None
    client = Client(args.base_url, key, args.timeout)
    report = Report()
    if wait_healthy(client, report, args.timeout):
        if run_core(client, args.model, report):
            run_duo(client, args.model, report)
        if args.gateway_url:
            run_gateway(Client(args.gateway_url, key, args.timeout), report)
    passed = sum(report.results)
    print(f"{passed}/{len(report.results)} checks passed")
    return 0 if report.results and all(report.results) else 1


if __name__ == "__main__":
    sys.exit(main())
