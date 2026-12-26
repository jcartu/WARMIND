#!/usr/bin/env python3
"""WARMIND DUO for oMLX: live per-request `steering_scale` on stock DeepSeek-V4.1-Flash-1214 (Apple Silicon).

Loads a local 668 KiB WARMIND-1214 steering sidecar safetensors file with `mlx.core`, installs runtime
hooks into oMLX v0.8.5's `deepseek_v41` model and server, then starts the normal `omlx serve`.
No weight is modified: the stock `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` checkout
serves both behaviors from one copy in unified memory.

    python3 serve/omlx_warmind_duo.py --sidecar ~/warmind-sidecar/warmind-1214-steering.safetensors \
        --duo-model WARMIND-1214-DUO serve --model-dir ~/models --port 8000

Every argument other than `--sidecar` and `--duo-model` is passed to `omlx` unchanged. With
`--duo-model` (repeatable, served id or alias), only those models advertise and accept a nonzero
`steering_scale`; other models answer it with HTTP 400 instead of silently ignoring it.

Request contract (same wire format as the Flare DUO cores, so `serve/warmind_gateway.py` works as is):

    POST /v1/chat/completions | /v1/completions | /v1/messages | /v1/responses
    {"model": "...", ..., "core_parameters": {"steering_scale": 0.0 .. 1.0}}

  * omitted or 0.0: stock DeepSeek-V4.1-Flash-1214. The hooks return their input untouched and the
    fused Metal decode kernels stay enabled, so the forward pass is oMLX's own code path.
  * 1.0: WARMIND-1214. Values in between interpolate linearly.

Per steered decoder layer L in 4..36 (alpha, direction d, attention row gain g from the sidecar),
evaluated in float32 exactly like the Flare runtime:

    attention output (after attn.wo_b):         y <- (y - s * alpha * (y . d) d) * (1 + s * (g - 1))
    shared expert output (after shared w2):     y <- y - s * alpha * (y . d) d

Scheduling: oMLX batches requests into shared decode steps and its fused kernels combine the shared
and routed experts in one Metal dispatch, so one step runs at one scale. A scale gate admits
requests of equal scale together and switches only after oMLX's scheduler has drained the previous
scale. Steered steps run the steered layers on oMLX's unfused per-request path. Prefix cache and
SSD cache blocks of steered requests are salted with the sidecar SHA-256 and the exact scale, so
stock and steered KV never mix. `GET /v1/models` advertises the parameter and `GET /warmind/duo`
reports the gate.

Single-Mac serving only: tensor-parallel oMLX clusters and remote prefill helpers are refused.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hashlib
import json
import logging
import math
import sys
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

LOG = logging.getLogger("warmind-duo")

SIDECAR_SHA256 = "eef3a7cb1d606a58d311ce4ec611592b12ca3ad417dbf4ea783d009582c21b3f"
SIDECAR_FORMAT = "flare-runtime-steering-v1"
SIDECAR_BASE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
SIDECAR_BASE_REVISION = "8108c1f477ea07125394e8be834696f6f9b13cfe"
SIDECAR_LAYERS = range(4, 37)
SIDECAR_HIDDEN = 5120
OMLX_VERIFIED_VERSION = (0, 8, 5)
PARAMETER = "steering_scale"
GENERATION_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"})
MODELS_PATH = "/v1/models"
STATUS_PATH = "/warmind/duo"
SCALE_HEADER = b"x-warmind-steering-scale"
CORE_PARAMETER_CARD = {
    "name": PARAMETER,
    "type": "float",
    "default": 0.0,
    "range": {"min": 0.0, "max": 1.0},
    "description": "0.0 stock DeepSeek-V4.1-Flash-1214, 1.0 WARMIND-1214",
}
DRAIN_POLL_S = 0.005
DRAIN_WARN_S = 10.0


# ---------------------------------------------------------------------------
# Sidecar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerSteering:
    alpha: mx.array  # float32 scalar
    direction: mx.array  # float32 [hidden]
    gain_delta: mx.array  # float32 [hidden], g - 1


class SteeringTable:
    """Validated per-layer steering constants plus the per-scale coefficients derived from them."""

    def __init__(self, layers: dict[int, LayerSteering], hidden: int, sha256: str) -> None:
        self.layers = layers
        self.hidden = hidden
        self.sha256 = sha256
        self._coefficients: dict[tuple[int, float], tuple[mx.array, mx.array]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_arrays(cls, tensors: dict[str, mx.array], hidden: int, sha256: str) -> "SteeringTable":
        layer_ids = sorted({int(k.split(".")[1]) for k in tensors if k.startswith("layers.")})
        expected = {f"layers.{i}.{part}" for i in layer_ids for part in ("alpha", "direction", "attn_row_gain")}
        if set(tensors) != expected:
            raise ValueError(f"sidecar tensors must be layers.N.{{alpha,direction,attn_row_gain}}, got {sorted(set(tensors) ^ expected)[:6]}")
        layers = {}
        for i in layer_ids:
            alpha, direction, gain = (tensors[f"layers.{i}.{p}"] for p in ("alpha", "direction", "attn_row_gain"))
            if alpha.dtype != mx.float32 or alpha.shape != ():
                raise ValueError(f"layers.{i}.alpha must be a float32 scalar")
            if direction.dtype != mx.bfloat16 or direction.shape != (hidden,):
                raise ValueError(f"layers.{i}.direction must be bfloat16[{hidden}]")
            if gain.dtype != mx.bfloat16 or gain.shape != (hidden,):
                raise ValueError(f"layers.{i}.attn_row_gain must be bfloat16[{hidden}]")
            d32, g32 = direction.astype(mx.float32), gain.astype(mx.float32)
            a = alpha.item()
            norm = mx.linalg.norm(d32).item()
            if not (math.isfinite(a) and a > 0.0 and abs(norm - 1.0) < 1e-3):
                raise ValueError(f"layers.{i}: alpha must be finite and positive and direction unit-norm")
            if not (mx.all(mx.isfinite(d32)).item() and mx.all(mx.isfinite(g32)).item()):
                raise ValueError(f"layers.{i}: non-finite direction or gain")
            layers[i] = LayerSteering(alpha, d32, g32 - 1.0)
            mx.eval(layers[i].direction, layers[i].gain_delta)
        return cls(layers, hidden, sha256)

    @classmethod
    def load(cls, path: Path) -> "SteeringTable":
        """Load the pinned public sidecar and check SHA-256, metadata, layer span and values."""
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != SIDECAR_SHA256:
            raise ValueError(f"{path}: SHA-256 {digest} is not the published WARMIND-1214 sidecar {SIDECAR_SHA256}")
        tensors, metadata = mx.load(str(path), return_metadata=True)
        for key, want in (("format", SIDECAR_FORMAT), ("base_model", SIDECAR_BASE_MODEL), ("base_revision", SIDECAR_BASE_REVISION)):
            if metadata.get(key) != want:
                raise ValueError(f"{path}: metadata {key}={metadata.get(key)!r}, expected {want!r}")
        table = cls.from_arrays(tensors, SIDECAR_HIDDEN, digest)
        if sorted(table.layers) != list(SIDECAR_LAYERS):
            raise ValueError(f"{path}: steered layers {sorted(table.layers)} are not 4..36")
        return table

    def coefficients(self, layer: int, scale: float) -> tuple[mx.array, mx.array]:
        """`(scale * alpha, 1 + scale * (g - 1))` in float32, cached per layer and scale."""
        key = (layer, scale)
        with self._lock:
            cached = self._coefficients.get(key)
            if cached is None:
                steering = self.layers[layer]
                s = mx.array(scale, dtype=mx.float32)
                cached = (s * steering.alpha, 1.0 + s * steering.gain_delta)
                mx.eval(*cached)
                self._coefficients[key] = cached
            return cached

    def steer(self, layer: int, y: mx.array, scale: float, attention: bool) -> mx.array:
        coef, gain = self.coefficients(layer, scale)
        d = self.layers[layer].direction
        yf = y.astype(mx.float32)
        yf = yf - coef * (yf @ d)[..., None] * d
        if attention:
            yf = yf * gain
        return yf.astype(y.dtype)

    def cache_salt(self, scale: float) -> str:
        return f"warmind-duo:{self.sha256[:16]}:{scale!r}"


# ---------------------------------------------------------------------------
# Scale gate: one scale per oMLX decode step
# ---------------------------------------------------------------------------


class ScaleGate:
    """Admits requests that share a scale together; switches scale once oMLX has drained the old one.

    `active` is read by the model hooks on oMLX's engine thread. It changes only while no admitted
    request holds the gate and no scheduler still tracks a request stamped with another scale.
    """

    def __init__(self) -> None:
        self.active = 0.0
        self.holders = 0
        self._queue: collections.deque[tuple[float, asyncio.Future]] = collections.deque()
        self._schedulers: weakref.WeakSet = weakref.WeakSet()
        self._schedulers_lock = threading.Lock()
        self._switching: asyncio.Task | None = None

    def track_scheduler(self, scheduler) -> None:
        with self._schedulers_lock:
            self._schedulers.add(scheduler)

    def _lingering(self, target: float) -> list[str]:
        with self._schedulers_lock:
            schedulers = list(self._schedulers)
        out = []
        for scheduler in schedulers:
            for request in list(scheduler.requests.values()):
                if getattr(request, "_warmind_scale", target) != target:
                    out.append(request.request_id)
        return out

    async def acquire(self, scale: float) -> None:
        if not self._queue and scale == self.active and self._switching is None:
            self.holders += 1
            return
        future = asyncio.get_running_loop().create_future()
        entry = (scale, future)
        self._queue.append(entry)
        self._kick()
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                self.release()
            else:
                self._queue.remove(entry)
                self._kick()
            raise

    def release(self) -> None:
        self.holders -= 1
        if self.holders == 0:
            self._kick()

    def _kick(self) -> None:
        if self._switching is None and self._queue and self.holders == 0:
            self._switching = asyncio.get_running_loop().create_task(self._switch())

    async def _switch(self) -> None:
        try:
            target = self._queue[0][0]
            if target != self.active:
                started = warned = time.monotonic()
                while lingering := self._lingering(target):
                    if time.monotonic() - warned > DRAIN_WARN_S:
                        warned = time.monotonic()
                        LOG.warning("scale %s waits %.0f s for oMLX to drain %s", target, warned - started, lingering[:4])
                    await asyncio.sleep(DRAIN_POLL_S)
                self.active = target
                LOG.info("steering_scale -> %s", target)
            for entry in [e for e in self._queue if e[0] == target]:
                self._queue.remove(entry)
                if not entry[1].done():
                    self.holders += 1
                    entry[1].set_result(None)
        finally:
            self._switching = None
        self._kick()

    def status(self) -> dict:
        return {"active_scale": self.active, "admitted": self.holders, "queued": [s for s, _ in self._queue]}


# ---------------------------------------------------------------------------
# oMLX hooks
# ---------------------------------------------------------------------------


def _require(owner, name: str):
    if not hasattr(owner, name):
        raise RuntimeError(f"oMLX layout changed: {getattr(owner, '__name__', owner)}.{name} not found (verified on v0.8.5)")
    return getattr(owner, name)


def install_model_hooks(table: SteeringTable, scale_of) -> None:
    """Patch oMLX's deepseek_v41 classes; models loaded before or after this call are covered.

    `scale_of()` returns the scale of the step being built on the engine thread. Steering acts
    only inside `Block.__call__` of decoder layers listed in the sidecar, on that block's own
    `attn` and `ffn.shared_experts`; DSpark draft blocks (layer ids >= n_layers) never match.
    """
    from omlx.patches.deepseek_v41 import decode_fused, language

    block_call = _require(language.Block, "__call__")
    attention_call = _require(language.Attention, "__call__")
    expert_call = _require(language.Expert, "__call__")
    shared_a8 = _require(language, "shared_expert_a8")
    fused_supported = _require(decode_fused, "supported")
    stages_fused = _require(language.LanguageModel, "_stages_decode_fused")
    forward = _require(language.LanguageModel, "_forward")
    current = threading.local()

    def steered(blk) -> bool:
        layer = blk.attn._layer
        return layer in table.layers and layer < blk._config.n_layers

    def block(self, *args, **kwargs):
        scale = scale_of()
        if scale == 0.0 or not steered(self):
            return block_call(self, *args, **kwargs)
        if self._tensor_group is not None:
            raise RuntimeError("WARMIND DUO steering needs whole layer outputs; tensor-parallel oMLX is not supported")
        if self._config.dim != table.hidden:
            raise ValueError(f"sidecar hidden size {table.hidden} does not match model dim {self._config.dim}")
        outer = getattr(current, "step", None)
        current.step = (self, scale)
        try:
            return block_call(self, *args, **kwargs)
        finally:
            current.step = outer

    def active(module, role: str):
        step = getattr(current, "step", None)
        if step is None:
            return None
        blk, scale = step
        owner = blk.attn if role == "attn" else blk.ffn.shared_experts
        return (blk.attn._layer, scale) if owner is module else None

    def attention(self, *args, **kwargs):
        out = attention_call(self, *args, **kwargs)
        hit = active(self, "attn")
        return out if hit is None else table.steer(hit[0], out, hit[1], attention=True)

    def expert(self, *args, **kwargs):
        out = expert_call(self, *args, **kwargs)
        hit = active(self, "shared")
        return out if hit is None else table.steer(hit[0], out, hit[1], attention=False)

    def shared_expert(module, x):
        out = shared_a8(module, x)
        hit = None if out is None else active(module, "shared")
        return out if hit is None else table.steer(hit[0], out, hit[1], attention=False)

    # Fused decode merges routed and shared expert outputs inside one Metal kernel, so steered
    # layers use the unfused path while a nonzero scale is active. Stock steps are untouched.
    def supported(blk, c):
        if scale_of() != 0.0 and steered(blk):
            return False
        return fused_supported(blk, c)

    def stages(self):
        return False if scale_of() != 0.0 else stages_fused(self)

    def guarded_forward(self, *args, **kwargs):
        if scale_of() != 0.0 and (self.pipeline_size > 1 or kwargs.get("_stage_input") is not None):
            raise RuntimeError("WARMIND DUO steers layers in this process only; oMLX pipeline clusters and remote prefill helpers are not supported")
        return forward(self, *args, **kwargs)

    language.Block.__call__ = block
    language.Attention.__call__ = attention
    language.Expert.__call__ = expert
    language.shared_expert_a8 = shared_expert
    decode_fused.supported = supported
    language.LanguageModel._stages_decode_fused = stages
    language.LanguageModel._forward = guarded_forward


def install_request_hooks(table: SteeringTable, gate: ScaleGate) -> None:
    """Stamp each scheduled request with the active scale and salt its prefix cache keys."""
    from omlx.request import Request
    from omlx.scheduler import Scheduler

    add_request = _require(Scheduler, "add_request")
    keys = _require(Request, "vlm_extra_keys_for_cache")
    token_start = _require(Request, "vlm_extra_key_token_start_for_cache")
    ranges = _require(Request, "vlm_extra_key_ranges_for_cache")

    def add(self, request, *args, **kwargs):
        gate.track_scheduler(self)
        request._warmind_scale = gate.active
        return add_request(self, request, *args, **kwargs)

    def scale_of(request) -> float:
        return getattr(request, "_warmind_scale", 0.0)

    # Salt from token zero so no block of a steered prompt can match a stock block.
    def extra_keys(self):
        base = keys.fget(self)
        scale = scale_of(self)
        return base if scale == 0.0 else (base or ()) + (table.cache_salt(scale),)

    def extra_key_token_start(self):
        return None if scale_of(self) != 0.0 else token_start.fget(self)

    def extra_key_ranges(self):
        base = ranges.fget(self)
        scale = scale_of(self)
        if scale == 0.0 or not base:
            return base
        salt = table.cache_salt(scale)
        return [(0, (salt,))] + [(start, tuple(k) + (salt,)) for start, k in base]

    Scheduler.add_request = add
    Request.vlm_extra_keys_for_cache = property(extra_keys)
    Request.vlm_extra_key_token_start_for_cache = property(extra_key_token_start)
    Request.vlm_extra_key_ranges_for_cache = property(extra_key_ranges)


# ---------------------------------------------------------------------------
# ASGI middleware
# ---------------------------------------------------------------------------


class ScaleError(ValueError):
    pass


def parse_request(body: bytes) -> tuple[float, object]:
    """`(steering_scale, model)` of a generation body; oMLX itself reports malformed JSON."""
    try:
        doc = json.loads(body) if body else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 0.0, None
    if not isinstance(doc, dict):
        return 0.0, None
    model = doc.get("model")
    if "core_parameters" not in doc:
        return 0.0, model
    params = doc["core_parameters"]
    if not isinstance(params, dict):
        raise ScaleError("core_parameters must be an object")
    if PARAMETER not in params:
        return 0.0, model
    value = params[PARAMETER]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ScaleError(f"core_parameters.{PARAMETER} must be a number in [0.0, 1.0]")
    return float(value) + 0.0, model  # -0.0 -> 0.0


async def _send_json(send, status: int, payload: dict, extra_headers: list | None = None) -> None:
    body = json.dumps(payload).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers + (extra_headers or [])})
    await send({"type": "http.response.body", "body": body})


class DuoMiddleware:
    """`duo_models` (served ids or aliases) limits steering and the advertised parameter; empty means every model."""

    def __init__(self, app, table: SteeringTable, gate: ScaleGate, duo_models: frozenset[str] = frozenset()) -> None:
        self.app = app
        self.table = table
        self.gate = gate
        self.duo_models = duo_models

    def _steerable(self, model: object) -> bool:
        return not self.duo_models or model in self.duo_models

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        method, path = scope["method"], scope["path"]
        if method == "POST" and path in GENERATION_PATHS:
            return await self._generate(scope, receive, send)
        if method == "GET" and path == MODELS_PATH:
            return await self._models(scope, receive, send)
        if method == "GET" and path == STATUS_PATH:
            status = {"sidecar_sha256": self.table.sha256, "steered_layers": len(self.table.layers), **self.gate.status()}
            return await _send_json(send, 200, status)
        return await self.app(scope, receive, send)

    async def _generate(self, scope, receive, send):
        chunks = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                break
        body = b"".join(chunks)
        try:
            scale, model = parse_request(body)
            if scale != 0.0 and not self._steerable(model):
                raise ScaleError(f"core_parameters.{PARAMETER} is only served for {', '.join(sorted(self.duo_models))}")
        except ScaleError as exc:
            error = {"message": str(exc), "type": "invalid_request_error", "param": f"core_parameters.{PARAMETER}"}
            return await _send_json(send, 400, {"error": error})

        acquire = asyncio.ensure_future(self.gate.acquire(scale))
        disconnect = asyncio.ensure_future(receive())
        done, _ = await asyncio.wait({acquire, disconnect}, return_when=asyncio.FIRST_COMPLETED)
        if disconnect in done:
            acquire.cancel()
            try:
                await acquire
            except asyncio.CancelledError:
                return
            self.gate.release()
            return
        disconnect.cancel()
        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        async def stamped_send(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": list(message.get("headers", [])) + [(SCALE_HEADER, repr(scale).encode())]}
            await send(message)

        try:
            await self.app(scope, replay, stamped_send)
        finally:
            self.gate.release()

    async def _models(self, scope, receive, send):
        start: dict = {}
        chunks: list[bytes] = []

        async def capture(message):
            if message["type"] == "http.response.start":
                start.update(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body"):
                return
            body = b"".join(chunks)
            if start.get("status") == 200:
                doc = json.loads(body)
                for card in doc.get("data", []):
                    if self._steerable(card.get("id")):
                        card["core_parameters"] = [dict(CORE_PARAMETER_CARD)]
                body = json.dumps(doc).encode()
            headers = [(k, v) for k, v in start.get("headers", []) if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, capture)


# ---------------------------------------------------------------------------
# Launcher
# ---------------------------------------------------------------------------


def check_omlx_version() -> str:
    from omlx._version import __version__

    version = tuple(int(p) for p in __version__.split(".")[:3] if p.isdigit())
    if version < OMLX_VERIFIED_VERSION:
        raise RuntimeError(f"oMLX {__version__} is older than the verified v0.8.5")
    return __version__


def install(table: SteeringTable, duo_models: frozenset[str] = frozenset()) -> ScaleGate:
    """Install every hook and the middleware on `omlx.server.app`; returns the gate."""
    from starlette.middleware import Middleware

    from omlx import server

    gate = ScaleGate()
    install_model_hooks(table, lambda: gate.active)
    install_request_hooks(table, gate)
    if server.app.middleware_stack is not None:
        raise RuntimeError("install() must run before the oMLX app starts")
    # Innermost user middleware: body size limits and disconnect tracking run first.
    server.app.user_middleware.append(Middleware(DuoMiddleware, table=table, gate=gate, duo_models=duo_models))
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run `omlx` with WARMIND DUO per-request steering. Unknown arguments go to omlx.",
        usage="%(prog)s --sidecar PATH [--duo-model ID] serve [omlx serve options]",
        add_help=False,
    )
    # `--help` after `serve` belongs to omlx.
    parser.add_argument("--duo-help", action="help", help="show this help and exit")
    parser.add_argument("--sidecar", type=Path, required=True, help="warmind-1214-steering.safetensors")
    parser.add_argument(
        "--duo-model",
        action="append",
        default=[],
        metavar="ID",
        help="model id or alias that accepts steering_scale (repeatable; default: every model)",
    )
    args, omlx_args = parser.parse_known_args(argv)
    if not omlx_args or omlx_args[0] != "serve":
        parser.error("pass the omlx subcommand `serve` and its options after --sidecar")

    table = SteeringTable.load(args.sidecar.expanduser())
    version = check_omlx_version()
    if version != ".".join(map(str, OMLX_VERIFIED_VERSION)):
        print(f"WARMIND DUO: hooks were verified on oMLX v0.8.5; running on {version}", flush=True)

    import uvicorn

    serve = uvicorn.Server.run

    # `omlx serve` sets its environment and imports its server first; the hooks go in right
    # before uvicorn starts serving, ahead of any request.
    def run(self, *run_args, **run_kwargs):
        install(table, frozenset(args.duo_model))
        print(f"WARMIND DUO ready: {len(table.layers)} steered layers, sidecar {table.sha256[:12]}", flush=True)
        return serve(self, *run_args, **run_kwargs)

    uvicorn.Server.run = run

    from omlx import cli

    sys.argv = [sys.argv[0], *omlx_args]
    return cli.main() or 0


if __name__ == "__main__":
    sys.exit(main())
