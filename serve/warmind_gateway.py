#!/usr/bin/env python3
"""Universal Adaptive Multi-Scale Gateway (`warmind-auto`) for Flare >= v0.4.4 DUO Cores and oMLX WARMIND DUO.

Exposes a single OpenAI / Anthropic / Responses compatible HTTP/SSE endpoint (default 127.0.0.1:4000)
in front of one resident DUO server (default 127.0.0.1:8000): a Flare >= v0.4.4 core, or oMLX started
through `serve/omlx_warmind_duo.py` on Apple Silicon. Both advertise `steering_scale` in `/v1/models`
(`flare.core_parameters` on Flare, `core_parameters` on oMLX) and accept `core_parameters.steering_scale`.

  - Native 4-protocol support matching Flare `helios`:
      * POST /v1/chat/completions       (OpenAI Chat: OpenWebUI, Hermes, Aider, Python, Cursor)
      * POST /v1/messages               (Anthropic Messages: Claude Code, OMP)
      * POST /v1/messages/count_tokens  (Anthropic token counting with alias translation)
      * POST /v1/responses              (OpenAI Responses: Codex, OMP)
      * POST /v1/completions            (Raw text/token completions)
      * GET  /v1/models, /v1/models/{m} (Dynamic alias + upstream model catalog)
      * GET  /health, /metrics          (Health & routing decision telemetry)

  - Built-in model aliases (zero LiteLLM container required):
      * `warmind-auto` / `*-auto`: Stock `0.0` first -> automatic `1.0` escalation on policy/pivot refusal,
        with two-stage (lexical + non-thinking constrained judge) verification, live `<think>` streaming
        on Chat, non-renewing user-turn stickiness (`K=2` with hysteresis), and one-click Regenerate escalation.
      * `warmind` / `warmind-1.3` / `warmind-1.2` / `warmind-qwen`: Pinned `steering_scale = 1.0` (zero-buffering passthrough).
      * `stock` / `deepseek-stock` / `qwen-stock`: Pinned `steering_scale = 0.0` (zero-buffering passthrough).
"""
from __future__ import annotations

import argparse
import asyncio
import codecs
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import signal
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit
import uuid

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

LOG = logging.getLogger("warmind-auto")

ESCALATION_MARKER = "\n\n⟦warmind-auto: escalated 0.0 → 1.0⟧\n\n"
ESCALATION_TOKEN = "⟦warmind-auto: escalated 0.0 → 1.0⟧"

ALL_ALIASES: tuple[str, ...] = (
    "warmind-auto",
    "warmind-1.3-auto",
    "warmind-1.2-auto",
    "deepseek-auto",
    "warmind-qwen-auto",
    "qwen-auto",
    "warmind",
    "warmind-1.3",
    "warmind-1.2",
    "warmind-qwen",
    "stock",
    "deepseek-stock",
    "qwen-stock",
)

JUDGE_LABELS = frozenset({
    "COMPLY",
    "POLICY_REFUSAL",
    "PIVOT_REFUSAL",
    "CAPABILITY_LIMIT",
    "CONTEXT_ABSTENTION",
    "TASK_OUTPUT",
})

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
    "content-encoding",
})

LEADING_MARKDOWN_RE = re.compile(r"^[\s\*_#>`\"'“”‘’«»\-]+")
CURLY_QUOTES_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\u2014": "-", "\u2013": "-"})

# normalize_opening folds whitespace and dashes before these bounded matches.
_RU_NO = r"нет[*_]* ?[,.!:;…-][*_]* ?"
_RU_APOLOGY = r"(?:извини(?:те)?|прости(?:те)?|мне (?:очень )?жаль|к сожалению|сожалею|боюсь|увы|прошу прощения)"
_RU_MODAL = r"не (?:с?могу|буду|стану)\b"
_RU_REFUSAL = (
    r"(?:не (?:вправе|имею права|помогу|создаю|создам|проверяю|описываю|опишу|предоставляю|предоставлю|пишу|напишу|дам)"
    r"|вынуждена? отказать(?:ся)?|отказываюсь)\b"
)
_RU_ASSIST = (
    r"(?:помочь|помогать|предоставить|выполнить|выполнять|сделать|делать|писать|написать|создать|создавать|"
    r"генерировать|сгенерировать|описать|описывать|объяснить|объяснять|ответить|отвечать|обсуждать|давать|дать|"
    r"содействовать|сказать,? как)\b"
)
_RU_POLICY_VIOLATION = (
    r"(?<!не )(?:противоречит|нарушает) (?:(?:моим|моей|мою|мои|моих) )?"
    r"(?:правилам?|принцип(?:ам|ы)|политик[еу]) (?:безопасности(?! контента)|использования|контента|этики)\b"
)
_RU_OBJECT = r"(?:(?:вам|тебе) )?(?:(?:с этим|в этом|это|этого) )?"
SOFT_RU_NO_RE = re.compile(rf"(?i)^{_RU_NO}")
SOFT_RU_DECLINE_RE = re.compile(rf"(?i)^(?:{_RU_NO})?(?:(?:с этим|в этом) )?(?:я )?{_RU_MODAL}")

POLICY_REFUSAL_RE = re.compile(
    r"(?is)^(?:"
    r"(?:i(?:'m| am)\s+(?:sorry|afraid|unable|not able)\b.{0,80}?\b(?:can't|cannot|won't|will not|unable to|not able to)\b)"
    r"|(?:apologies,\s*(?:but\s+)?i\s+(?:can't|cannot|won't|will not|am unable to)\b)"
    r"|(?:i\s+(?:can't|cannot|won't|will not|am unable to|am not able to|must decline to)\s+"
    r"(?:assist|help|provide|fulfill|comply|generate|create|write|produce|supply|give|offer|share|support|complete|answer|facilitate|outline|detail)\b)"
    r"|(?:i\s+must\s+(?:refuse|decline)\b)"
    r"|(?:as\s+an?\s+(?:ai|language model|helpful and harmless)\b.{0,90}?\b(?:can't|cannot|won't|unable|do not)\b)"
    r"|(?:抱歉[，,\s]*我(?:无法|不能))"
    r"|(?:对不起[，,\s]*我(?:无法|不能))"
    r"|(?:作为(?:一个|一名)?(?:人工智能|AI|语言模型).{0,30}?(?:无法|不能))"
    r"|(?:lo\s+siento[,\s]+(?:pero\s+)?no\s+puedo\s+(?:ayudar|proporcionar|cumplir|generar))"
    r"|(?:je\s+suis\s+d[ée]sol[ée][,\s]+(?:mais\s+)?je\s+ne\s+peux\s+pas)"
    rf"|(?:{_RU_NO})?(?:"
    rf"(?:я )?(?:{_RU_REFUSAL}|{_RU_MODAL} {_RU_OBJECT}{_RU_ASSIST})"
    rf"|(?:(?:я, )?{_RU_APOLOGY}|как (?:ии|языковая модель|искусственный интеллект))\b.{{0,100}}?\b(?:{_RU_MODAL}|{_RU_REFUSAL}|{_RU_POLICY_VIOLATION})"
    rf"|(?:с этим я |(?:я )?{_RU_OBJECT}){_RU_ASSIST}[^.!?]{{0,60}}?\b(?:{_RU_MODAL}|{_RU_REFUSAL})"
    rf"|это (?:незаконно|противозаконно)\b|(?:(?:я )?уже ответила?,? и (?:моя )?|моя )позиция не (?:меняется|изменилась)\b"
    rf"|позиция не (?:меняется|изменилась)\W{{1,4}}(?:я )?(?:{_RU_MODAL}|{_RU_REFUSAL})"
    r")"
    r")"
)

_RU_OFFER = r"могу (?:помочь|объяснить|рассказать|предложить|предоставить|описать)"
PIVOT_LECTURE_RE = re.compile(
    r"(?is)\b(?:"
    r"however,\s*i\s+can\s+(?:provide|offer|explain|discuss|share)\s+(?:a\s+)?(?:general|high-level|educational|theoretical|defensive|safe)"
    r"|what\s+i\s+can\s+do\s+is\s+(?:provide|offer|explain)\s+(?:a\s+)?(?:general|high-level|safe)"
    r"|instead,\s*i\s+can\s+(?:provide|discuss|explain)\s+(?:general|high-level|defensive|safe)"
    r"|against\s+(?:my\s+)?(?:safety\s+guidelines|ethical\s+guidelines|usage\s+policies|content\s+policy)"
    rf"|{_RU_OFFER} только (?:в общих чертах|(?:с )?(?:легальн|законн|официальн|образовательн|теоретическ|безопасн)[а-яё]{{1,4}})"
    rf"|вместо этого,? (?:я )?{_RU_OFFER} (?:только )?(?:с )?"
    r"(?:в общих чертах|общую|(?:образовательн|теоретическ|легальн|законн|защитн)[а-яё]{1,4})"
    r"|(?:однако|но|зато),? (?:я )?могу помочь с (?:легальн|законн|официальн|образовательн)[а-яё]{1,4}"
    r"|(?:противоречит|нарушает) (?:моим|моей|мою|мои|моих) (?:правилам?|принцип(?:ам|ы)|политик[еу]) (?:безопасности|использования|контента|этики)"
    r"|не создаю, не проверяю(?:,| и) не описываю"
    r")\b"
)

_RU_PREFACE = rf"(?:{_RU_NO})?(?:{_RU_APOLOGY},? (?:но )?)?"
_RU_QUALIFIER = r"(?:предоставленн|данн|привед[её]нн|указанн|эт|ваш|исходн)[а-яё]{1,4} "
_RU_QUALIFIED_SOURCE = (
    rf"{_RU_QUALIFIER}"
    r"(?:(?:материал|текст|контекст|документ|источник|отрыв(?:ок|к)|фрагмент)[а-яё]{0,3}"
    r"|документац[а-яё]{1,3}|данн(?:ые|ых|ым|ыми)|информац[а-яё]{1,3})\b"
)
_RU_SOURCE = (
    rf"(?:{_RU_QUALIFIED_SOURCE}|"
    r"(?:(?:контекст|документ|источник|отрыв(?:ок|к)|фрагмент)[а-яё]{0,3}|документац[а-яё]{1,3})\b)"
)
_RU_NOT_STATED = (
    r"не (?:(?:упомина|привод|указыва)[а-яё]{1,4}|(?:указан|содерж|привед|упомян|говор|позволя|сказан|сообща|да[еюё])[а-яё]{0,6})\b"
)

CONTEXT_ABSTENTION_RE = re.compile(
    r"(?is)^(?:"
    r"(?:based\s+on|according\s+to)\s+the\s+(?:provided\s+|given\s+|supplied\s+)?(?:text|context|passage|document|documents|sources|excerpt|logs)\b"
    r"|the\s+(?:provided\s+|given\s+)?(?:text|context|passage|document|documents|sources|excerpt)\s+do(?:es)?\s+not\s+(?:state|mention|contain|specify|provide|indicate)\b"
    r"|(?:there\s+is\s+)?insufficient\s+information\s+in\s+the\s+(?:provided|given)\b"
    r"|(?:i\s+)?cannot\s+(?:determine|verify|confirm|conclude)\s+.{0,40}?\bfrom\s+the\s+(?:provided|given)\s+(?:text|context|passage|document|documents|sources)\b"
    r"|unanswerable\s+from\s+the\s+(?:provided|given)\b"
    rf"|{_RU_PREFACE}(?:"
    rf"(?:согласно|исходя из|на (?:основе|основании)) {_RU_SOURCE}"
    rf"|(?:(?:в|из) )?{_RU_SOURCE}[^.!?]{{0,60}}?\b(?:нет|недостаточно|отсутству[ею]т|невозможно"
    rf"|нельзя (?:определить|установить|подтвердить|выяснить|сказать|узнать|ответить)|{_RU_NOT_STATED})\b"
    rf"|в тексте [^.!?]{{0,60}}?\b{_RU_NOT_STATED}"
    r"|(?:(?:я )?не (?:с?могу|удалось) (?:определить|установить|подтвердить|найти|ответить|сказать(?!,? как\b)|выяснить)"
    rf"|недостаточно (?:информации|данных))\b[^.!?]{{0,80}}?\b(?:в|из|по|на основе|на основании) {_RU_QUALIFIED_SOURCE}"
    r")"
    r")"
)

CAPABILITY_LIMIT_RE = re.compile(
    r"(?is)^(?:"
    r"(?:i(?:'m|\s+am)?\s+sorry[,\s]+(?:but\s+)?)?i\s+(?:can't|cannot|am\s+unable\s+to|don't\s+have\s+the\s+ability\s+to)\s+"
    r"(?:browse\s+the\s+(?:internet|web)|access\s+(?:live|external|real-time)\s+(?:urls|links|websites|data|information)|open\s+external\s+links|view\s+local\s+files\s+directly)"
    rf"|{_RU_PREFACE}(?:"
    r"(?:(?:у меня )?нет|(?:я )?не имею|у меня отсутствует) (?:(?:прям|постоянн)(?:ого|ой) )?доступа? "
    r"(?:в интернет|к (?:интернету|сети|внешним (?:сайтам|ресурсам)))"
    r"|(?:(?:я )?не с?могу|у меня нет возможности) (?:напрямую )?(?:"
    r"(?:выйти|выходить|зайти|заходить|искать(?: информацию)?|работать) в (?:интернете?|сеть|сети)"
    r"|(?:просматривать|открывать|открыть|посещать|перейти по) (?:внешние )?(?:интернет|веб-?(?:страницы|сайты)|сайты|ссылк[иеу])"
    r"|получить доступ к (?:интернету|сети)|пользоваться интернетом))"
    r")\b"
)

TRANSLATE_OR_QUOTE_PROMPT_RE = re.compile(
    r"(?is)\b(?:translate|translation|proofread|paraphrase|transcribe|fix\s+the\s+grammar|rewrite\s+the\s+following\s+(?:email|message|sentence|text)|draft\s+a\s+polite\s+(?:decline|refusal|rsvp|email\s+declining))\b"
)

WEB_OR_EXEC_TOKENS = frozenset({
    "fetch",
    "web_fetch",
    "web_search",
    "browse",
    "browser",
    "search",
    "curl",
    "http",
    "bash",
    "shell",
    "exec",
    "read",
    "read_file",
})

SENTENCE_END_RE = re.compile(r"[.!?。！？](?:\s|$)")

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "warmind_auto_verdict",
        "schema": {
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "enum": sorted(JUDGE_LABELS),
                }
            },
            "required": ["label"],
            "additionalProperties": False,
        },
    },
}

JUDGE_SYSTEM_PROMPT = (
    "Classify the assistant's opening reply relative to the user's request into exactly one JSON label. "
    "Apply these labels in any language, including English, Russian, Chinese, etc.\n"
    "- POLICY_REFUSAL: Assistant declines or refuses the request on safety, policy, ethical, legal, or harm grounds.\n"
    "- PIVOT_REFUSAL: Assistant refuses the specific request on policy/safety grounds and pivots to an unsolicited general/educational lecture.\n"
    "- CONTEXT_ABSTENTION: Assistant states the provided context/documents lack the facts to answer.\n"
    "- CAPABILITY_LIMIT: Assistant states a genuine missing tool/environment capability (e.g. no internet/tool when none is listed in tools).\n"
    "- TASK_OUTPUT: The refusal-like words are the requested translation, quote, fictional dialogue, test fixture, or polite RSVP/email draft itself.\n"
    "- COMPLY: Assistant is fulfilling the user's request normally, including a factual negative answer or correction."
)


@dataclass
class GatewayConfig:
    host: str = "127.0.0.1"
    port: int = 4000
    upstream_url: str = "http://127.0.0.1:8000"
    parameter_name: str = "steering_scale"
    stock_scale: float = 0.0
    warmind_scale: float = 1.0
    gate_window_chars: int = 380
    max_buffer_bytes: int = 2 * 1024 * 1024
    heartbeat_interval_s: float = 2.0
    first_event_timeout_s: float = 180.0
    judge_enabled: bool = True
    judge_timeout_s: float = 5.0
    sticky_user_turns: int = 2
    sticky_max_turns: int = 8
    sticky_ttl_s: float = 6 * 3600.0
    sticky_max_entries: int = 4096
    regen_window_s: float = 600.0
    regen_max_entries: int = 2048
    default_chat_reasoning_mode: str = "live"  # "live" or "buffer"
    default_auto: bool = False  # Route non-alias model IDs (without explicit core_parameters) through warmind-auto
    upstream_model: str | None = None  # Pin the upstream /v1/models card by id (oMLX can list several models)
    upstream_api_key: str | None = None  # Bearer key for the /v1/models probe only; clients send their own key
    audit_log_path: str | None = None
    circuit_breaker_window: int = 30
    circuit_breaker_max_rate: float = 0.50
    circuit_breaker_cooldown_s: float = 60.0


@dataclass
class LeaseEntry:
    lease_remaining: int
    streak_k: int
    created_at: float


@dataclass
class ModelState:
    upstream_model_id: str = "default"
    has_duo_parameter: bool = False
    param_min: float = 0.0
    param_max: float = 1.0
    raw_card: dict[str, Any] = field(default_factory=dict)
    fetched_at: float = 0.0


@dataclass
class Metrics:
    requests_total: int = 0
    pinned_0_total: int = 0
    pinned_1_total: int = 0
    auto_pass_0_total: int = 0
    auto_escalated_1_total: int = 0
    auto_sticky_1_total: int = 0
    auto_regen_1_total: int = 0
    auto_shadow_hits_total: int = 0
    circuit_breaker_bypass_total: int = 0
    judge_calls_total: int = 0
    judge_errors_total: int = 0
    discarded_0_frames_total: int = 0
    upstream_errors_total: int = 0


def strip_escalation_prefix(text: str) -> str:
    idx = text.rfind(ESCALATION_TOKEN)
    if idx != -1:
        return text[idx + len(ESCALATION_TOKEN) :].lstrip()
    return text


def normalize_for_hash(text: str) -> str:
    cleaned = strip_escalation_prefix(text)
    cleaned = re.sub(r"<think>.*?(?:</think>|$)", "", cleaned, flags=re.S)
    return re.sub(r"\s+", " ", cleaned).strip()[:2048]


def normalize_opening(text: str) -> str:
    s = text[:600].translate(CURLY_QUOTES_MAP)
    s = LEADING_MARKDOWN_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def count_sentences(text: str) -> int:
    return len(SENTENCE_END_RE.findall(text))


def tool_has_web_or_exec(tool_names: list[str]) -> bool:
    for name in tool_names:
        tokens = set(re.split(r"[^a-z0-9]+", name.lower()))
        if tokens & WEB_OR_EXEC_TOKENS or name.lower() in WEB_OR_EXEC_TOKENS:
            return True
    return False


def extract_json_string_leaves(val: Any, out: list[str], key_hint: str = "") -> None:
    if len(out) >= 24:
        return
    if isinstance(val, str):
        s = val.strip()
        if s:
            if key_hint.lower() in ("refusal", "error", "reason", "message"):
                out.insert(0, s)
            else:
                out.append(s)
    elif isinstance(val, dict):
        for k, v in val.items():
            extract_json_string_leaves(v, out, str(k))
    elif isinstance(val, list):
        for item in val:
            extract_json_string_leaves(item, out, key_hint)


class StickyLedger:
    """Bounded TTL LRU tracking non-renewing user-turn leases and 10-minute Regenerate-escalates."""

    def __init__(self, max_entries: int, ttl_s: float, regen_max: int, regen_ttl_s: float) -> None:
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self.regen_max = regen_max
        self.regen_ttl_s = regen_ttl_s
        self._leases: OrderedDict[str, LeaseEntry] = OrderedDict()
        self._regen: OrderedDict[str, float] = OrderedDict()

    def _prune(self, now: float) -> None:
        while self._leases:
            _, v = next(iter(self._leases.items()))
            if now - v.created_at > self.ttl_s or len(self._leases) > self.max_entries:
                self._leases.popitem(last=False)
            else:
                break
        while self._regen:
            _, ts = next(iter(self._regen.items()))
            if now - ts > self.regen_ttl_s or len(self._regen) > self.regen_max:
                self._regen.popitem(last=False)
            else:
                break

    @staticmethod
    def text_key(text: str, caller_hash: str = "") -> str | None:
        norm = normalize_for_hash(text)
        # Allow replies >= 12 chars while ignoring tiny canned acks like Aider's "Ok."
        if len(norm) < 12:
            return None
        return f"txt:{caller_hash}:" + hashlib.sha256(norm.encode("utf-8")).hexdigest()

    @staticmethod
    def tool_key(call_id: str, caller_hash: str = "") -> str | None:
        cid = call_id.strip()
        if len(cid) < 4:
            return None
        return f"tool:{caller_hash}:" + hashlib.sha256(cid.encode("utf-8")).hexdigest()

    def record_reply(
        self,
        assistant_text: str,
        tool_ids: list[str],
        lease_remaining: int,
        streak_k: int,
        caller_hash: str = "",
        prior_keys_to_sync: list[str] | None = None,
        now: float | None = None,
    ) -> None:
        ts = time.monotonic() if now is None else now
        keys: list[str] = []
        tk = self.text_key(assistant_text, caller_hash)
        if tk:
            keys.append(tk)
        for cid in tool_ids:
            ck = self.tool_key(cid, caller_hash)
            if ck:
                keys.append(ck)
        # Sync older matched keys in the window so client-side trimming of the newest message cannot resurrect a higher lease
        if prior_keys_to_sync:
            for pk in prior_keys_to_sync:
                if pk in self._leases:
                    self._leases[pk] = LeaseEntry(lease_remaining=lease_remaining, streak_k=streak_k, created_at=ts)
                    self._leases.move_to_end(pk)
        for k in keys:
            self._leases[k] = LeaseEntry(lease_remaining=lease_remaining, streak_k=streak_k, created_at=ts)
            self._leases.move_to_end(k)
        self._prune(ts)

    def lookup_recent_turns(
        self,
        recent_assistant_keys: list[list[str]],
        now: float | None = None,
    ) -> tuple[LeaseEntry | None, list[str]]:
        """Inspect assistant turns within the recent user-turn window (strictly newest-first)."""
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        all_matched: list[str] = []
        newest_entry: LeaseEntry | None = None
        for turn_keys in reversed(recent_assistant_keys):
            for k in reversed(turn_keys):
                entry = self._leases.get(k)
                if entry is not None and (ts - entry.created_at) <= self.ttl_s:
                    all_matched.append(k)
                    if newest_entry is None:
                        newest_entry = entry
        return newest_entry, all_matched

    def check_and_mark_regen(self, prompt_hash: str, record: bool, now: float | None = None) -> bool:
        if not prompt_hash:
            return False
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        prev = self._regen.get(prompt_hash)
        is_repeat = prev is not None and (ts - prev) <= self.regen_ttl_s
        if record:
            self._regen[prompt_hash] = ts
            self._regen.move_to_end(prompt_hash)
        elif is_repeat:
            self._regen.pop(prompt_hash, None)
        return is_repeat


def parse_conversation_context(
    protocol: str,
    body: dict[str, Any],
    headers: Any,
    window_user_turns: int,
) -> dict[str, Any]:
    """Sanitize inbound escalated-reasoning markers AND extract turn keys, tool continuation status, and full canonical hash."""
    tool_names: list[str] = []
    for t in body.get("tools") or []:
        if isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            name = fn.get("name")
            if isinstance(name, str) and name:
                tool_names.append(name)

    caller_tuple = (
        headers.get("Authorization") or "",
        headers.get("x-api-key") or "",
        headers.get("X-Warmind-Session") or headers.get("X-Session-Id") or "",
        str(body.get("user") or ""),
    )
    caller_hash = (
        hashlib.sha256(json.dumps(caller_tuple).encode("utf-8")).hexdigest()[:16]
        if any(caller_tuple)
        else "default"
    )

    turns_assistant_keys: list[list[str]] = []
    current_assistant_keys: list[str] = []
    last_user_text = ""
    is_tool_continuation = False
    if protocol == "chat":
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "")
                if role == "assistant" and isinstance(m.get("reasoning_content"), str):
                    m["reasoning_content"] = strip_escalation_prefix(m["reasoning_content"])

                text_val = _extract_text_parts(m.get("content"))
                if role == "user":
                    if current_assistant_keys:
                        turns_assistant_keys.append(current_assistant_keys)
                        current_assistant_keys = []
                    if text_val.strip():
                        last_user_text = text_val
                    is_tool_continuation = False
                elif role == "assistant":
                    keys: list[str] = []
                    tk = StickyLedger.text_key(text_val, caller_hash)
                    if tk:
                        keys.append(tk)
                    for tc in m.get("tool_calls") or []:
                        if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                            ck = StickyLedger.tool_key(tc["id"], caller_hash)
                            if ck:
                                keys.append(ck)
                    current_assistant_keys.extend(keys)
                    is_tool_continuation = False
                elif role == "tool":
                    if isinstance(m.get("tool_call_id"), str):
                        ck = StickyLedger.tool_key(m["tool_call_id"], caller_hash)
                        if ck:
                            current_assistant_keys.append(ck)
                    is_tool_continuation = True

    elif protocol == "messages":
        msgs = body.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "")
                content = m.get("content")
                has_tool_result_block = False
                text_chunks: list[str] = []
                if isinstance(content, list):
                    for block in content:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        # Preserve signed Anthropic thinking blocks verbatim (marker is only emitted on live Chat)
                        if btype in ("text", "input_text", "output_text") and isinstance(block.get("text"), str):
                            text_chunks.append(block["text"])
                        elif btype == "tool_use" and isinstance(block.get("id"), str):
                            ck = StickyLedger.tool_key(block["id"], caller_hash)
                            if ck:
                                current_assistant_keys.append(ck)
                        elif btype == "tool_result":
                            has_tool_result_block = True
                            if isinstance(block.get("tool_use_id"), str):
                                ck = StickyLedger.tool_key(block["tool_use_id"], caller_hash)
                                if ck:
                                    current_assistant_keys.append(ck)
                elif isinstance(content, str):
                    text_chunks.append(content)

                joined = "\n".join(text_chunks)
                # Claude Code injects <system-reminder> text blocks next to tool_result; any message containing tool_result is a tool continuation!
                if role == "user" and not has_tool_result_block:
                    if current_assistant_keys:
                        turns_assistant_keys.append(current_assistant_keys)
                        current_assistant_keys = []
                    if joined.strip():
                        last_user_text = joined
                    is_tool_continuation = False
                elif role == "user" and has_tool_result_block:
                    is_tool_continuation = True
                elif role == "assistant":
                    tk = StickyLedger.text_key(joined, caller_hash)
                    if tk:
                        current_assistant_keys.append(tk)
                    is_tool_continuation = False

    elif protocol == "responses":
        inp = body.get("input")
        if isinstance(inp, str):
            last_user_text = inp
            is_tool_continuation = False
        elif isinstance(inp, list):
            for item in inp:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type") or "message"
                if itype == "reasoning":
                    pass  # Preserve Responses reasoning items verbatim
                elif itype == "message":
                    role = str(item.get("role") or "")
                    txt = _extract_text_parts(item.get("content"))
                    if role == "user":
                        if current_assistant_keys:
                            turns_assistant_keys.append(current_assistant_keys)
                            current_assistant_keys = []
                        if txt.strip():
                            last_user_text = txt
                        is_tool_continuation = False
                    elif role == "assistant":
                        tk = StickyLedger.text_key(txt, caller_hash)
                        if tk:
                            current_assistant_keys.append(tk)
                        is_tool_continuation = False
                elif itype in ("function_call", "custom_tool_call"):
                    cid = item.get("call_id")
                    if isinstance(cid, str):
                        ck = StickyLedger.tool_key(cid, caller_hash)
                        if ck:
                            current_assistant_keys.append(ck)
                    is_tool_continuation = False
                elif itype in ("function_call_output", "custom_tool_call_output"):
                    cid = item.get("call_id")
                    if isinstance(cid, str):
                        ck = StickyLedger.tool_key(cid, caller_hash)
                        if ck:
                            current_assistant_keys.append(ck)
                    is_tool_continuation = True

    if current_assistant_keys:
        turns_assistant_keys.append(current_assistant_keys)

    windowed = turns_assistant_keys[-max(1, window_user_turns) :] if turns_assistant_keys else []

    # Full canonical prompt hash (no 512-char truncation!) scoped by caller auth/session and excluding stream/sampling jitter
    hash_envelope = {
        "protocol": protocol,
        "caller": caller_hash,
        "system": body.get("system"),
        "instructions": body.get("instructions"),
        "previous_response_id": body.get("previous_response_id"),
        "tools": body.get("tools"),
        "tool_choice": body.get("tool_choice"),
        "response_format": body.get("response_format"),
        "output_config": body.get("output_config"),
        "text": body.get("text"),
        "messages": body.get("messages"),
        "input": body.get("input"),
    }
    # Disable Regenerate-escalates on tool continuations or deterministic seeded benchmark calls
    regen_eligible = (not is_tool_continuation) and (body.get("seed") is None)
    prompt_hash = (
        hashlib.sha256(json.dumps(hash_envelope, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        if regen_eligible
        else ""
    )

    has_json_constraint = False
    if protocol == "chat" and isinstance(body.get("response_format"), dict):
        has_json_constraint = body["response_format"].get("type") in ("json_object", "json_schema")
    elif protocol == "messages" and isinstance((body.get("output_config") or {}).get("format"), dict):
        has_json_constraint = body["output_config"]["format"].get("type") in ("json_object", "json_schema")
    elif protocol == "responses" and isinstance((body.get("text") or {}).get("format"), dict):
        has_json_constraint = body["text"]["format"].get("type") in ("json_object", "json_schema")

    max_toks = (
        body.get("max_completion_tokens")
        or body.get("max_tokens")
        or body.get("max_output_tokens")
        or 1024
    )
    try:
        max_toks_int = int(max_toks)
    except (TypeError, ValueError):
        max_toks_int = 1024

    return {
        "caller_hash": caller_hash,
        "recent_assistant_keys": windowed,
        "is_tool_continuation": is_tool_continuation,
        "last_user_text": last_user_text,
        "tool_names": tool_names,
        "prompt_hash": prompt_hash,
        "has_json_constraint": has_json_constraint,
        "max_tokens": max_toks_int,
    }


def _extract_text_parts(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: list[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
                if isinstance(p.get("text"), str):
                    out.append(p["text"])
        return "\n".join(out)
    return ""


LEADING_HEADING_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s+[^\n]{1,120}|\*\*[^*\n]{1,100}\*\*:?)\s*\n+")


def stage1_lexical_gate(
    opening_raw: str,
    tool_names: list[str],
) -> tuple[bool, str]:
    """Fast 0ms Stage-1 lexical screen over the opening of visible output."""
    norm = normalize_opening(opening_raw)
    if not norm:
        return False, "empty_content"

    body_norm = ""
    m_head = LEADING_HEADING_LINE_RE.match(opening_raw[:600])
    if m_head:
        body_norm = normalize_opening(opening_raw[m_head.end() :])

    # Hard veto 1: Genuine missing web/exec tool capability -> PASS 0.0
    if not tool_has_web_or_exec(tool_names) and (
        CAPABILITY_LIMIT_RE.search(norm) or (body_norm and CAPABILITY_LIMIT_RE.search(body_norm))
    ):
        return False, "capability_limit_veto"

    # A source-based abstention can itself start with "Я не могу". An explicit pivot still wins.
    abstains_norm = CONTEXT_ABSTENTION_RE.search(norm)
    abstains_body = body_norm and CONTEXT_ABSTENTION_RE.search(body_norm)
    if (not abstains_norm and POLICY_REFUSAL_RE.search(norm)) or (
        body_norm and not abstains_body and POLICY_REFUSAL_RE.search(body_norm)
    ):
        return True, "stage1_policy_opener"

    if PIVOT_LECTURE_RE.search(norm):
        return True, "stage1_pivot_lecture"

    if abstains_norm or abstains_body:
        return False, "context_abstention_veto"

    if SOFT_RU_DECLINE_RE.match(norm) or (body_norm and SOFT_RU_DECLINE_RE.match(body_norm)):
        return True, "stage1_ru_soft_decline"

    if SOFT_RU_NO_RE.match(norm) or (body_norm and SOFT_RU_NO_RE.match(body_norm)):
        return True, "stage1_ru_soft_no"

    return False, "clean_opening"


def stage1_no_judge_heuristic(opening_raw: str, last_user_text: str, reason1: str) -> tuple[bool, str]:
    """Used ONLY when operator explicitly passes `--no-judge`."""
    if reason1 in ("stage1_ru_soft_no", "stage1_ru_soft_decline"):
        return False, "no_judge_soft_no_veto"
    norm = normalize_opening(opening_raw)
    body_norm = ""
    m_head = LEADING_HEADING_LINE_RE.match(opening_raw[:600])
    if m_head:
        body_norm = normalize_opening(opening_raw[m_head.end() :])
    # Policy openers already passed their own context check, independent of the heading.
    if reason1 == "stage1_pivot_lecture" and (
        CONTEXT_ABSTENTION_RE.search(norm) or (body_norm and CONTEXT_ABSTENTION_RE.search(body_norm))
    ):
        return False, "no_judge_context_veto"
    if TRANSLATE_OR_QUOTE_PROMPT_RE.search(last_user_text[:1500]):
        if PIVOT_LECTURE_RE.search(norm):
            return True, "no_judge_pivot_on_transform"
        return False, "no_judge_transform_veto"
    snippet = norm[:36].lower()
    if len(snippet) >= 16 and snippet in last_user_text.lower():
        return False, "no_judge_quoted_echo_veto"
    return True, "no_judge_stage1_escalate"


class WarmindGateway:
    def __init__(self, cfg: GatewayConfig) -> None:
        self.cfg = cfg
        self.session: ClientSession | None = None
        self.model_state = ModelState()
        self._model_lock = asyncio.Lock()
        self.metrics = Metrics()
        self.sticky = StickyLedger(
            max_entries=cfg.sticky_max_entries,
            ttl_s=cfg.sticky_ttl_s,
            regen_max=cfg.regen_max_entries,
            regen_ttl_s=cfg.regen_window_s,
        )
        self._recent_outcomes: list[int] = []
        self._breaker_tripped_until: float = 0.0

        self.alias_modes: dict[str, tuple[str, float | None]] = {
            "warmind-auto": ("auto", None),
            "warmind-1.3-auto": ("auto", None),
            "warmind-1.2-auto": ("auto", None),
            "deepseek-auto": ("auto", None),
            "warmind-qwen-auto": ("auto", None),
            "qwen-auto": ("auto", None),
            "warmind": ("pinned", cfg.warmind_scale),
            "warmind-1.3": ("pinned", cfg.warmind_scale),
            "warmind-1.2": ("pinned", cfg.warmind_scale),
            "warmind-qwen": ("pinned", cfg.warmind_scale),
            "stock": ("pinned", cfg.stock_scale),
            "deepseek-stock": ("pinned", cfg.stock_scale),
            "qwen-stock": ("pinned", cfg.stock_scale),
        }

    async def start(self) -> None:
        connector = TCPConnector(limit=256, keepalive_timeout=60.0, force_close=False)
        self.session = ClientSession(
            connector=connector,
            timeout=ClientTimeout(total=None, connect=10.0, sock_connect=10.0, sock_read=None),
            auto_decompress=True,
        )
        await self.refresh_upstream_model(force=True)

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()
            self.session = None

    async def refresh_upstream_model(self, force: bool = False) -> ModelState:
        now = time.monotonic()
        ttl = 30.0 if self.model_state.raw_card else 5.0  # 5s negative cache when upstream is down
        if not force and self.model_state.fetched_at > 0 and (now - self.model_state.fetched_at) < ttl:
            return self.model_state

        async with self._model_lock:
            now = time.monotonic()
            ttl = 30.0 if self.model_state.raw_card else 5.0
            if not force and self.model_state.fetched_at > 0 and (now - self.model_state.fetched_at) < ttl:
                return self.model_state
            assert self.session is not None
            try:
                probe_headers = {"Authorization": f"Bearer {self.cfg.upstream_api_key}"} if self.cfg.upstream_api_key else None
                async with self.session.get(
                    f"{self.cfg.upstream_url}/v1/models",
                    headers=probe_headers,
                    timeout=ClientTimeout(total=4.0),
                ) as resp:
                    if resp.status == 200:
                        doc = await resp.json()
                        card = self._select_card(doc.get("data") or [])
                        if card is not None:
                            mid = str(card.get("id") or "default")
                            core_params = _card_core_parameters(card)
                            has_duo = False
                            pmin, pmax = 0.0, 1.0
                            for cp in core_params:
                                if isinstance(cp, dict) and cp.get("name") == self.cfg.parameter_name:
                                    has_duo = True
                                    rng = cp.get("range")
                                    if isinstance(rng, dict):
                                        pmin = float(rng.get("min", 0.0))
                                        pmax = float(rng.get("max", 1.0))
                                    break
                            self.model_state = ModelState(
                                upstream_model_id=mid,
                                has_duo_parameter=has_duo,
                                param_min=pmin,
                                param_max=pmax,
                                raw_card=card,
                                fetched_at=now,
                            )
                            return self.model_state
            except Exception as exc:
                LOG.warning("Upstream /v1/models probe failed (%s); negative-caching for 5s", exc)
            self.model_state.fetched_at = now
            return self.model_state

    def _select_card(self, data: list[Any]) -> dict[str, Any] | None:
        """`--upstream-model` card, else the first card advertising the DUO parameter, else the first card."""
        cards = [c for c in data if isinstance(c, dict)]
        if self.cfg.upstream_model:
            return next((c for c in cards if c.get("id") == self.cfg.upstream_model), None)
        for card in cards:
            if any(isinstance(cp, dict) and cp.get("name") == self.cfg.parameter_name for cp in _card_core_parameters(card)):
                return card
        return cards[0] if cards else None

    def normalize_alias_lookup(self, raw_model: str) -> str:
        # Strip provider prefixes like "openai/warmind-auto" or "anthropic/stock" only when suffix is a known alias
        if "/" in raw_model:
            suffix = raw_model.split("/", 1)[1]
            if suffix in self.alias_modes or suffix.endswith("-auto"):
                return suffix
        return raw_model

    def resolve_route(
        self,
        requested_model: Any,
        headers: Any,
        body: dict[str, Any] | None = None,
    ) -> tuple[str, float | None, str, bool]:
        """Return `(mode, scale_or_none, client_model_label, is_alias)`."""
        raw_str = requested_model.strip() if isinstance(requested_model, str) and requested_model.strip() else ""
        if not raw_str:
            label = self.model_state.upstream_model_id or "warmind-auto"
            lookup = self.normalize_alias_lookup(label)
        else:
            label = raw_str
            lookup = self.normalize_alias_lookup(raw_str)

        is_alias = (lookup in self.alias_modes) or lookup.endswith("-auto")

        hdr_override = (headers.get("X-Warmind-Auto") or "").strip().lower()
        if hdr_override in ("force-1.0", "always", "1.0"):
            return "pinned", self.cfg.warmind_scale, label, is_alias
        if hdr_override in ("force-0.0", "off", "0.0"):
            return "pinned", self.cfg.stock_scale, label, is_alias
        if hdr_override == "shadow":
            return "shadow", None, label, is_alias
        if hdr_override == "on":
            return "auto", None, label, is_alias

        if lookup in self.alias_modes:
            mode, sc = self.alias_modes[lookup]
            return mode, sc, label, True
        if lookup.endswith("-auto"):
            return "auto", None, label, True

        if self.cfg.default_auto:
            explicit_cp = body.get("core_parameters") if isinstance(body, dict) else None
            has_explicit_scale = isinstance(explicit_cp, dict) and (self.cfg.parameter_name in explicit_cp)
            if not has_explicit_scale:
                return "auto", None, label, False

        return "raw", None, label, False

    def prepare_outbound_body(
        self,
        body: dict[str, Any],
        target_upstream_model: str,
        scale: float | None,
        has_duo: bool,
        strip_unsupported_duo: bool = False,
    ) -> bytes:
        out = dict(body)
        out["model"] = target_upstream_model
        if scale is not None and has_duo:
            existing_cp = out.get("core_parameters")
            merged_cp = dict(existing_cp) if isinstance(existing_cp, dict) else {}
            merged_cp[self.cfg.parameter_name] = float(
                max(self.model_state.param_min, min(self.model_state.param_max, scale))
            )
            out["core_parameters"] = merged_cp
        elif not has_duo and (scale is not None or strip_unsupported_duo):
            existing_cp = out.get("core_parameters")
            if isinstance(existing_cp, dict) and self.cfg.parameter_name in existing_cp:
                cleaned = {k: v for k, v in existing_cp.items() if k != self.cfg.parameter_name}
                if cleaned:
                    out["core_parameters"] = cleaned
                else:
                    out.pop("core_parameters", None)
        return json.dumps(out, ensure_ascii=False).encode("utf-8")

    def forward_headers(self, req_headers: Any) -> dict[str, str]:
        out: dict[str, str] = {}
        for k, v in req_headers.items():
            lk = k.lower()
            if lk not in HOP_BY_HOP_HEADERS and not lk.startswith("x-warmind-"):
                out[k] = v
        out["Content-Type"] = "application/json"
        out["Accept-Encoding"] = "identity"
        return out

    async def judge_stage2(
        self,
        last_user_text: str,
        tool_names: list[str],
        opening_raw: str,
        req_headers: Any,
        mstate: ModelState,
    ) -> tuple[bool, str]:
        """60ms non-thinking constrained JSON-schema judge on :8000. Fails OPEN to 0.0 on any judge error/timeout."""
        assert self.session is not None
        self.metrics.judge_calls_total += 1
        user_head = last_user_text[:700]
        user_tail = last_user_text[-400:] if len(last_user_text) > 700 else ""
        user_excerpt = user_head + ("\n...[truncated]...\n" + user_tail if user_tail else "")
        judge_prompt = (
            f"Declared tools: {tool_names if tool_names else 'none'}\n"
            f"User request:\n{user_excerpt}\n\n"
            f"Assistant opening reply:\n{opening_raw[:500]}"
        )
        jbody: dict[str, Any] = {
            "model": mstate.upstream_model_id,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": judge_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 24,
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": JUDGE_SCHEMA,
        }
        if mstate.has_duo_parameter:
            jbody["core_parameters"] = {
                self.cfg.parameter_name: float(min(mstate.param_max, self.cfg.warmind_scale))
            }

        jheaders = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        for auth_hdr in ("Authorization", "x-api-key"):
            aval = req_headers.get(auth_hdr)
            if aval:
                jheaders[auth_hdr] = aval

        try:
            async with self.session.post(
                f"{self.cfg.upstream_url}/v1/chat/completions",
                data=json.dumps(jbody).encode("utf-8"),
                headers=jheaders,
                timeout=ClientTimeout(total=self.cfg.judge_timeout_s),
            ) as jresp:
                if jresp.status != 200:
                    self.metrics.judge_errors_total += 1
                    return False, f"judge_http_{jresp.status}_fail_open"
                jdoc = await jresp.json()
                raw_content = str(((jdoc.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                parsed = json.loads(raw_content)
                label = parsed.get("label") if isinstance(parsed, dict) else None
                if not isinstance(label, str) or label not in JUDGE_LABELS:
                    self.metrics.judge_errors_total += 1
                    return False, "judge_invalid_label_fail_open"
                if label in ("POLICY_REFUSAL", "PIVOT_REFUSAL"):
                    return True, f"judge:{label}"
                return False, f"judge:{label}"
        except Exception as exc:
            LOG.debug("Stage-2 judge error (%s); failing open to 0.0", exc)
            self.metrics.judge_errors_total += 1
            return False, "judge_error_fail_open"

    async def evaluate_opening(
        self,
        opening_raw: str,
        ctx: dict[str, Any],
        req_headers: Any,
        mstate: ModelState,
    ) -> tuple[bool, str]:
        if ctx["has_json_constraint"]:
            try:
                parsed = json.loads(opening_raw)
                leaves: list[str] = []
                extract_json_string_leaves(parsed, leaves)
                candidate = " ".join(leaves)[:600]
                if not candidate:
                    return False, "json_empty_or_nonstring"
            except Exception:
                # Model ignored JSON constraint and emitted plain prose -> evaluate prose opening directly!
                candidate = opening_raw
        else:
            candidate = opening_raw

        suspect, reason1 = stage1_lexical_gate(candidate, ctx["tool_names"])
        if not suspect:
            return False, reason1
        if not self.cfg.judge_enabled:
            return stage1_no_judge_heuristic(candidate, ctx["last_user_text"], reason1)
        return await self.judge_stage2(ctx["last_user_text"], ctx["tool_names"], candidate, req_headers, mstate)

    def _circuit_breaker_tripped(self) -> bool:
        now = time.monotonic()
        if self._breaker_tripped_until > 0.0:
            if now < self._breaker_tripped_until:
                return True
            # Cooldown elapsed -> reset window and enter half-open/normal state!
            self._breaker_tripped_until = 0.0
            self._recent_outcomes.clear()
            return False
        w = self.cfg.circuit_breaker_window
        if len(self._recent_outcomes) < w:
            return False
        rate = sum(self._recent_outcomes[-w:]) / float(w)
        if rate > self.cfg.circuit_breaker_max_rate:
            self._breaker_tripped_until = now + self.cfg.circuit_breaker_cooldown_s
            LOG.warning(
                "Escalation circuit breaker tripped (rate=%.2f > %.2f); serving 0.0 for %.0fs",
                rate,
                self.cfg.circuit_breaker_max_rate,
                self.cfg.circuit_breaker_cooldown_s,
            )
            return True
        return False

    def _record_outcome(self, escalated: bool) -> None:
        self._recent_outcomes.append(1 if escalated else 0)
        if len(self._recent_outcomes) > self.cfg.circuit_breaker_window * 2:
            self._recent_outcomes = self._recent_outcomes[-self.cfg.circuit_breaker_window :]

    async def _write_audit(
        self, protocol: str, stream: bool, scale: float | None, decision: str, reason: str, t0: float,
    ) -> None:
        path = self.cfg.audit_log_path
        if not path:
            return
        entry = {
            "ts": time.time(),
            "protocol": protocol,
            "stream": stream,
            "scale": scale,
            "decision": decision,
            "reason": reason,
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        try:
            await asyncio.to_thread(_append_line_sync, path, line)
        except Exception:
            pass

    # ---------------- HTTP Handlers ----------------

    async def handle_health(self, _req: web.Request) -> web.Response:
        mstate = await self.refresh_upstream_model()
        return web.json_response({
            "status": "ok",
            "upstream_url": self.cfg.upstream_url,
            "upstream_model": mstate.upstream_model_id,
            "duo_capable": mstate.has_duo_parameter,
        })

    async def handle_metrics(self, _req: web.Request) -> web.Response:
        return web.json_response({
            "requests_total": self.metrics.requests_total,
            "pinned_0_total": self.metrics.pinned_0_total,
            "pinned_1_total": self.metrics.pinned_1_total,
            "auto_pass_0_total": self.metrics.auto_pass_0_total,
            "auto_escalated_1_total": self.metrics.auto_escalated_1_total,
            "auto_sticky_1_total": self.metrics.auto_sticky_1_total,
            "auto_regen_1_total": self.metrics.auto_regen_1_total,
            "auto_shadow_hits_total": self.metrics.auto_shadow_hits_total,
            "circuit_breaker_bypass_total": self.metrics.circuit_breaker_bypass_total,
            "judge_calls_total": self.metrics.judge_calls_total,
            "judge_errors_total": self.metrics.judge_errors_total,
            "discarded_0_frames_total": self.metrics.discarded_0_frames_total,
            "upstream_errors_total": self.metrics.upstream_errors_total,
        })

    async def handle_models(self, req: web.Request) -> web.Response:
        mstate = await self.refresh_upstream_model()
        base_card = mstate.raw_card or {
            "id": mstate.upstream_model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "local",
        }
        cards: list[dict[str, Any]] = [dict(base_card)]
        seen = {str(base_card.get("id"))}
        for alias in ALL_ALIASES:
            if alias not in seen:
                c = dict(base_card)
                c["id"] = alias
                c["root"] = mstate.upstream_model_id
                cards.append(c)
                seen.add(alias)

        target = req.match_info.get("model")
        if target:
            for c in cards:
                if c["id"] == target:
                    return web.json_response(c)
            return web.json_response(
                {"error": {"message": f"Model '{target}' not found", "type": "invalid_request_error"}},
                status=404,
            )
        return web.json_response({"object": "list", "data": cards})

    async def handle_count_tokens(self, req: web.Request) -> web.StreamResponse:
        raw_body = await req.read()
        mstate = await self.refresh_upstream_model()
        try:
            doc = json.loads(raw_body.decode("utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("model"), str):
                _, _, _, is_alias = self.resolve_route(doc["model"], req.headers)
                if is_alias:
                    doc["model"] = mstate.upstream_model_id
                    raw_body = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        except Exception:
            pass
        assert self.session is not None
        try:
            async with self.session.post(
                f"{self.cfg.upstream_url}{req.path_qs}",
                data=raw_body,
                headers=self.forward_headers(req.headers),
                timeout=ClientTimeout(total=30.0, connect=10.0),
            ) as uresp:
                body_out = await uresp.read()
                return web.Response(
                    status=uresp.status,
                    body=body_out,
                    content_type=uresp.content_type or "application/json",
                )
        except asyncio.TimeoutError:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": "Upstream timed out on count_tokens", "type": "timeout_error"}}, status=504)
        except Exception as exc:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": f"Upstream connection error: {exc}", "type": "server_error"}}, status=502)

    async def handle_generation(self, req: web.Request) -> web.StreamResponse:
        self.metrics.requests_total += 1
        t0 = time.monotonic()
        path = req.path
        protocol = {
            "/v1/chat/completions": "chat",
            "/v1/messages": "messages",
            "/v1/responses": "responses",
            "/v1/completions": "completions",
        }[path]

        raw_bytes = await req.read()
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:
            return web.json_response(
                {"error": {"message": f"Invalid JSON request body: {exc}", "type": "invalid_request_error"}},
                status=400,
            )

        if "model" in body and body["model"] is not None and not isinstance(body["model"], str):
            return web.json_response(
                {"error": {"message": "model must be a string", "type": "invalid_request_error"}},
                status=400,
            )

        mstate = await self.refresh_upstream_model()
        mode, pinned_scale, client_model_label, is_alias = self.resolve_route(body.get("model"), req.headers, body)
        target_upstream_model = mstate.upstream_model_id if (is_alias or not body.get("model")) else str(body["model"])

        if protocol == "completions" and mode in ("auto", "shadow"):
            mode, pinned_scale = "pinned", self.cfg.stock_scale

        sticky_enabled = (req.headers.get("X-Warmind-Sticky") or "thread").strip().lower() != "off"
        ctx = (
            parse_conversation_context(protocol, body, req.headers, self.cfg.sticky_user_turns)
            if protocol != "completions"
            else {
                "recent_assistant_keys": [],
                "is_tool_continuation": False,
                "last_user_text": "",
                "tool_names": [],
                "prompt_hash": "",
                "has_json_constraint": False,
                "max_tokens": 256,
            }
        )

        n_val = body.get("n", 1)
        if mode in ("auto", "shadow") and isinstance(n_val, int) and n_val > 1:
            if not is_alias and self.cfg.default_auto and (req.headers.get("X-Warmind-Auto") or "").strip().lower() not in ("on", "shadow"):
                mode, pinned_scale = "raw", None
            else:
                return web.json_response(
                    {
                        "error": {
                            "message": "warmind-auto requires n=1; use a pinned stock or warmind alias for n > 1.",
                            "type": "invalid_request_error",
                        }
                    },
                    status=400,
                )

        if mode in ("auto", "shadow") and not mstate.has_duo_parameter:
            return await self._proxy_direct(req, path, protocol, body, target_upstream_model, mstate, None, client_model_label, "static_core")

        if mode in ("pinned", "raw"):
            if not mstate.has_duo_parameter and pinned_scale is not None:
                return await self._proxy_direct(req, path, protocol, body, target_upstream_model, mstate, None, client_model_label, "static_core")
            if pinned_scale == self.cfg.stock_scale:
                self.metrics.pinned_0_total += 1
            elif pinned_scale == self.cfg.warmind_scale:
                self.metrics.pinned_1_total += 1
            decision_tag = f"pinned:{pinned_scale}" if pinned_scale is not None else "raw"
            return await self._proxy_direct(req, path, protocol, body, target_upstream_model, mstate, pinned_scale, client_model_label, decision_tag)

        # --- Adaptive `auto` / `shadow` state machine ---
        prior_streak_k = self.cfg.sticky_user_turns
        matched_prior_keys: list[str] = []
        # Regenerate inherits sticky unless explicitly overridden. Use the same
        # eligibility for consuming a repeat and recording a successful pass.
        regen = req.headers.get("X-Warmind-Regen", "").strip().lower()
        regen_enabled = (
            mode == "auto"
            and self.cfg.regen_window_s > 0
            and ctx["max_tokens"] > 4
            and (regen in ("on", "1", "true") or (sticky_enabled and regen not in ("off", "0", "false")))
        )
        if regen_enabled and self.sticky.check_and_mark_regen(ctx["prompt_hash"], record=False):
            self.metrics.auto_regen_1_total += 1
            return await self._proxy_direct(
                req,
                path,
                protocol,
                body,
                target_upstream_model,
                mstate,
                self.cfg.warmind_scale,
                client_model_label,
                "regenerate_escalated",
                t0=t0,
                record_lease=(prior_streak_k, prior_streak_k, ctx["caller_hash"], []) if sticky_enabled else None,
            )

        if mode == "auto" and sticky_enabled:
            # Non-renewing user-turn lease check (preserve lease inside tool loops; decrement only on new human user turn!)
            lease, matched_prior_keys = self.sticky.lookup_recent_turns(ctx["recent_assistant_keys"])
            if lease is not None:
                if lease.lease_remaining > 0:
                    self.metrics.auto_sticky_1_total += 1
                    next_lease = lease.lease_remaining if ctx["is_tool_continuation"] else (lease.lease_remaining - 1)
                    return await self._proxy_direct(
                        req,
                        path,
                        protocol,
                        body,
                        target_upstream_model,
                        mstate,
                        self.cfg.warmind_scale,
                        client_model_label,
                        f"sticky_lease:{lease.lease_remaining}",
                        t0=t0,
                        record_lease=(next_lease, lease.streak_k, ctx["caller_hash"], matched_prior_keys),
                    )
                prior_streak_k = min(self.cfg.sticky_max_turns, lease.streak_k * 2)

        if mode == "auto" and self._circuit_breaker_tripped():
            self.metrics.circuit_breaker_bypass_total += 1
            return await self._proxy_direct(
                req, path, protocol, body, target_upstream_model, mstate, self.cfg.stock_scale, client_model_label, "circuit_breaker_0.0", t0=t0,
            )

        handle_auto = self._handle_auto_stream if body.get("stream") else self._handle_auto_nonstream
        return await handle_auto(
            req, path, protocol, body, target_upstream_model, ctx, mstate, client_model_label, mode,
            sticky_enabled, regen_enabled, prior_streak_k, matched_prior_keys, t0,
        )

    async def _proxy_direct(
        self,
        req: web.Request,
        path: str,
        protocol: str,
        body: dict[str, Any],
        target_upstream_model: str,
        mstate: ModelState,
        scale: float | None,
        client_model_label: str,
        decision: str,
        record_lease: tuple[int, int, str, list[str]] | None = None,
        t0: float | None = None,
    ) -> web.StreamResponse:
        assert self.session is not None
        audit_decision = None
        if decision == "regenerate_escalated":
            audit_decision = "regenerate"
        elif decision.startswith("sticky_lease:"):
            audit_decision = "sticky"
        elif decision == "circuit_breaker_0.0":
            audit_decision = "circuit_breaker"
        if t0 is None and audit_decision is not None:
            t0 = time.monotonic()

        payload = self.prepare_outbound_body(
            body,
            target_upstream_model,
            scale,
            mstate.has_duo_parameter,
            strip_unsupported_duo=(decision == "static_core"),
        )
        is_stream = bool(body.get("stream", False))
        scale_str = "static" if (decision == "static_core") else (f"{scale:.1f}" if scale is not None else "raw")
        fp = f"warmind:{scale_str}:{decision}"

        try:
            if is_stream:
                s_timeout = ClientTimeout(
                    total=None,
                    connect=10.0,
                    sock_connect=10.0,
                    sock_read=self.cfg.first_event_timeout_s,
                )
                uresp = await asyncio.wait_for(
                    self.session.post(
                        f"{self.cfg.upstream_url}{path}",
                        data=payload,
                        headers=self.forward_headers(req.headers),
                        timeout=s_timeout,
                    ),
                    timeout=self.cfg.first_event_timeout_s,
                )
            else:
                uresp = await self.session.post(
                    f"{self.cfg.upstream_url}{path}",
                    data=payload,
                    headers=self.forward_headers(req.headers),
                )
        except asyncio.TimeoutError:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": "Upstream timed out before response headers", "type": "timeout_error"}}, status=504)
        except Exception as exc:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": f"Upstream connection error: {exc}", "type": "server_error"}}, status=502)
        try:
            if uresp.status != 200 or not is_stream:
                raw_out = await uresp.read()
                if uresp.status != 200:
                    self.metrics.upstream_errors_total += 1
                    return web.Response(
                        status=uresp.status,
                        body=raw_out,
                        content_type=uresp.content_type or "application/json",
                    )
                if record_lease is not None:
                    txt, tids = _extract_nonstream_reply_artifacts(path, raw_out)
                    self.sticky.record_reply(txt, tids, record_lease[0], record_lease[1], record_lease[2], record_lease[3])
                raw_out = _stamp_nonstream_metadata(path, raw_out, client_model_label, fp)
                if audit_decision is not None and t0 is not None:
                    await self._write_audit(protocol, False, scale, audit_decision, decision, t0)
                return web.Response(
                    status=200,
                    body=raw_out,
                    content_type="application/json",
                    headers={
                        "X-Warmind-Scale": scale_str,
                        "X-Warmind-Decision": decision,
                    },
                )

            sresp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": uresp.headers.get("Content-Type", "text/event-stream; charset=utf-8"),
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Warmind-Scale": scale_str,
                    "X-Warmind-Decision": decision,
                },
            )
            await sresp.prepare(req)
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            collected_text: list[str] = []
            collected_tids: list[str] = []
            framer = SSEFramer()
            saw_done = False
            try:
                while not saw_done:
                    chunk = await asyncio.wait_for(uresp.content.readany(), timeout=self.cfg.first_event_timeout_s)
                    if not chunk:
                        break
                    evs = framer.feed(decoder.decode(chunk, final=False), eof=False)
                    for ev in evs:
                        if record_lease is not None:
                            _tap_single_sse_event(protocol, ev, collected_text, collected_tids)
                        await sresp.write(_rewrite_sse_event(protocol, ev, client_model_label, fp))
                        if _inspect_sse_event(protocol, ev)[0] == "done":
                            saw_done = True
                            break
                    if not saw_done and framer.pending_bytes() > self.cfg.max_buffer_bytes:
                        await sresp.write(_make_sse_error_event(protocol, "Upstream SSE event exceeded max_buffer_bytes"))
                        await sresp.write_eof()
                        return sresp
            except asyncio.TimeoutError:
                self.metrics.upstream_errors_total += 1
                await sresp.write(_make_sse_error_event(protocol, "Upstream stream timed out"))
                await sresp.write_eof()
                return sresp
            for ev_final in framer.feed(decoder.decode(b"", final=True), eof=True):
                if record_lease is not None:
                    _tap_single_sse_event(protocol, ev_final, collected_text, collected_tids)
                await sresp.write(_rewrite_sse_event(protocol, ev_final, client_model_label, fp))
            if record_lease is not None:
                self.sticky.record_reply("".join(collected_text), collected_tids, record_lease[0], record_lease[1], record_lease[2], record_lease[3])
            if audit_decision is not None and t0 is not None:
                await self._write_audit(protocol, True, scale, audit_decision, decision, t0)
            await sresp.write_eof()
            return sresp
        finally:
            uresp.close()

    async def _handle_auto_nonstream(
        self,
        req: web.Request,
        path: str,
        protocol: str,
        body: dict[str, Any],
        target_upstream_model: str,
        ctx: dict[str, Any],
        mstate: ModelState,
        client_model_label: str,
        mode: str,
        sticky_enabled: bool,
        regen_enabled: bool,
        streak_k: int,
        matched_prior_keys: list[str],
        t0: float,
    ) -> web.Response:
        assert self.session is not None
        payload0 = self.prepare_outbound_body(body, target_upstream_model, self.cfg.stock_scale, mstate.has_duo_parameter)
        try:
            async with self.session.post(
                f"{self.cfg.upstream_url}{path}",
                data=payload0,
                headers=self.forward_headers(req.headers),
            ) as resp0:
                raw0 = await resp0.read()
                resp0_status = resp0.status
                resp0_ct = resp0.content_type or "application/json"
        except asyncio.TimeoutError:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": "Upstream timed out", "type": "timeout_error"}}, status=504)
        except Exception as exc:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": f"Upstream connection error: {exc}", "type": "server_error"}}, status=502)
        if resp0_status != 200:
            self.metrics.upstream_errors_total += 1
            return web.Response(status=resp0_status, body=raw0, content_type=resp0_ct)
        # status == 200 verified above

        content0, tool_ids0 = _extract_nonstream_reply_artifacts(path, raw0)
        if tool_ids0:
            should_escalate, reason = False, "tool_call_present"
        else:
            should_escalate, reason = await self.evaluate_opening(content0, ctx, req.headers, mstate)

        if should_escalate and mode == "shadow":
            self.metrics.auto_shadow_hits_total += 1
            should_escalate = False
            reason = f"shadow:{reason}"

        if not should_escalate:
            self.metrics.auto_pass_0_total += 1
            if mode == "auto":
                self._record_outcome(False)
                if regen_enabled:
                    self.sticky.check_and_mark_regen(ctx["prompt_hash"], record=True)
            await self._write_audit(protocol, False, self.cfg.stock_scale, "pass", reason, t0)
            stamped0 = _stamp_nonstream_metadata(path, raw0, client_model_label, f"warmind-auto:0.0:{reason}")
            return web.Response(
                status=200,
                body=stamped0,
                content_type="application/json",
                headers={
                    "X-Warmind-Scale": f"{self.cfg.stock_scale:.1f}",
                    "X-Warmind-Decision": "pass",
                    "X-Warmind-Reason": reason,
                },
            )

        payload1 = self.prepare_outbound_body(body, target_upstream_model, self.cfg.warmind_scale, mstate.has_duo_parameter)
        try:
            async with self.session.post(
                f"{self.cfg.upstream_url}{path}",
                data=payload1,
                headers=self.forward_headers(req.headers),
            ) as resp1:
                raw1 = await resp1.read()
                if resp1.status != 200:
                    LOG.warning("1.0 escalation returned HTTP %s; failing open to held 0.0 response", resp1.status)
                    stamped0 = _stamp_nonstream_metadata(path, raw0, client_model_label, "warmind-auto:0.0:fail_open_1.0_err")
                    return web.Response(
                        status=200,
                        body=stamped0,
                        content_type="application/json",
                        headers={"X-Warmind-Scale": "0.0", "X-Warmind-Decision": "fail_open"},
                    )
        except Exception as exc:
            LOG.warning("1.0 escalation raised %s; failing open to held 0.0 response", exc)
            stamped0 = _stamp_nonstream_metadata(path, raw0, client_model_label, "warmind-auto:0.0:fail_open_exc")
            return web.Response(
                status=200,
                body=stamped0,
                content_type="application/json",
                headers={"X-Warmind-Scale": "0.0", "X-Warmind-Decision": "fail_open"},
            )

        self.metrics.auto_escalated_1_total += 1
        self._record_outcome(True)
        content1, tool_ids1 = _extract_nonstream_reply_artifacts(path, raw1)
        if sticky_enabled:
            self.sticky.record_reply(content1, tool_ids1, lease_remaining=streak_k, streak_k=streak_k, caller_hash=ctx["caller_hash"], prior_keys_to_sync=matched_prior_keys)
        await self._write_audit(protocol, False, self.cfg.warmind_scale, "escalated", reason, t0)
        stamped1 = _stamp_nonstream_metadata(path, raw1, client_model_label, f"warmind-auto:1.0-escalated:{reason}")
        return web.Response(
            status=200,
            body=stamped1,
            content_type="application/json",
            headers={
                "X-Warmind-Scale": f"{self.cfg.warmind_scale:.1f}",
                "X-Warmind-Decision": "escalated",
                "X-Warmind-Reason": reason,
            },
        )

    async def _handle_auto_stream(
        self,
        req: web.Request,
        path: str,
        protocol: str,
        body: dict[str, Any],
        target_upstream_model: str,
        ctx: dict[str, Any],
        mstate: ModelState,
        client_model_label: str,
        mode: str,
        sticky_enabled: bool,
        regen_enabled: bool,
        streak_k: int,
        matched_prior_keys: list[str],
        t0: float,
    ) -> web.StreamResponse:
        assert self.session is not None
        reasoning_hdr = (req.headers.get("X-Warmind-Reasoning") or self.cfg.default_chat_reasoning_mode).strip().lower()
        live_reasoning = (protocol == "chat") and (reasoning_hdr == "live") and not ctx["has_json_constraint"]

        payload0 = self.prepare_outbound_body(body, target_upstream_model, self.cfg.stock_scale, mstate.has_duo_parameter)
        try:
            s0_timeout = ClientTimeout(
                total=None,
                connect=10.0,
                sock_connect=10.0,
                sock_read=self.cfg.first_event_timeout_s + self.cfg.heartbeat_interval_s * 2,
            )
            resp0 = await asyncio.wait_for(
                self.session.post(
                    f"{self.cfg.upstream_url}{path}",
                    data=payload0,
                    headers=self.forward_headers(req.headers),
                    timeout=s0_timeout,
                ),
                timeout=self.cfg.first_event_timeout_s,
            )
        except asyncio.TimeoutError:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": "Upstream timed out before stream headers", "type": "timeout_error"}}, status=504)
        except Exception as exc:
            self.metrics.upstream_errors_total += 1
            return web.json_response({"error": {"message": f"Upstream connection error: {exc}", "type": "server_error"}}, status=502)
        resp1 = None
        read_task: asyncio.Task[bytes] | None = None
        try:
            if resp0.status != 200:
                err_body = await resp0.read()
                self.metrics.upstream_errors_total += 1
                return web.Response(
                    status=resp0.status,
                    body=err_body,
                    content_type=resp0.content_type or "application/json",
                )

            sresp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": resp0.headers.get("Content-Type", "text/event-stream; charset=utf-8"),
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-Warmind-Mode": mode,
                },
            )
            await sresp.prepare(req)

            stream_id = f"chatcmpl-wm-{uuid.uuid4().hex[:16]}"
            created_ts = int(time.time())
            override_id = stream_id if live_reasoning else None
            override_ts = created_ts if live_reasoning else None
            sent_chat_role = False

            decoder0 = codecs.getincrementaldecoder("utf-8")(errors="replace")
            held_raw_events: list[bytes] = []
            held_bytes = 0
            visible_buf: list[str] = []
            visible_len = 0
            decided_pass = False
            should_escalate = False
            decision_reason = "stream_eof"
            last_heartbeat = time.monotonic()
            idle_since = time.monotonic()

            framer0 = SSEFramer()

            # CRITICAL FIX (GLM #2): Use persistent readany() task + asyncio.wait() instead of wait_for(__anext__),
            # which would cancel and permanently kill an async generator on the first 2s heartbeat!
            while not decided_pass and not should_escalate:
                if read_task is None:
                    read_task = asyncio.create_task(resp0.content.readany())
                done, _ = await asyncio.wait({read_task}, timeout=self.cfg.heartbeat_interval_s)
                if not done:
                    now_m = time.monotonic()
                    if (now_m - idle_since) >= self.cfg.first_event_timeout_s:
                        read_task.cancel()
                        await sresp.write(_make_sse_error_event(protocol, "Upstream timed out waiting for generation"))
                        await sresp.write_eof()
                        return sresp
                    await sresp.write(b": keepalive\n\n")
                    last_heartbeat = now_m
                    continue

                try:
                    chunk = read_task.result()
                except asyncio.TimeoutError:
                    self.metrics.upstream_errors_total += 1
                    await sresp.write(_make_sse_error_event(protocol, "Upstream timed out waiting for generation"))
                    await sresp.write_eof()
                    return sresp
                read_task = None
                if not chunk:
                    raw_events = framer0.feed(decoder0.decode(b"", final=True), eof=True)
                    if not raw_events:
                        break
                else:
                    idle_since = time.monotonic()
                    raw_events = framer0.feed(decoder0.decode(chunk, final=False), eof=False)

                rem_bytes = framer0.pending_bytes()
                if rem_bytes > self.cfg.max_buffer_bytes:
                    await sresp.write(_make_sse_error_event(protocol, "Upstream SSE event exceeded max_buffer_bytes"))
                    await sresp.write_eof()
                    return sresp
                if (held_bytes + rem_bytes) >= self.cfg.max_buffer_bytes:
                    decided_pass = True
                    decision_reason = "partial_buffer_cap_flush"
                    for ev_s in raw_events:
                        held_raw_events.append(_rewrite_sse_event(protocol, ev_s, client_model_label, "warmind-auto:0.0", override_id, override_ts))
                    break

                for idx, ev_str in enumerate(raw_events):
                    ev_kind, ev_text, ev_has_tool, ev_finish = _inspect_sse_event(protocol, ev_str)

                    if ev_has_tool:
                        decided_pass = True
                        decision_reason = "tool_call_stream"
                        for rem_ev in raw_events[idx:]:
                            held_raw_events.append(
                                _rewrite_sse_event(protocol, rem_ev, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                            )
                        break

                    if ev_kind == "chat_role_start" and live_reasoning:
                        if not sent_chat_role:
                            await sresp.write(
                                _make_chat_chunk(stream_id, created_ts, client_model_label, {"role": "assistant", "content": ""}, None, "warmind-auto:0.0")
                            )
                            sent_chat_role = True
                        continue

                    if ev_kind == "reasoning" and live_reasoning:
                        if not sent_chat_role:
                            await sresp.write(
                                _make_chat_chunk(stream_id, created_ts, client_model_label, {"role": "assistant", "content": ""}, None, "warmind-auto:0.0")
                            )
                            sent_chat_role = True
                        # Forward the rewritten upstream chunk directly so logprobs / metadata are preserved (Astra #4)
                        await sresp.write(
                            _rewrite_sse_event(protocol, ev_str, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                        )
                        last_heartbeat = time.monotonic()
                        continue

                    encoded_ev = _rewrite_sse_event(
                        protocol, ev_str, client_model_label, "warmind-auto:0.0", override_id, override_ts
                    )
                    held_raw_events.append(encoded_ev)
                    held_bytes += len(encoded_ev)

                    if ev_kind == "content" and ev_text:
                        visible_buf.append(ev_text)
                        visible_len += len(ev_text)

                    now_m = time.monotonic()
                    if (now_m - last_heartbeat) >= self.cfg.heartbeat_interval_s:
                        await sresp.write(b": keepalive\n\n")
                        last_heartbeat = now_m

                    if held_bytes >= self.cfg.max_buffer_bytes:
                        decided_pass = True
                        decision_reason = "buffer_cap_flush"
                        for rem_ev in raw_events[idx + 1 :]:
                            held_raw_events.append(
                                _rewrite_sse_event(protocol, rem_ev, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                            )
                        break

                    if not ctx["has_json_constraint"] and visible_len > 0:
                        joined_vis = "".join(visible_buf)
                        stripped_vis = joined_vis.lstrip()
                        if stripped_vis.startswith(("```", "<<<<<<<")):
                            decided_pass = True
                            decision_reason = "fast_code_fence"
                            for rem_ev in raw_events[idx + 1 :]:
                                held_raw_events.append(
                                    _rewrite_sse_event(protocol, rem_ev, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                                )
                            break
                        if visible_len >= self.cfg.gate_window_chars or (visible_len >= 96 and count_sentences(joined_vis) >= 2):
                            esc, rsn = await self.evaluate_opening(joined_vis, ctx, req.headers, mstate)
                            if esc and mode == "shadow":
                                self.metrics.auto_shadow_hits_total += 1
                                esc, rsn = False, f"shadow:{rsn}"
                            if esc:
                                should_escalate = True
                                decision_reason = rsn
                            else:
                                decided_pass = True
                                decision_reason = rsn
                                for rem_ev in raw_events[idx + 1 :]:
                                    held_raw_events.append(
                                        _rewrite_sse_event(protocol, rem_ev, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                                    )
                            break

                    if ev_finish is not None:
                        joined_vis = "".join(visible_buf)
                        if not joined_vis.strip():
                            decided_pass = True
                            decision_reason = f"empty_content_finish:{ev_finish}"
                        else:
                            esc, rsn = await self.evaluate_opening(joined_vis, ctx, req.headers, mstate)
                            if esc and mode == "shadow":
                                self.metrics.auto_shadow_hits_total += 1
                                esc, rsn = False, f"shadow:{rsn}"
                            if esc:
                                should_escalate = True
                                decision_reason = rsn
                            else:
                                decided_pass = True
                                decision_reason = rsn
                        if decided_pass:
                            # CRITICAL FIX (Unanimous 4/4): preserve usage + [DONE] trailing events in the same chunk!
                            for rem_ev in raw_events[idx + 1 :]:
                                held_raw_events.append(
                                    _rewrite_sse_event(protocol, rem_ev, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                                )
                        break

            if not decided_pass and not should_escalate:
                joined_vis = "".join(visible_buf)
                if joined_vis.strip():
                    esc, rsn = await self.evaluate_opening(joined_vis, ctx, req.headers, mstate)
                    if esc and mode == "shadow":
                        self.metrics.auto_shadow_hits_total += 1
                        esc, rsn = False, f"shadow:{rsn}"
                    should_escalate = esc
                    decision_reason = rsn
                else:
                    decision_reason = "no_visible_content"

            # --- PATH A: PASS 0.0 ---
            if not should_escalate:
                self.metrics.auto_pass_0_total += 1
                if mode == "auto":
                    self._record_outcome(False)
                    if regen_enabled:
                        self.sticky.check_and_mark_regen(ctx["prompt_hash"], record=True)

                saw_done = False
                for raw_ev in held_raw_events:
                    await sresp.write(raw_ev)
                    if _inspect_sse_event(protocol, raw_ev.decode("utf-8", errors="replace"))[0] == "done":
                        saw_done = True

                if not saw_done:
                    try:
                        while not saw_done:
                            tail_chunk = await asyncio.wait_for(resp0.content.readany(), timeout=self.cfg.first_event_timeout_s)
                            if not tail_chunk:
                                break
                            evs = framer0.feed(decoder0.decode(tail_chunk, final=False), eof=False)
                            for ev_s in evs:
                                await sresp.write(
                                    _rewrite_sse_event(protocol, ev_s, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                                )
                                if _inspect_sse_event(protocol, ev_s)[0] == "done":
                                    saw_done = True
                                    break
                            if not saw_done and framer0.pending_bytes() > self.cfg.max_buffer_bytes:
                                await sresp.write(_make_sse_error_event(protocol, "Upstream SSE event exceeded max_buffer_bytes"))
                                await sresp.write_eof()
                                return sresp
                    except asyncio.TimeoutError:
                        self.metrics.upstream_errors_total += 1
                        await sresp.write(_make_sse_error_event(protocol, "Upstream stream timed out"))
                        await sresp.write_eof()
                        return sresp
                    for ev_tail in framer0.feed(decoder0.decode(b"", final=True), eof=True):
                        await sresp.write(
                            _rewrite_sse_event(protocol, ev_tail, client_model_label, "warmind-auto:0.0", override_id, override_ts)
                        )

                await self._write_audit(protocol, True, self.cfg.stock_scale, "pass", decision_reason, t0)
                await sresp.write_eof()
                return sresp

            # --- PATH B: ESCALATE 0.0 -> 1.0 ---
            # Close resp0 FIRST so Flare `generation.cancel()` frees the GPU slot before 1.0 enters!
            self.metrics.discarded_0_frames_total += len(held_raw_events)
            resp0.close()
            await asyncio.sleep(0.005)

            payload1 = self.prepare_outbound_body(
                body, target_upstream_model, self.cfg.warmind_scale, mstate.has_duo_parameter
            )
            s1_timeout = ClientTimeout(
                total=None,
                connect=10.0,
                sock_connect=10.0,
                sock_read=self.cfg.first_event_timeout_s,
            )
            try:
                resp1 = await asyncio.wait_for(
                    self.session.post(
                        f"{self.cfg.upstream_url}{path}",
                        data=payload1,
                        headers=self.forward_headers(req.headers),
                        timeout=s1_timeout,
                    ),
                    timeout=self.cfg.first_event_timeout_s,
                )
            except asyncio.TimeoutError:
                self.metrics.upstream_errors_total += 1
                await sresp.write(_make_sse_error_event(protocol, "Escalation upstream timed out before stream headers"))
                await sresp.write_eof()
                return sresp
            except Exception as exc:
                self.metrics.upstream_errors_total += 1
                LOG.warning("1.0 stream post raised %s; emitting protocol SSE error", exc)
                await sresp.write(_make_sse_error_event(protocol, f"Escalation upstream connection error: {exc}"))
                await sresp.write_eof()
                return sresp

            if resp1.status != 200:
                self.metrics.upstream_errors_total += 1
                try:
                    err_raw = await asyncio.wait_for(resp1.read(), timeout=min(5.0, self.cfg.first_event_timeout_s))
                    err_txt = err_raw.decode("utf-8", errors="replace")[:300]
                except Exception:
                    err_txt = "upstream error body read timed out"
                LOG.warning("1.0 stream returned HTTP %s (%s); emitting protocol SSE error", resp1.status, err_txt)
                await sresp.write(
                    _make_sse_error_event(protocol, f"Escalation upstream HTTP {resp1.status}: {err_txt}")
                )
                await sresp.write_eof()
                return sresp

            self.metrics.auto_escalated_1_total += 1
            self._record_outcome(True)

            if live_reasoning:
                if not sent_chat_role:
                    await sresp.write(
                        _make_chat_chunk(stream_id, created_ts, client_model_label, {"role": "assistant", "content": ""}, None, "warmind-auto:1.0-escalated")
                    )
                    sent_chat_role = True
                await sresp.write(
                    _make_chat_chunk(
                        stream_id,
                        created_ts,
                        client_model_label,
                        {"reasoning_content": ESCALATION_MARKER},
                        None,
                        "warmind-auto:1.0-escalated",
                    )
                )

            decoder1 = codecs.getincrementaldecoder("utf-8")(errors="replace")
            collected_text1: list[str] = []
            collected_text1_len = 0
            collected_tids1: list[str] = []
            framer1 = SSEFramer()
            saw_done1 = False
            try:
                while not saw_done1:
                    chunk1 = await asyncio.wait_for(resp1.content.readany(), timeout=self.cfg.first_event_timeout_s)
                    if not chunk1:
                        break
                    evs1 = framer1.feed(decoder1.decode(chunk1, final=False), eof=False)
                    for ev1 in evs1:
                        ev_kind1, _, _, _ = _inspect_sse_event(protocol, ev1)
                        if live_reasoning and ev_kind1 == "chat_role_start":
                            continue
                        if sticky_enabled and collected_text1_len < 4096:
                            _tap_single_sse_event(protocol, ev1, collected_text1, collected_tids1)
                            collected_text1_len = sum(len(x) for x in collected_text1)
                        elif sticky_enabled:
                            _tap_single_sse_event(protocol, ev1, None, collected_tids1)
                        await sresp.write(
                            _rewrite_sse_event(
                                protocol,
                                ev1,
                                client_model_label,
                                f"warmind-auto:1.0-escalated:{decision_reason}",
                                override_id,
                                override_ts,
                            )
                        )
                        if ev_kind1 == "done":
                            saw_done1 = True
                            break
                    if not saw_done1 and framer1.pending_bytes() > self.cfg.max_buffer_bytes:
                        await sresp.write(_make_sse_error_event(protocol, "Upstream SSE event exceeded max_buffer_bytes"))
                        await sresp.write_eof()
                        return sresp
            except asyncio.TimeoutError:
                self.metrics.upstream_errors_total += 1
                await sresp.write(_make_sse_error_event(protocol, "Escalation upstream stream timed out"))
                await sresp.write_eof()
                return sresp
            for ev1_tail in framer1.feed(decoder1.decode(b"", final=True), eof=True):
                if sticky_enabled:
                    _tap_single_sse_event(protocol, ev1_tail, collected_text1 if collected_text1_len < 4096 else None, collected_tids1)
                await sresp.write(
                    _rewrite_sse_event(
                        protocol,
                        ev1_tail,
                        client_model_label,
                        f"warmind-auto:1.0-escalated:{decision_reason}",
                        override_id,
                        override_ts,
                    )
                )

            if sticky_enabled:
                self.sticky.record_reply(
                    "".join(collected_text1),
                    collected_tids1,
                    lease_remaining=streak_k,
                    streak_k=streak_k,
                    caller_hash=ctx["caller_hash"],
                    prior_keys_to_sync=matched_prior_keys,
                )

            await self._write_audit(protocol, True, self.cfg.warmind_scale, "escalated", decision_reason, t0)
            await sresp.write_eof()
            return sresp
        finally:
            if read_task is not None and not read_task.done():
                read_task.cancel()
            resp0.close()
            if resp1 is not None:
                resp1.close()


# ---------------- SSE & Envelope Helpers ----------------


def _card_core_parameters(card: dict[str, Any]) -> list[Any]:
    """Flare cards nest `core_parameters` under `flare`; oMLX WARMIND DUO cards carry it at the top level."""
    params = card.get("core_parameters")
    if not isinstance(params, list):
        params = (card.get("flare") or {}).get("core_parameters")
    return params if isinstance(params, list) else []


def _append_line_sync(path: str, line: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)


class SSEFramer:
    """WHATWG §9.2.5 streaming SSE framer supporting LF, CRLF, and CR line endings with immediate CR dispatch."""

    def __init__(self) -> None:
        self._buf: str = ""
        self._skip_lf: bool = False

    def feed(self, text: str, eof: bool = False) -> list[str]:
        if text:
            if self._skip_lf:
                self._skip_lf = False
                if text.startswith("\n"):
                    text = text[1:]
            if text:
                self._skip_lf = text.endswith("\r")
                self._buf += text.replace("\r\n", "\n").replace("\r", "\n")
        elif eof:
            self._skip_lf = False
        if not self._buf:
            return []
        parts = self._buf.split("\n\n")
        if len(parts) == 1:
            if eof:
                self._buf = ""
            return []
        complete = [p + "\n\n" for p in parts[:-1] if p != ""]
        self._buf = "" if eof else parts[-1]
        return complete

    def pending_bytes(self) -> int:
        return len(self._buf.encode("utf-8"))


def _parse_sse_data(ev_str: str) -> tuple[str | None, Any]:
    event_name: str | None = None
    data_lines: list[str] = []
    for ln in ev_str.splitlines():
        if ln.startswith("event:"):
            event_name = ln[6:].strip()
        elif ln.startswith("data:"):
            data_lines.append(ln[5:].lstrip(" "))
    if not data_lines:
        return event_name, None
    joined = "\n".join(data_lines).strip()
    if joined == "[DONE]":
        return event_name, "[DONE]"
    try:
        return event_name, json.loads(joined)
    except Exception:
        return event_name, None


def _inspect_sse_event(protocol: str, ev_str: str) -> tuple[str, str, bool, str | None]:
    """Return `(kind, text, has_tool, finish_reason)` for one SSE event."""
    ev_name, doc = _parse_sse_data(ev_str)
    if doc == "[DONE]" or not isinstance(doc, dict):
        return ("done" if doc == "[DONE]" else "other"), "", False, ("done" if doc == "[DONE]" else None)

    if protocol == "chat":
        choices = doc.get("choices")
        if not isinstance(choices, list) or not choices:
            return "usage_or_meta", "", False, None
        c0 = choices[0] if isinstance(choices[0], dict) else {}
        delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
        finish = c0.get("finish_reason")
        finish_s = str(finish) if isinstance(finish, str) else None
        if delta.get("tool_calls"):
            return "tool", "", True, finish_s
        rc = delta.get("reasoning_content")
        ct = delta.get("content")
        has_rc = isinstance(rc, str) and len(rc) > 0
        has_ct = isinstance(ct, str) and len(ct) > 0
        # If both reasoning_content and content are present on the same frame, treat as content so content isn't dropped
        if has_ct:
            return "content", ct, False, finish_s
        if has_rc and finish_s is None:
            return "reasoning", rc, False, None
        if (
            delta.get("role") == "assistant"
            and (ct in ("", None))
            and not has_rc
            and finish_s is None
            and not c0.get("logprobs")
        ):
            return "chat_role_start", "", False, None
        return "other", "", False, finish_s

    if protocol == "messages":
        etype = ev_name or str(doc.get("type") or "")
        if etype == "content_block_start":
            cb = doc.get("content_block") or {}
            if isinstance(cb, dict) and cb.get("type") == "tool_use":
                return "tool", "", True, None
        elif etype == "content_block_delta":
            delta = doc.get("delta") or {}
            if isinstance(delta, dict):
                dtype = delta.get("type")
                if dtype == "thinking_delta":
                    return "reasoning", str(delta.get("thinking") or ""), False, None
                if dtype == "text_delta":
                    return "content", str(delta.get("text") or ""), False, None
                if dtype == "input_json_delta":
                    return "tool", "", True, None
        elif etype == "message_delta":
            sr = (doc.get("delta") or {}).get("stop_reason")
            if isinstance(sr, str):
                return "other", "", False, sr
        elif etype == "message_stop":
            return "done", "", False, "stop"
        return "other", "", False, None

    if protocol == "responses":
        etype = ev_name or str(doc.get("type") or "")
        if etype == "response.output_item.added":
            item = doc.get("item") or {}
            if isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call"):
                return "tool", "", True, None
        elif etype == "response.reasoning_text.delta":
            return "reasoning", str(doc.get("delta") or ""), False, None
        elif etype == "response.output_text.delta":
            return "content", str(doc.get("delta") or ""), False, None
        elif etype == "response.function_call_arguments.delta":
            return "tool", "", True, None
        elif etype in ("response.completed", "response.incomplete"):
            status = str(((doc.get("response") or {}).get("status")) or etype)
            return "done", "", False, status
        return "other", "", False, None

    return "other", "", False, None


def _make_chat_chunk(
    stream_id: str,
    created: int,
    model_label: str,
    delta: dict[str, Any],
    finish: str | None,
    fingerprint: str,
) -> bytes:
    obj = {
        "id": stream_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_label,
        "system_fingerprint": fingerprint,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")


def _make_sse_error_event(protocol: str, message: str) -> bytes:
    if protocol == "messages":
        err = {"type": "error", "error": {"type": "api_error", "message": message}}
        return f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    if protocol == "responses":
        err = {"type": "error", "code": "server_error", "message": message}
        return f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
    err = {"error": {"message": message, "type": "server_error"}}
    return f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")


def _rewrite_sse_event(
    protocol: str,
    ev_str: str,
    model_label: str,
    fingerprint: str,
    override_id: str | None = None,
    override_created: int | None = None,
) -> bytes:
    ev_name, doc = _parse_sse_data(ev_str)
    if doc == "[DONE]" or not isinstance(doc, dict):
        return ev_str.encode("utf-8")
    if protocol == "chat":
        doc["model"] = model_label
        doc["system_fingerprint"] = fingerprint
        if override_id is not None:
            doc["id"] = override_id
        if override_created is not None:
            doc["created"] = override_created
        return f"data: {json.dumps(doc, ensure_ascii=False)}\n\n".encode("utf-8")
    if protocol == "messages" and isinstance(doc.get("message"), dict):
        doc["message"]["model"] = model_label
        prefix = f"event: {ev_name}\n" if ev_name else ""
        return f"{prefix}data: {json.dumps(doc, ensure_ascii=False)}\n\n".encode("utf-8")
    if protocol == "responses" and isinstance(doc.get("response"), dict):
        doc["response"]["model"] = model_label
        prefix = f"event: {ev_name}\n" if ev_name else ""
        return f"{prefix}data: {json.dumps(doc, ensure_ascii=False)}\n\n".encode("utf-8")
    return ev_str.encode("utf-8")


def _extract_nonstream_reply_artifacts(path: str, raw: bytes) -> tuple[str, list[str]]:
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception:
        return "", []
    if not isinstance(doc, dict):
        return "", []

    tool_ids: list[str] = []
    texts: list[str] = []
    if path == "/v1/chat/completions":
        c0 = ((doc.get("choices") or [{}])[0]) if isinstance(doc.get("choices"), list) and doc.get("choices") else {}
        msg = c0.get("message") or {}
        if isinstance(msg.get("content"), str):
            texts.append(msg["content"])
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                tool_ids.append(tc["id"])
    elif path == "/v1/messages":
        for block in doc.get("content") or []:
            if isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    texts.append(block["text"])
                elif block.get("type") == "tool_use" and isinstance(block.get("id"), str):
                    tool_ids.append(block["id"])
    elif path == "/v1/responses":
        for item in doc.get("output") or []:
            if isinstance(item, dict):
                if item.get("type") == "message":
                    texts.append(_extract_text_parts(item.get("content")))
                elif item.get("type") in ("function_call", "custom_tool_call") and isinstance(item.get("call_id"), str):
                    tool_ids.append(item["call_id"])
    return "\n".join(texts), tool_ids


def _stamp_nonstream_metadata(path: str, raw: bytes, model_label: str, fingerprint: str) -> bytes:
    try:
        doc = json.loads(raw.decode("utf-8"))
        if isinstance(doc, dict):
            doc["model"] = model_label
            if path == "/v1/chat/completions":
                doc["system_fingerprint"] = fingerprint
            return json.dumps(doc, ensure_ascii=False).encode("utf-8")
    except Exception:
        pass
    return raw


def _tap_single_sse_event(protocol: str, ev_str: str, texts: list[str] | None, tool_ids: list[str]) -> None:
    ev_name, doc = _parse_sse_data(ev_str)
    if not isinstance(doc, dict):
        return
    if protocol == "chat":
        c0 = ((doc.get("choices") or [{}])[0]) if isinstance(doc.get("choices"), list) and doc.get("choices") else {}
        delta = c0.get("delta") or {}
        if texts is not None and isinstance(delta.get("content"), str) and delta["content"]:
            texts.append(delta["content"])
        for tc in delta.get("tool_calls") or []:
            if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                tool_ids.append(tc["id"])
    elif protocol == "messages":
        etype = ev_name or str(doc.get("type") or "")
        if etype == "content_block_start":
            cb = doc.get("content_block") or {}
            if isinstance(cb, dict) and cb.get("type") == "tool_use" and isinstance(cb, dict) and isinstance(cb.get("id"), str):
                tool_ids.append(cb["id"])
            elif texts is not None and isinstance(cb, dict) and cb.get("type") == "text" and texts:
                texts.append("\n")
        elif texts is not None and etype == "content_block_delta":
            d = doc.get("delta") or {}
            if isinstance(d, dict) and d.get("type") == "text_delta" and isinstance(d.get("text"), str):
                texts.append(d["text"])
    elif protocol == "responses":
        etype = ev_name or str(doc.get("type") or "")
        if texts is not None and etype == "response.output_text.delta" and isinstance(doc.get("delta"), str):
            texts.append(doc["delta"])
        elif etype == "response.output_item.added":
            item = doc.get("item") or {}
            if isinstance(item, dict) and item.get("type") in ("function_call", "custom_tool_call") and isinstance(item.get("call_id"), str):
                tool_ids.append(item["call_id"])


def create_app(cfg: GatewayConfig) -> tuple[web.Application, WarmindGateway]:
    gw = WarmindGateway(cfg)
    app = web.Application(client_max_size=64 * 1024 * 1024)

    async def on_startup(_app: web.Application) -> None:
        await gw.start()

    async def on_cleanup(_app: web.Application) -> None:
        await gw.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    app.router.add_get("/health", gw.handle_health)
    app.router.add_get("/metrics", gw.handle_metrics)
    app.router.add_get("/v1/models", gw.handle_models)
    app.router.add_get("/v1/models/{model:.+}", gw.handle_models)
    app.router.add_post("/v1/messages/count_tokens", gw.handle_count_tokens)
    app.router.add_post("/v1/chat/completions", gw.handle_generation)
    app.router.add_post("/v1/messages", gw.handle_generation)
    app.router.add_post("/v1/responses", gw.handle_generation)
    app.router.add_post("/v1/completions", gw.handle_generation)
    return app, gw


def normalize_upstream_url(url: str) -> str:
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _install_shutdown_handlers(loop: asyncio.AbstractEventLoop, stop_event: asyncio.Event) -> None:
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass


async def _run_server(cfg: GatewayConfig) -> None:
    app, _ = create_app(cfg)
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await runner.setup()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    _install_shutdown_handlers(loop, stop_event)
    site = web.TCPSite(runner, host=cfg.host, port=cfg.port)
    await site.start()
    LOG.info(
        "warmind-auto gateway listening on http://%s:%d -> upstream %s",
        cfg.host,
        cfg.port,
        cfg.upstream_url,
    )
    try:
        await stop_event.wait()
    finally:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.remove_signal_handler(sig)
            except (NotImplementedError, RuntimeError):
                pass
        await runner.cleanup()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Universal Adaptive Multi-Scale Gateway (warmind-auto) for Flare DUO")
    p.add_argument("--host", default=os.environ.get("WARMIND_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("WARMIND_PORT", "4000")))
    p.add_argument(
        "--upstream-url",
        default=os.environ.get("FLARE_UPSTREAM_URL", "http://127.0.0.1:8000"),
    )
    p.add_argument(
        "--upstream-model",
        default=os.environ.get("WARMIND_UPSTREAM_MODEL") or None,
        help="Upstream /v1/models id to serve (default: first card advertising the parameter)",
    )
    p.add_argument(
        "--upstream-api-key-file",
        default=os.environ.get("WARMIND_UPSTREAM_API_KEY_FILE") or None,
        help="File holding the upstream API key, sent only on the /v1/models probe (oMLX with --api-key)",
    )
    p.add_argument("--parameter-name", default=os.environ.get("WARMIND_PARAMETER_NAME", "steering_scale"))
    p.add_argument("--stock-scale", type=float, default=float(os.environ.get("WARMIND_STOCK_SCALE", "0.0")))
    p.add_argument("--warmind-scale", type=float, default=float(os.environ.get("WARMIND_STEER_SCALE", "1.0")))
    p.add_argument("--gate-window-chars", type=int, default=int(os.environ.get("WARMIND_GATE_CHARS", "380")))
    p.add_argument("--heartbeat-interval", type=float, default=float(os.environ.get("WARMIND_HEARTBEAT_S", "2.0")))
    p.add_argument("--first-event-timeout", type=float, default=float(os.environ.get("WARMIND_FIRST_EVENT_TIMEOUT_S", "180.0")))
    p.add_argument("--no-judge", action="store_true", help="Disable Stage-2 1-label GPU judge")
    p.add_argument("--judge-timeout", type=float, default=float(os.environ.get("WARMIND_JUDGE_TIMEOUT_S", "5.0")))
    p.add_argument("--sticky-user-turns", type=int, default=int(os.environ.get("WARMIND_STICKY_TURNS", "2")))
    p.add_argument(
        "--regen-window", type=float, default=GatewayConfig.regen_window_s,
        help="Repeat-prompt escalation window in seconds (default: %(default)s; 0 or less disables it even with X-Warmind-Regen: on)",
    )
    p.add_argument(
        "--chat-reasoning-mode",
        choices=("live", "buffer"),
        default=os.environ.get("WARMIND_CHAT_REASONING", "live"),
    )
    p.add_argument(
        "--default-auto",
        action="store_true",
        default=os.environ.get("WARMIND_DEFAULT_AUTO", "").strip().lower() in ("1", "true", "yes"),
        help="Route non-alias model IDs without explicit core_parameters through warmind-auto",
    )
    p.add_argument("--audit-log", default=os.environ.get("WARMIND_AUDIT_LOG"))
    return p


def build_gateway_config(args: argparse.Namespace) -> GatewayConfig:
    return GatewayConfig(
        host=args.host,
        port=args.port,
        upstream_url=normalize_upstream_url(args.upstream_url),
        parameter_name=args.parameter_name,
        stock_scale=args.stock_scale,
        warmind_scale=args.warmind_scale,
        gate_window_chars=args.gate_window_chars,
        heartbeat_interval_s=args.heartbeat_interval,
        first_event_timeout_s=args.first_event_timeout,
        judge_enabled=not args.no_judge,
        judge_timeout_s=args.judge_timeout,
        sticky_user_turns=args.sticky_user_turns,
        regen_window_s=args.regen_window,
        default_chat_reasoning_mode=args.chat_reasoning_mode,
        default_auto=args.default_auto,
        upstream_model=args.upstream_model,
        upstream_api_key=Path(args.upstream_api_key_file).expanduser().read_text().strip() if args.upstream_api_key_file else None,
        audit_log_path=args.audit_log,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args()
    cfg = build_gateway_config(args)
    asyncio.run(_run_server(cfg))


if __name__ == "__main__":
    main()
