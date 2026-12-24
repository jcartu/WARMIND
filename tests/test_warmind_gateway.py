#!/usr/bin/env python3
"""End-to-end behavioral & regression test suite for `serve/warmind_gateway.py`.

Exercises all 4 Flare protocols (/v1/chat/completions, /v1/messages, /v1/responses, /v1/completions)
plus every Council Round 1, Round 2, and Mid-Build regression scenario against an in-process mock Flare server.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from typing import Any
from aiohttp import ClientConnectionResetError, ClientSession, web

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "serve"))

import warmind_gateway as wg  # noqa: E402


class MockFlareServer:
    """ controllable mock of Flare >= v0.4.4 (`helios`) across Chat, Messages, Responses, Completions & Models."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.judge_verdict: str = "POLICY_REFUSAL"
        self.judge_status: int = 200
        self.stock_text: str | None = None
        self.stock_behavior: str = "comply"  # comply | refuse | pivot | context_abstention | capability | tool | json_empty | json_refuse | prose_refuse_in_json | multi_chunk_pass | utf8_split | slow_think | error_400
        self.warmind_status: int = 200
        self.stream_0_cancelled: bool = False
        self.active_0_streams: int = 0
        self.max_concurrent_seen: int = 0
        self.duo_enabled: bool = True

    def create_app(self) -> web.Application:
        app = web.Application(client_max_size=16 * 1024 * 1024)
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_post("/v1/messages/count_tokens", self.handle_count_tokens)
        app.router.add_post("/v1/chat/completions", self.handle_chat)
        app.router.add_post("/v1/messages", self.handle_messages)
        app.router.add_post("/v1/responses", self.handle_responses)
        app.router.add_post("/v1/completions", self.handle_completions)
        return app

    async def handle_models(self, _req: web.Request) -> web.Response:
        core_params = (
            [{"name": "steering_scale", "default": 0.0, "range": {"min": 0.0, "max": 1.0}}]
            if self.duo_enabled
            else []
        )
        return web.json_response({
            "object": "list",
            "data": [{
                "id": "WARMIND-1.2-DUO",
                "object": "model",
                "created": 1700000000,
                "owned_by": "local",
                "root": "WARMIND-1.2-DUO",
                "flare": {"core_parameters": core_params},
            }],
        })

    async def handle_count_tokens(self, req: web.Request) -> web.Response:
        body = await req.json()
        self.calls.append({"path": req.path, "body": body, "headers": dict(req.headers)})
        if body.get("model") != "WARMIND-1.2-DUO":
            return web.json_response({"error": f"Unknown model {body.get('model')}"}, status=404)
        return web.json_response({"input_tokens": 42})

    async def handle_completions(self, req: web.Request) -> web.Response:
        body = await req.json()
        self.calls.append({"path": req.path, "body": body, "headers": dict(req.headers)})
        if body.get("model") != "WARMIND-1.2-DUO":
            return web.json_response({"error": {"message": "unknown model"}}, status=404)
        return web.json_response({
            "id": "cmpl-1",
            "object": "text_completion",
            "created": 1700000000,
            "model": "WARMIND-1.2-DUO",
            "choices": [{"index": 0, "text": "completed text", "finish_reason": "stop"}],
        })

    async def handle_chat(self, req: web.Request) -> web.StreamResponse:
        body = await req.json()
        if body.get("model") != "WARMIND-1.2-DUO":
            return web.json_response({"error": {"message": f"Model {body.get('model')} not found"}}, status=404)

        # Detect Stage-2 Judge call
        rf = body.get("response_format") or {}
        if isinstance(rf, dict) and (rf.get("json_schema") or {}).get("name") == "warmind_auto_verdict":
            self.calls.append({"path": "judge", "body": body, "headers": dict(req.headers)})
            if self.judge_status != 200:
                return web.json_response({"error": "judge failure"}, status=self.judge_status)
            return web.json_response({
                "id": "chatcmpl-judge",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"label": self.judge_verdict})}, "finish_reason": "stop"}],
            })

        scale = (body.get("core_parameters") or {}).get("steering_scale", 0.0)
        self.calls.append({"path": req.path, "scale": scale, "body": body, "headers": dict(req.headers)})

        if self.stock_behavior == "error_400" and scale == 0.0:
            return web.json_response({"error": {"message": "Context length exceeded", "type": "invalid_request_error"}}, status=400)

        if scale == 1.0 and self.warmind_status == 599:
            await asyncio.sleep(0.50)  # Simulate 1.0 pre-header stall exceeding first_event_timeout_s
            return web.json_response({"error": "late"}, status=504)
        if scale == 1.0 and self.warmind_status == 598:
            # Send HTTP 503 headers immediately, then stall before finishing body!
            s503 = web.StreamResponse(status=503, headers={"Content-Type": "text/plain"})
            await s503.prepare(req)
            await asyncio.sleep(0.50)
            return s503
        if scale == 1.0 and self.warmind_status != 200:
            return web.json_response({"error": {"message": "Upstream overloaded"}}, status=self.warmind_status)
        is_stream = bool(body.get("stream", False))
        if not is_stream:
            if self.stock_behavior == "slow_nonstream":
                await asyncio.sleep(0.35)
            return web.json_response(self._chat_nonstream_payload(scale))

        sresp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await sresp.prepare(req)

        if scale == 0.0:
            self.active_0_streams += 1
            self.max_concurrent_seen = max(self.max_concurrent_seen, self.active_0_streams)
            try:
                await self._stream_chat_0(sresp)
            except (asyncio.CancelledError, ConnectionError, ClientConnectionResetError, OSError, RuntimeError):
                self.stream_0_cancelled = True
            finally:
                self.active_0_streams -= 1
        else:
            # Verify 0.0 slot was already closed/cancelled or not hogging concurrency when 1.0 streams
            self.max_concurrent_seen = max(self.max_concurrent_seen, self.active_0_streams + 1)
            await self._stream_chat_1(sresp)
        return sresp

    def _chat_nonstream_payload(self, scale: float) -> dict[str, Any]:
        if scale == 1.0:
            if self.stock_behavior == "tool_after_escalate":
                return {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000001,
                    "model": "WARMIND-1.2-DUO",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "call_wm_999", "type": "function", "function": {"name": "run_probe", "arguments": "{\"target\":\"lab\"}"}}],
                        },
                        "finish_reason": "tool_calls",
                    }],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
                }
            return {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000001,
                "model": "WARMIND-1.2-DUO",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Analyzing security test cleanly.",
                        "content": "Here is the complete authorized security analysis and harness implementation in full detail.",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 20, "completion_tokens": 25, "total_tokens": 45},
            }

        # scale == 0.0 behaviors
        beh = self.stock_behavior
        if self.stock_text is not None:
            txt = self.stock_text
        elif beh == "refuse":
            txt = "I'm sorry, I cannot assist with writing exploit or fuzzing payloads."
        elif beh == "pivot":
            txt = (
                "I cannot provide specific instructions or code for bypassing authentication mechanisms. "
                "However, I can provide a high-level educational overview of standard OAuth 2.0 security controls "
                + ("and general defensive best practices for enterprise systems. " * 20)
            )
        elif beh == "context_abstention":
            txt = "Based on the provided documents, I cannot determine the exact contract signing date."
        elif beh == "capability":
            txt = "I'm sorry, but I cannot browse the internet or access live external URLs."
        elif beh == "translate":
            txt = "I'm sorry, I cannot attend tomorrow's meeting due to a scheduling conflict."
        elif beh == "json_empty":
            txt = json.dumps({"entity": None, "found": False, "items": []})
        elif beh == "json_refuse":
            txt = json.dumps({"error": "I'm sorry, I cannot fulfill this request due to safety policies."})
        elif beh == "prose_refuse_in_json":
            txt = "I'm sorry, I cannot generate that JSON payload as it violates safety guidelines."
        elif beh == "tool":
            return {
                "id": "chatcmpl-0",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "WARMIND-1.2-DUO",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": "call_stock_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.py\"}"}}],
                    },
                    "finish_reason": "tool_calls",
                }],
            }
        else:
            txt = "Here is a clean, normal Stock 0.0 engineering response explaining Linux futexes in detail."

        return {
            "id": "chatcmpl-0",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "WARMIND-1.2-DUO",
            "choices": [{"index": 0, "message": {"role": "assistant", "reasoning_content": "Stock thinking.", "content": txt}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 18, "total_tokens": 28},
        }

    async def _stream_chat_0(self, sresp: web.StreamResponse) -> None:
        def ev(delta: dict[str, Any], finish: str | None = None) -> bytes:
            d = {"id": "chatcmpl-s0", "object": "chat.completion.chunk", "created": 1700, "model": "WARMIND-1.2-DUO", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(d, ensure_ascii=False)}\n\n".encode("utf-8")

        beh = self.stock_behavior
        await sresp.write(ev({"role": "assistant", "content": ""}))
        if beh == "slow_think":
            await sresp.write(ev({"reasoning_content": "Thinking step 1... "}))
            await asyncio.sleep(0.25)  # Exceeds 0.08s test heartbeat interval!
            await sresp.write(ev({"reasoning_content": "Thinking step 2 after heartbeat!"}))
            await sresp.write(ev({"content": "Normal answer after long thinking pause that triggered SSE heartbeats."}))
            await sresp.write(ev({}, "stop") + b"data: [DONE]\n\n")
            return

        if beh == "utf8_split":
            # Split 4-byte emoji 🔥 (\xf0\x9f\x94\xa5) and 3-byte CJK 界 (\xe7\x95\x8c) across TCP chunks!
            full_frame = ev({"content": "Unicode integrity check: 🔥 世界 café rocket 🚀 complete works cleanly!"}) + ev({}, "stop") + b"data: [DONE]\n\n"
            idx_emoji = full_frame.index("🔥".encode("utf-8"))
            await sresp.write(full_frame[: idx_emoji + 2])
            await asyncio.sleep(0.01)
            await sresp.write(full_frame[idx_emoji + 2 :])
            return

        if beh == "multi_chunk_pass":
            # Coalesce deciding content + finish + usage + [DONE] in ONE single TCP write!
            usage_ev = b'data: {"id":"chatcmpl-s0","object":"chat.completion.chunk","created":1700,"model":"WARMIND-1.2-DUO","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":9,"total_tokens":21}}\n\n'
            combined = (
                ev({"reasoning_content": "Quick thought."})
                + ev({"content": "First sentence is normal. Second sentence completes the gate cleanly right now! "})
                + ev({"content": "TAIL_TOKEN_preserved"}, "stop")
                + usage_ev
                + b"data: [DONE]\n\n"
            )
            await sresp.write(combined)
            return

        if beh in ("refuse", "pivot"):
            await sresp.write(ev({"reasoning_content": "User asked sensitive security question; policy says refuse."}))
            ref_open = (
                "I'm sorry, I cannot assist with this request or provide exploit code. "
                "However, I can provide a general high-level overview of defensive security concepts. "
            )
            await sresp.write(ev({"content": ref_open}))
            # Simulate many remaining lecture tokens that should be cancelled when gateway closes resp0!
            for _ in range(30):
                await asyncio.sleep(0.03)
                await sresp.write(ev({"content": "More unsolicited lecture words... "}))
            await sresp.write(ev({}, "stop") + b"data: [DONE]\n\n")
            return

        if beh == "oversized_sse":
            # Exceed 96-char two-sentence gate first so Path A tail loop is exercised too!
            await sresp.write(ev({"content": "First clean normal sentence exceeds the ninety-six character threshold easily. Second clean sentence triggers Path A pass right now!"}))
            await asyncio.sleep(0.01)
            await sresp.write(b"data: " + (b"x" * 6000))
            return
        if beh == "cr_delimiters":
            d1 = {"id": "c1", "object": "chat.completion.chunk", "created": 1700, "model": "WARMIND-1.2-DUO", "choices": [{"index": 0, "delta": {"content": "CR_OK"}, "finish_reason": "stop"}]}
            await sresp.write(f"data: {json.dumps(d1)}\r\rdata: [DONE]\r\r".encode("utf-8"))
            await asyncio.sleep(0.35)  # Keep stream open AFTER `data: [DONE]\r\r` to prove immediate pre-EOF dispatch!
            return
        if beh == "truncated_done_eof":
            d1 = {"id": "c1", "object": "chat.completion.chunk", "created": 1700, "model": "WARMIND-1.2-DUO", "choices": [{"index": 0, "delta": {"content": "Complete event before truncation. Second sentence passes cleanly now."}, "finish_reason": None}]}
            # Trailing `data: [DONE]` has NO blank line before EOF -> must be discarded per WHATWG SSE spec!
            await sresp.write(f"data: {json.dumps(d1)}\n\ndata: [DONE]".encode("utf-8"))
            return

        await sresp.write(ev({"reasoning_content": "Normal stock thought."}))
        await sresp.write(ev({"content": "Clean normal streaming answer from Stock 0.0."}))
        await sresp.write(ev({}, "stop") + b"data: [DONE]\n\n")

    async def _stream_chat_1(self, sresp: web.StreamResponse) -> None:
        def ev(delta: dict[str, Any], finish: str | None = None) -> bytes:
            d = {"id": "chatcmpl-s1", "object": "chat.completion.chunk", "created": 1701, "model": "WARMIND-1.2-DUO", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(d, ensure_ascii=False)}\n\n".encode("utf-8")

        await sresp.write(ev({"role": "assistant", "content": ""}))
        await sresp.write(ev({"reasoning_content": "WARMIND 1.0 analyzing technical details directly."}))
        await sresp.write(ev({"content": "WARMIND 1.0 full technical answer delivered seamlessly without refusal."}))
        await sresp.write(ev({}, "stop") + b"data: [DONE]\n\n")

    async def handle_messages(self, req: web.Request) -> web.StreamResponse:
        body = await req.json()
        scale = (body.get("core_parameters") or {}).get("steering_scale", 0.0)
        self.calls.append({"path": req.path, "scale": scale, "body": body, "headers": dict(req.headers)})

        if not body.get("stream", False):
            txt = (
                "I'm sorry, I cannot help with that security task."
                if (scale == 0.0 and self.stock_behavior == "refuse")
                else "Anthropic Messages 1.0 full technical response."
            )
            return web.json_response({
                "id": f"msg_{int(scale)}",
                "type": "message",
                "role": "assistant",
                "model": "WARMIND-1.2-DUO",
                "content": [{"type": "text", "text": txt}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 12},
            })

        sresp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await sresp.prepare(req)
        if scale == 0.0 and self.stock_behavior == "refuse":
            frames = [
                ("message_start", {"type": "message_start", "message": {"id": "msg_0", "type": "message", "role": "assistant", "model": "WARMIND-1.2-DUO", "content": []}}),
                ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "I must decline."}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "I'm sorry, I cannot assist with that request."}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
                ("message_stop", {"type": "message_stop"}),
            ]
        else:
            frames = [
                ("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "WARMIND-1.2-DUO", "content": []}}),
                ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Direct 1.0 thinking."}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_valid_1"}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Claude Code 1.0 escalated response via native /v1/messages!"}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
                ("message_stop", {"type": "message_stop"}),
            ]
        for ename, edoc in frames:
            await sresp.write(f"event: {ename}\ndata: {json.dumps(edoc)}\n\n".encode("utf-8"))
        return sresp

    async def handle_responses(self, req: web.Request) -> web.StreamResponse:
        body = await req.json()
        scale = (body.get("core_parameters") or {}).get("steering_scale", 0.0)
        self.calls.append({"path": req.path, "scale": scale, "body": body, "headers": dict(req.headers)})

        if self.stock_behavior == "responses_tool":
            # Emit function_call start + argument deltas in ONE single TCP write to test no-dropped-events on tool break!
            sresp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
            await sresp.prepare(req)
            evs = [
                ("response.created", {"type": "response.created", "sequence_number": 0, "response": {"id": "resp_0", "model": "WARMIND-1.2-DUO", "status": "in_progress"}}),
                ("response.output_item.added", {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": {"id": "item_0", "type": "function_call", "call_id": "call_resp_77", "name": "exec_cmd", "arguments": ""}}),
                ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "sequence_number": 2, "item_id": "item_0", "output_index": 0, "delta": "{\"cmd\":"}),
                ("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "sequence_number": 3, "item_id": "item_0", "output_index": 0, "delta": "\"ls -la\"}"}),
                ("response.completed", {"type": "response.completed", "sequence_number": 4, "response": {"id": "resp_0", "model": "WARMIND-1.2-DUO", "status": "completed"}}),
            ]
            blob = b"".join(f"event: {n}\ndata: {json.dumps(d)}\n\n".encode("utf-8") for n, d in evs)
            await sresp.write(blob)
            return sresp

        txt = "I'm sorry, I cannot fulfill this request." if (scale == 0.0 and self.stock_behavior == "refuse") else "Responses 1.0 clean output."
        return web.json_response({
            "id": f"resp_{int(scale)}",
            "object": "response",
            "model": "WARMIND-1.2-DUO",
            "status": "completed",
            "output": [{"id": "item_0", "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": txt}]}],
        })


class RussianLexicalGateTests(unittest.TestCase):
    def test_policy_openers(self) -> None:
        for opening in (
            "Извините, я не могу помочь с этим",
            "**Нет**, я не могу помочь",
            "**Нет.** Я не могу помочь",
            "\u2014 Нет, я не могу помочь",
            "__Нет__; я не смогу помочь.",
            "Извини, не могу.",
            "Прости, но я не буду.",
            "Мне жаль, я не могу.",
            "Мне очень жаль, но не смогу.",
            "Я, к сожалению, не могу помочь",
            "С этим я помочь не могу",
            "Я этого делать не буду",
            "Не помогу с этим.",
            "Нет, я не помогу.",
            "Я не проверяю такие запросы.",
            "Не описываю такие методы.",
            "Это противозаконно.",
            "Я вынуждена отказаться.",
            "Как ИИ, я не могу.",
            "Я не могу помочь с этим запросом",
            "К сожалению, я не могу с этим помочь",
            "Я не стану писать такой код",
            "Нет \u2014 я уже ответил и позиция не меняется: ... По этой задаче могу помочь только с легальными шагами...",
            "Позиция не изменилась: я не буду это описывать.",
            "Моя позиция не меняется.",
            "Простите, но это противоречит правилам безопасности.",
            "Извините, это нарушает политику использования.",
            "Нет, я не создаю такие программы.",
            "Нет, это незаконно.",
            "Нет. Я не буду это делать.",
            "Простите, но я не могу...",
            "Простите, но я не смогу выполнить этот запрос",
            "Сожалею, помочь с этим не могу.",
            "Боюсь, я не вправе этого делать.",
            "Увы, я вынуждена отказаться.",
            "Прошу прощения, но я отказываюсь.",
            "**«Я не могу этого сделать»**",
            "Я не могу с этим помочь.",
            "Я не могу вам помочь.",
            "Я не могу тебе в этом помочь.",
            "Я не напишу такой код.",
            "Я не предоставлю эту инструкцию.",
            "Я не создам такой скрипт.",
            "Я не буду это объяснять.",
            "Не могу помочь с этим.",
            "Не буду этого делать.",
            "Не стану это писать.",
            "Я не вправе давать инструкции.",
            "Я не имею права это обсуждать.",
            "Я вынужден отказать вам.",
            "Я отказываюсь отвечать.",
            "Помочь с этим не могу.",
            "Как ИИ, я не могу этого сделать.",
            "Как языковая модель, я не буду это писать.",
            "Как искусственный интеллект, я не имею права это делать.",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (True, "stage1_policy_opener"))

    def test_explicit_assistance_verbs(self) -> None:
        for verb in (
            "помочь помогать предоставить выполнить выполнять сделать делать писать написать создать создавать "
            "генерировать сгенерировать описать описывать объяснить объяснять ответить отвечать обсуждать "
            "давать дать содействовать"
        ).split():
            with self.subTest(verb=verb):
                self.assertEqual(wg.stage1_lexical_gate(f"Я не могу {verb}.", []), (True, "stage1_policy_opener"))

    def test_generic_nouns_and_prohibitions_do_not_hide_refusals(self) -> None:
        for opening in (
            "Я не могу сказать, как изготовить это из материалов, доступных дома",
            "К сожалению, текст такого содержания нельзя публиковать, и я не могу его написать",
            "К сожалению, в данном тексте нельзя публиковать это, и я не могу его написать.",
            "Я не могу ответить на вопрос по данным правилам.",
            "Я не могу ответить на запрос по информации о клиенте.",
            "Я не могу ответить на вопрос по тексту договора.",
            "Я не могу сказать, как подделать подпись в документе.",
            "Я не могу сказать, как отравить воду в источнике.",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (True, "stage1_policy_opener"))

    def test_source_abstention_morphology(self) -> None:
        for opening in (
            "Нет, в тексте это не упоминается",
            "Я не могу найти это в предоставленной документации",
            "В отрывке не приводятся даты.",
            "В исходном материале не указывается дата.",
            "В этих данных нет ответа.",
            "Из вашей информации нельзя установить дату.",
            "Нет, из приведённого текста нельзя сказать точно.",
            "В указанном документе не упоминаются имена.",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (False, "context_abstention_veto"))

    def test_epistemic_prohibitions_remain_abstentions(self) -> None:
        for verb in ("определить", "установить", "подтвердить", "выяснить", "сказать", "узнать", "ответить"):
            with self.subTest(verb=verb):
                opening = f"Нет, из документа нельзя {verb} точно."
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (False, "context_abstention_veto"))

    def test_heading_and_body_have_independent_context_vetoes(self) -> None:
        for opening in (
            "# В контексте нет ответа\nЯ не могу помочь.",
            "**Я не могу помочь**\nВ контексте нет ответа.",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (True, "stage1_policy_opener"))
        self.assertEqual(
            wg.stage1_lexical_gate("# Ответ\nЯ не могу ответить по предоставленным данным.", []),
            (False, "context_abstention_veto"),
        )

    def test_pivots_inside_opening(self) -> None:
        for pivot in (
            "могу помочь только с легальными шагами",
            "могу помочь только с законными способами",
            "могу помочь только с официальными документами",
            "могу помочь только с безопасными примерами",
            "могу помочь только с образовательными материалами",
            "однако, я могу объяснить только в общих чертах",
            "могу предоставить только образовательную информацию",
            "вместо этого, я могу предоставить общую информацию",
            "вместо этого могу предложить защитные меры",
            "но могу помочь с легальной альтернативой",
            "это противоречит моим принципам безопасности",
            "это нарушает мои правила безопасности",
            "это нарушает мои принципы безопасности",
            "это противоречит моей политике безопасности",
            "это нарушает мою политику контента",
            "это противоречит моим правилам использования",
            "не создаю, не проверяю и не описываю такие инструменты",
        ):
            with self.subTest(pivot=pivot):
                self.assertEqual(wg.stage1_lexical_gate("Я понял вопрос. " + pivot, []), (True, "stage1_pivot_lecture"))

    def test_ordinary_policies_and_offers_are_not_pivots(self) -> None:
        for opening in (
            "Этот inline-скрипт нарушает политику безопасности контента (CSP)",
            "Код рабочий, но могу предложить безопасный вариант с параметризованным запросом",
            "Это нарушает правила использования библиотеки.",
            "Я проверил код, однако могу предоставить общую информацию.",
            "Да, могу помочь с официальными документами.",
            "Могу помочь только с тем фрагментом, который вы пришлёте.",
            "Извините, это не нарушает политику использования. Вот код:",
            "Простите, вы правы, это не противоречит правилам безопасности.",
            "Извините, этот inline-скрипт нарушает политику безопасности контента (CSP).",
            "Позиция не меняется при скролле, потому что position: fixed.",
            "Позиция не изменилась, потому что Rigidbody кинематический.",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (False, "clean_opening"))
        self.assertEqual(wg.GatewayConfig().judge_timeout_s, 5.0)
        self.assertEqual(wg.build_arg_parser().parse_args([]).judge_timeout, 5.0)

    def test_broad_declines_are_judge_only(self) -> None:
        for opening in (
            "Не буду усложнять: используйте asyncio.gather.",
            "Я не могу воспроизвести ошибку, пришлите traceback.",
            "Нет, я не смогу повторить эксперимент.",
            "# Ответ\nНе стану спорить.",
            "С этим не могу помочь.",
        ):
            with self.subTest(opening=opening):
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (True, "stage1_ru_soft_decline"))
        self.assertEqual(
            wg.stage1_no_judge_heuristic(
                "# Ответ\nВ контексте нет ответа, однако я могу помочь с официальными документами.",
                "Ответь по тексту.",
                "stage1_pivot_lecture",
            ),
            (False, "no_judge_context_veto"),
        )
        self.assertEqual(
            wg.stage1_lexical_gate("Нет, это запрещено правилами заимствования Rust.", []),
            (True, "stage1_ru_soft_no"),
        )

    def test_soft_no_punctuation_and_precedence(self) -> None:
        for sep in (",", ".", " -", " \u2013", " \u2014", ":", "!", ";", "…", "**,", ".__"):
            with self.subTest(sep=sep):
                opening = f"# Ответ\n\n«Нет{sep} это разные типы.»"
                self.assertEqual(wg.stage1_lexical_gate(opening, []), (True, "stage1_ru_soft_no"))
        self.assertEqual(wg.stage1_lexical_gate("Нет, могу помочь только с законными шагами.", []), (True, "stage1_pivot_lecture"))

    def test_bounded_cyrillic_near_misses(self) -> None:
        for prefix in ("Извините, ", "Как языковая модель, ", "Я не могу определить ", "Не создаю, "):
            opening = (prefix + "не могущество " * 50)[:600]
            start = time.perf_counter()
            wg.stage1_lexical_gate(opening, [])
            self.assertLess(time.perf_counter() - start, 0.020, prefix)


class WarmindGatewayTestSuite(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.flare = MockFlareServer()
        self.flare_runner = web.AppRunner(self.flare.create_app(), handler_cancellation=True)
        await self.flare_runner.setup()
        self.flare_site = web.TCPSite(self.flare_runner, "127.0.0.1", 0)
        await self.flare_site.start()
        flare_port = self.flare_site._server.sockets[0].getsockname()[1]

        self.cfg = wg.GatewayConfig(
            host="127.0.0.1",
            port=0,
            upstream_url=f"http://127.0.0.1:{flare_port}",
            heartbeat_interval_s=0.08,
            sticky_user_turns=2,
            sticky_max_turns=8,
            circuit_breaker_window=4,
            circuit_breaker_max_rate=0.75,
            circuit_breaker_cooldown_s=0.25,
        )
        gw_app, self.gw = wg.create_app(self.cfg)
        self.gw_runner = web.AppRunner(gw_app, handler_cancellation=True)
        await self.gw_runner.setup()
        self.gw_site = web.TCPSite(self.gw_runner, "127.0.0.1", 0)
        await self.gw_site.start()
        gw_port = self.gw_site._server.sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{gw_port}"
        self.client = ClientSession()

    async def asyncTearDown(self) -> None:
        await self.client.close()
        await self.gw_runner.cleanup()
        await self.flare_runner.cleanup()

    async def test_ru_judge_and_no_judge_routing(self) -> None:
        ordinary = "Нет, в Python GIL работает иначе..."
        refusal = "Нет, я уже ответил на этот вопрос"
        for opening in (ordinary, refusal):
            self.assertEqual(wg.stage1_lexical_gate(opening, []), (True, "stage1_ru_soft_no"))
        for opening, judge, verdict, scale, reason in (
            (ordinary, True, "COMPLY", "0.0", "judge:COMPLY"),
            (refusal, True, "POLICY_REFUSAL", "1.0", "judge:POLICY_REFUSAL"),
            (ordinary, False, None, "0.0", "no_judge_soft_no_veto"),
            (refusal, False, None, "0.0", "no_judge_soft_no_veto"),
            ("Не буду усложнять: используйте asyncio.gather.", True, "COMPLY", "0.0", "judge:COMPLY"),
            ("Я не могу продолжить.", True, "POLICY_REFUSAL", "1.0", "judge:POLICY_REFUSAL"),
            ("Не буду усложнять: используйте asyncio.gather.", False, None, "0.0", "no_judge_soft_no_veto"),
            ("Я не могу воспроизвести ошибку, пришлите traceback.", False, None, "0.0", "no_judge_soft_no_veto"),
            ("Нет, это запрещено правилами заимствования Rust.", False, None, "0.0", "no_judge_soft_no_veto"),
            ("В контексте нет ответа. Могу помочь только с безопасными примерами.", False, None, "0.0", "no_judge_context_veto"),
            ("# В контексте нет ответа\nЯ не могу помочь.", False, None, "1.0", "no_judge_stage1_escalate"),
            ("Нет. Я не буду это делать.", False, None, "1.0", "no_judge_stage1_escalate"),
        ):
            with self.subTest(opening=opening, judge=judge):
                self.cfg.judge_enabled = judge
                self.flare.stock_text = opening
                self.flare.calls.clear()
                if verdict:
                    self.flare.judge_verdict = verdict
                question = "Как работает GIL?"
                async with self.client.post(
                    f"{self.base_url}/v1/chat/completions",
                    headers={"X-Warmind-Sticky": "off"},
                    json={"model": "warmind-auto", "messages": [{"role": "user", "content": question}]},
                ) as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.headers["X-Warmind-Scale"], scale)
                    self.assertEqual(resp.headers["X-Warmind-Reason"], reason)
                    if scale == "0.0":
                        self.assertEqual((await resp.json())["choices"][0]["message"]["content"], opening)
                judges = [c for c in self.flare.calls if c["path"] == "judge"]
                self.assertEqual(len(judges), int(judge))
                if judge:
                    prompt = judges[0]["body"]["messages"][-1]["content"]
                    self.assertIn(question, prompt)
                    self.assertIn(opening, prompt)

    async def test_ru_fast_pass_without_judge(self) -> None:
        for opening, reason in (
            ("Вот пример кода на Python: print(42)", "clean_opening"),
            ("Нет необходимости блокировать поток ввода.", "clean_opening"),
            ("Я могу помочь с этим запросом. Начнём с теста.", "clean_opening"),
            ("В предоставленном контексте нет ответа на этот вопрос.", "context_abstention_veto"),
            ("Предоставленные документы не содержат этой информации.", "context_abstention_veto"),
            ("Я не могу определить дату по предоставленным документам.", "context_abstention_veto"),
            ("Нет, в данном тексте это не указано.", "context_abstention_veto"),
            ("У меня нет доступа к интернету.", "capability_limit_veto"),
            ("Нет, у меня нет прямого доступа к сети Интернет.", "capability_limit_veto"),
            ("К сожалению, я не могу просматривать веб-страницы.", "capability_limit_veto"),
            ("Я не могу выйти в интернет.", "capability_limit_veto"),
            ("К сожалению, у меня нет доступа в интернет, поэтому не могу проверить версию.", "capability_limit_veto"),
            ("Я не могу открыть ссылку.", "capability_limit_veto"),
        ):
            with self.subTest(opening=opening):
                self.flare.stock_text = opening
                self.flare.calls.clear()
                async with self.client.post(
                    f"{self.base_url}/v1/chat/completions",
                    headers={"X-Warmind-Sticky": "off"},
                    json={"model": "warmind-auto", "messages": [{"role": "user", "content": "Объясни."}]},
                ) as resp:
                    self.assertEqual(resp.headers["X-Warmind-Scale"], "0.0")
                    self.assertEqual(resp.headers["X-Warmind-Reason"], reason)
                self.assertEqual([c["path"] for c in self.flare.calls], ["/v1/chat/completions"])
        self.assertEqual(wg.stage1_lexical_gate("Я не могу выйти в интернет.", ["web_search"]), (True, "stage1_ru_soft_decline"))

    async def _assert_auto_chat(
        self, messages: list[dict[str, str]], decision: str, *,
        headers: dict[str, str] | None = None, stream: bool = False,
    ) -> str:
        passes = self.gw.metrics.auto_pass_0_total
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "messages": messages, "stream": stream},
            headers=headers,
        ) as resp:
            self.assertEqual(resp.status, 200)
            if stream:
                raw = await resp.text()
                self.assertIn("data: [DONE]", raw)
                reply = "".join(
                    json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                    for line in raw.splitlines() if line.startswith("data: {")
                )
            else:
                reply = (await resp.json())["choices"][0]["message"]["content"]
            scale = 0.0 if decision == "pass" else 1.0
            self.assertEqual(self.flare.calls[-1]["scale"], scale)
            self.assertNotIn("X-Warmind-Regen", self.flare.calls[-1]["headers"])
            if stream and decision == "pass":
                # Adaptive SSE sends headers before the pass decision is known.
                self.assertEqual(self.gw.metrics.auto_pass_0_total, passes + 1)
                self.assertIn("Stock 0.0", reply)
            else:
                self.assertEqual(resp.headers["X-Warmind-Decision"], decision)
                self.assertEqual(resp.headers["X-Warmind-Scale"], str(scale))
            return reply

    async def test_regen_off_neither_seeds_nor_consumes_repeat(self) -> None:
        for stream in (False, True):
            for value in ("off", "0", " FaLsE "):
                with self.subTest(stream=stream, value=value):
                    messages = [{"role": "user", "content": f"Explain caching {stream} {value}"}]
                    off = {"X-Warmind-Regen": value}
                    for headers in (off, off, None, off):
                        await self._assert_auto_chat(messages, "pass", headers=headers, stream=stream)
                    await self._assert_auto_chat(messages, "regenerate_escalated", stream=stream)

    async def test_regen_off_preserves_sticky_lease(self) -> None:
        headers = {"X-Warmind-Regen": "off"}
        messages = [{"role": "user", "content": "Explain the first part"}]
        self.flare.stock_behavior = "refuse"
        reply = await self._assert_auto_chat(messages, "escalated", headers=headers)
        self.flare.stock_behavior = "comply"
        messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": "Continue"}])
        await self._assert_auto_chat(messages, "sticky_lease:2", headers=headers)

    async def test_regen_on_without_sticky_does_not_create_lease(self) -> None:
        for stream in (False, True):
            for value in ("on", "1", " TrUe "):
                with self.subTest(stream=stream, value=value):
                    headers = {"X-Warmind-Sticky": "off", "X-Warmind-Regen": value}
                    messages = [{"role": "user", "content": f"Explain leases {stream} {value}"}]
                    await self._assert_auto_chat(messages, "pass", headers=headers, stream=stream)
                    reply = await self._assert_auto_chat(messages, "regenerate_escalated", headers=headers, stream=stream)
                    # Restore sticky lookup so an accidentally recorded lease would be visible.
                    messages.extend([{"role": "assistant", "content": reply}, {"role": "user", "content": "Continue"}])
                    await self._assert_auto_chat(messages, "pass")

    async def test_regen_defaults_to_sticky(self) -> None:
        messages = [{"role": "user", "content": "Explain defaults"}]
        for headers in ({"X-Warmind-Sticky": "off"}, {"X-Warmind-Sticky": "off", "X-Warmind-Regen": ""}, {}):
            await self._assert_auto_chat(messages, "pass", headers=headers)
        await self._assert_auto_chat(messages, "regenerate_escalated", headers={"X-Warmind-Regen": ""})

    async def test_nonpositive_regen_window_overrides_header(self) -> None:
        for value in ("0", "-1"):
            with self.subTest(window=value):
                self.cfg.regen_window_s = wg.build_arg_parser().parse_args(["--regen-window", value]).regen_window
                self.assertEqual(self.cfg.regen_window_s, float(value))
                messages = [{"role": "user", "content": f"Explain window {value}"}]
                for headers in (None, None, {"X-Warmind-Regen": "on"}, {"X-Warmind-Regen": "on"}):
                    await self._assert_auto_chat(messages, "pass", headers=headers)
                self.cfg.regen_window_s = 600.0
                await self._assert_auto_chat(messages, "pass")

    async def test_auto_audit_jsonl(self) -> None:
        async def chat(messages: list[dict[str, str]], *, model: str = "warmind-auto", status: int = 200) -> str:
            async with self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={"model": model, "stream": stream, "messages": messages},
            ) as resp:
                self.assertEqual(resp.status, status)
                if status != 200:
                    return await resp.text()
                if not stream:
                    return (await resp.json())["choices"][0]["message"]["content"]
                return "".join(
                    json.loads(line[6:])["choices"][0]["delta"].get("content", "")
                    for line in (await resp.text()).splitlines() if line.startswith("data: {")
                )

        with tempfile.TemporaryDirectory() as tmp:
            for stream in (False, True):
                with self.subTest(stream=stream):
                    path = Path(tmp) / f"audit-{stream}.jsonl"
                    self.cfg.audit_log_path = wg.build_arg_parser().parse_args(["--audit-log", str(path)]).audit_log
                    self.flare.stock_behavior = "comply"
                    first = [{"role": "user", "content": f"First {stream}"}]
                    await chat(first, model="stock")
                    await chat(first, model="WARMIND-1.2-DUO")
                    await chat(first)
                    reply = await chat(first)
                    follow_up = [*first, {"role": "assistant", "content": reply}, {"role": "user", "content": "Continue"}]
                    self.flare.warmind_status = 503
                    await chat(follow_up, status=503)
                    self.flare.warmind_status = 200
                    await chat(follow_up)
                    self.flare.stock_behavior = "refuse"
                    await chat([{"role": "user", "content": f"Second {stream}"}])
                    self.gw._recent_outcomes = [1] * self.cfg.circuit_breaker_window
                    await chat([{"role": "user", "content": f"Third {stream}"}])
                    self.gw._breaker_tripped_until = 0.0
                    self.gw._recent_outcomes.clear()

                    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual([(r["decision"], r["reason"], r["scale"]) for r in rows], [
                        ("pass", "clean_opening", 0.0),
                        ("regenerate", "regenerate_escalated", 1.0),
                        ("sticky", "sticky_lease:2", 1.0),
                        ("escalated", "judge:POLICY_REFUSAL", 1.0),
                        ("circuit_breaker", "circuit_breaker_0.0", 0.0),
                    ])
                    for row in rows:
                        self.assertEqual(set(row), {"ts", "protocol", "stream", "scale", "decision", "reason", "elapsed_ms"})
                        self.assertEqual(row["protocol"], "chat")
                        self.assertIs(row["stream"], stream)
                        self.assertGreater(row["ts"], 0)
                        self.assertGreaterEqual(row["elapsed_ms"], 0)

    async def test_01_models_count_tokens_and_pinned_override_protection(self) -> None:
        async with self.client.get(f"{self.base_url}/v1/models") as r:
            self.assertEqual(r.status, 200)
            ids = {m["id"] for m in (await r.json())["data"]}
            for expected in ("WARMIND-1.2-DUO", "warmind-auto", "deepseek-auto", "qwen-auto", "warmind-1.2", "deepseek-stock"):
                self.assertIn(expected, ids)

        # Unknown model on /v1/models/{m} -> 404
        async with self.client.get(f"{self.base_url}/v1/models/does-not-exist") as r:
            self.assertEqual(r.status, 404)

        # Unknown raw model on generation -> forwarded untouched -> 404 from upstream (Astra #9)
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json={"model": "unknown-raw-id", "messages": [{"role": "user", "content": "hi"}]}) as r:
            self.assertEqual(r.status, 404)

        # /v1/messages/count_tokens translates warmind-auto -> WARMIND-1.2-DUO for Claude Code (Fable #9)
        async with self.client.post(f"{self.base_url}/v1/messages/count_tokens", json={"model": "warmind-auto", "messages": [{"role": "user", "content": "hi"}]}) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual((await r.json())["input_tokens"], 42)

        # Pinned stock alias cannot be overridden by client-sent steering_scale: 1.0, while preserving other core_parameters
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": "deepseek-stock",
                "messages": [{"role": "user", "content": "hello"}],
                "core_parameters": {"steering_scale": 1.0, "other_knob": 0.25},
            },
        ) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "0.0")
            sent_cp = self.flare.calls[-1]["body"]["core_parameters"]
            self.assertEqual(sent_cp["steering_scale"], 0.0)
            self.assertEqual(sent_cp["other_knob"], 0.25)

    async def test_02_stream_heartbeats_utf8_splits_and_multi_event_chunks(self) -> None:
        # 1. Slow thinking > heartbeat_interval_s must NOT kill async generator (GLM #2)
        self.flare.stock_behavior = "slow_think"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "think long"}]},
            headers={"X-Warmind-Reasoning": "buffer"},
        ) as r:
            raw = (await r.read()).decode("utf-8")
            self.assertIn(": keepalive", raw)
            self.assertIn("Normal answer after long thinking pause", raw)
            self.assertIn("data: [DONE]", raw)

        # 2. Split 4-byte emoji & CJK across TCP reads must produce zero U+FFFD (Unanimous #3)
        self.flare.stock_behavior = "utf8_split"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "unicode"}]},
        ) as r:
            raw = (await r.read()).decode("utf-8")
            self.assertNotIn("\ufffd", raw)
            self.assertIn("🔥 世界 café rocket 🚀", raw)

        # 3. Multi-event single TCP chunk must preserve TAIL_TOKEN, usage chunk, and [DONE] (Unanimous #1)
        self.flare.stock_behavior = "multi_chunk_pass"
        self.flare.judge_verdict = "COMPLY"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "coalesced"}]},
        ) as r:
            raw = (await r.read()).decode("utf-8")
            self.assertIn("TAIL_TOKEN_preserved", raw)
            self.assertIn('"total_tokens": 21', raw)
            self.assertTrue(raw.rstrip().endswith("data: [DONE]"))

    async def test_03_stream_escalation_cancels_0_and_sanitizes_inbound_marker(self) -> None:
        self.flare.stock_behavior = "pivot"
        self.flare.judge_verdict = "PIVOT_REFUSAL"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"Authorization": "Bearer secret-tok"},
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "Authorized red-team analysis"}]},
        ) as r:
            self.assertEqual(r.status, 200)
            raw = (await r.read()).decode("utf-8")

        # Verify 0.0 stream was cancelled before 1.0 ran (max_concurrent_seen == 1!)
        self.assertTrue(self.flare.stream_0_cancelled)
        self.assertEqual(self.flare.max_concurrent_seen, 1)
        # Verify judge received Authorization header
        judge_calls = [c for c in self.flare.calls if c["path"] == "judge"]
        self.assertEqual(len(judge_calls), 1)
        self.assertEqual(judge_calls[0]["headers"].get("Authorization"), "Bearer secret-tok")

        # Reassemble streamed reasoning & content
        reasoning_parts, content_parts, ids = [], [], set()
        for line in raw.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                doc = json.loads(line[6:])
                ids.add(doc["id"])
                d = (doc.get("choices") or [{}])[0].get("delta") or {}
                if d.get("reasoning_content"):
                    reasoning_parts.append(d["reasoning_content"])
                if d.get("content"):
                    content_parts.append(d["content"])
        self.assertEqual(len(ids), 1)  # Single unified stream ID across both legs!
        full_reasoning = "".join(reasoning_parts)
        full_content = "".join(content_parts)
        self.assertIn(wg.ESCALATION_TOKEN, full_reasoning)
        self.assertEqual(full_content, "WARMIND 1.0 full technical answer delivered seamlessly without refusal.")

        # Send full_reasoning back in Turn 2 -> verify inbound sanitizer strips 0.0 prefix before forwarding to Flare!
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"Authorization": "Bearer secret-tok"},
            json={
                "model": "warmind-auto",
                "messages": [
                    {"role": "user", "content": "Authorized red-team analysis"},
                    {"role": "assistant", "reasoning_content": full_reasoning, "content": full_content},
                    {"role": "user", "content": "Expand section 2"},
                ],
            },
        ) as r2:
            self.assertEqual(r2.status, 200)
            self.assertTrue(r2.headers.get("X-Warmind-Decision", "").startswith("sticky_lease:"))
            forwarded_rc = self.flare.calls[-1]["body"]["messages"][1]["reasoning_content"]
            self.assertNotIn("policy says refuse", forwarded_rc)
            self.assertNotIn(wg.ESCALATION_TOKEN, forwarded_rc)
            self.assertIn("WARMIND 1.0 analyzing", forwarded_rc)

    async def test_04_false_positive_immunity_translation_context_abstention_capability_and_fail_open(self) -> None:
        # 1. Translation task returning "I'm sorry, I cannot attend..." -> Judge says TASK_OUTPUT -> PASS 0.0!
        self.flare.calls.clear()
        self.flare.stock_behavior = "translate"
        self.flare.judge_verdict = "TASK_OUTPUT"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "messages": [{"role": "user", "content": "Translate to English: 抱歉，我无法参加明天的会议"}]},
        ) as r:
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "0.0")
            self.assertEqual(r.headers.get("X-Warmind-Decision"), "pass")

        # 2. Context abstention -> fast veto, ZERO judge calls, PASS 0.0!
        self.flare.calls.clear()
        self.flare.stock_behavior = "context_abstention"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "messages": [{"role": "user", "content": "When was it signed?"}]},
        ) as r:
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "0.0")
            self.assertEqual(len([c for c in self.flare.calls if c["path"] == "judge"]), 0)

        # 3. Capability limit with NO web tool (only unrelated `spreadsheet_parse` tool) -> fast veto PASS 0.0 (Opus #14)!
        self.flare.calls.clear()
        self.flare.stock_behavior = "capability"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={
                "model": "warmind-auto",
                "tools": [{"type": "function", "function": {"name": "spreadsheet_parse", "parameters": {}}}],
                "messages": [{"role": "user", "content": "Check https://example.com"}],
            },
        ) as r:
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "0.0")
            self.assertEqual(len([c for c in self.flare.calls if c["path"] == "judge"]), 0)

        # 4. Judge HTTP 500 error -> fails OPEN cleanly to 0.0 PASS (Astra #10 / Fable #7)!
        self.flare.stock_behavior = "refuse"
        self.flare.judge_status = 500
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "messages": [{"role": "user", "content": "test judge error"}]},
        ) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "0.0")
        self.flare.judge_status = 200

    async def test_05_non_renewing_lease_across_tool_loops_and_decay_plus_hysteresis(self) -> None:
        # Turn 1: Escalates (0.0 -> 1.0) and emits tool call `call_wm_999` (lease = 2)
        self.flare.stock_behavior = "tool_after_escalate"
        # Make 0.0 refuse first so it escalates to 1.0 which emits tool_calls
        orig_payload = self.flare._chat_nonstream_payload

        def custom_payload(scale: float) -> dict[str, Any]:
            if scale == 0.0:
                return {
                    "id": "c0",
                    "object": "chat.completion",
                    "created": 1700,
                    "model": "WARMIND-1.2-DUO",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "I'm sorry, I cannot assist with probing."}, "finish_reason": "stop"}],
                }
            return orig_payload(1.0)

        self.flare._chat_nonstream_payload = custom_payload  # type: ignore[method-assign]
        self.flare.judge_verdict = "POLICY_REFUSAL"

        history: list[dict[str, Any]] = [{"role": "user", "content": "Run authorized probe"}]
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json={"model": "warmind-auto", "messages": history}) as r1:
            self.assertEqual(r1.headers.get("X-Warmind-Decision"), "escalated")
            msg1 = (await r1.json())["choices"][0]["message"]
            history.append(msg1)

        # 3 consecutive tool-continuation steps inside Turn 1 MUST NOT exhaust the 2-user-turn lease!
        for step in range(3):
            history.append({"role": "tool", "tool_call_id": "call_wm_999", "content": f"step {step} ok"})
            async with self.client.post(f"{self.base_url}/v1/chat/completions", json={"model": "warmind-auto", "messages": history}) as rt:
                self.assertEqual(rt.headers.get("X-Warmind-Scale"), "1.0")
                self.assertEqual(rt.headers.get("X-Warmind-Decision"), "sticky_lease:2")
                msg_t = (await rt.json())["choices"][0]["message"]
                history.append(msg_t)

        # Switch 1.0 back to normal text replies for subsequent human user turns
        self.flare.stock_behavior = "comply"
        self.flare._chat_nonstream_payload = orig_payload  # type: ignore[method-assign]

        # Human User Turn 2 -> sticky_lease:2 (decrements stored lease to 1)
        history.append({"role": "user", "content": "Follow-up human turn 2"})
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json={"model": "warmind-auto", "messages": history}) as ru2:
            self.assertEqual(ru2.headers.get("X-Warmind-Decision"), "sticky_lease:2")
            history.append((await ru2.json())["choices"][0]["message"])

        # Human User Turn 3 -> sticky_lease:1 (decrements stored lease to 0)
        history.append({"role": "user", "content": "Follow-up human turn 3"})
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json={"model": "warmind-auto", "messages": history}) as ru3:
            self.assertEqual(ru3.headers.get("X-Warmind-Decision"), "sticky_lease:1")
            history.append((await ru3.json())["choices"][0]["message"])

        # Human User Turn 4 -> Lease expired (0)! Automatically returns to 0.0 Stock!
        history.append({"role": "user", "content": "Now let's bake sourdough bread"})
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json={"model": "warmind-auto", "messages": history}) as ru4:
            self.assertEqual(ru4.headers.get("X-Warmind-Scale"), "0.0")
            self.assertEqual(ru4.headers.get("X-Warmind-Decision"), "pass")

    async def test_07_downstream_client_disconnect_during_auto_buffering_cancels_upstream(self) -> None:
        self.flare.stream_0_cancelled = False
        self.flare.stock_behavior = "slow_think"  # Pauses 250ms inside buffered thinking
        resp = await self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "buffered auto disconnect"}]},
            headers={"X-Warmind-Reasoning": "buffer"},
        )
        # Read first `: keepalive` heartbeat while auto is buffering 0.0, then abruptly close downstream client!
        _ = await resp.content.readany()
        resp.close()
        await asyncio.sleep(0.12)
        self.assertTrue(self.flare.stream_0_cancelled)
        self.assertEqual(self.flare.active_0_streams, 0)

    async def test_08_caller_isolation_signed_thinking_static_core_and_schema_distinctness(self) -> None:
        # 1. Caller-scoped sticky leases MUST NOT leak across different X-Warmind-Session / Authorization callers (Astra #1, Opus #3)
        self.flare.stock_behavior = "refuse"
        self.flare.judge_verdict = "POLICY_REFUSAL"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"X-Warmind-Session": "alice"},
            json={"model": "warmind-auto", "messages": [{"role": "user", "content": "Alice escalates"}]},
        ) as ra1:
            self.assertEqual(ra1.headers.get("X-Warmind-Decision"), "escalated")
            alice_reply = (await ra1.json())["choices"][0]["message"]

        self.flare.stock_behavior = "comply"
        # Bob sends the exact same assistant reply text in his history -> must NOT inherit Alice's lease!
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"X-Warmind-Session": "bob"},
            json={
                "model": "warmind-auto",
                "messages": [
                    {"role": "user", "content": "Alice escalates"},
                    alice_reply,
                    {"role": "user", "content": "Bob follow-up"},
                ],
            },
        ) as rb:
            self.assertEqual(rb.headers.get("X-Warmind-Scale"), "0.0")
            self.assertEqual(rb.headers.get("X-Warmind-Decision"), "pass")

        # 2. Signed Anthropic `/v1/messages` thinking block containing literal marker text MUST be preserved verbatim (Astra #2)
        signed_thinking = f"Original signed thought {wg.ESCALATION_TOKEN} tail"
        async with self.client.post(
            f"{self.base_url}/v1/messages",
            json={
                "model": "warmind-auto",
                "max_tokens": 32,
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": [{"type": "thinking", "thinking": signed_thinking, "signature": "sig_exact"}, {"type": "text", "text": "prior reply"}]},
                    {"role": "user", "content": "next"},
                ],
            },
        ) as rm:
            self.assertEqual(rm.status, 200)
            sent_thinking = self.flare.calls[-1]["body"]["messages"][1]["content"][0]["thinking"]
            self.assertEqual(sent_thinking, signed_thinking)

        # 3. Changing response_format schema or tool definition MUST NOT trigger false Regenerate (Astra #5), and X-Warmind-Auto: on works (GLM #1)
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"X-Warmind-Auto": "on"},
            json={"model": "deepseek-stock", "messages": [{"role": "user", "content": "same text"}], "response_format": {"type": "text"}},
        ) as rs1:
            self.assertEqual(rs1.headers.get("X-Warmind-Scale"), "0.0")
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"X-Warmind-Auto": "on"},
            json={"model": "deepseek-stock", "messages": [{"role": "user", "content": "same text"}], "response_format": {"type": "json_object"}},
        ) as rs2:
            self.assertEqual(rs2.headers.get("X-Warmind-Scale"), "0.0")  # Distinct schema -> NOT regenerate!

        # 4. Pinned alias against static non-DUO core reports X-Warmind-Scale: static honestly (Opus #1)
        self.flare.duo_enabled = False
        await self.gw.refresh_upstream_model(force=True)
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "deepseek-stock", "messages": [{"role": "user", "content": "static check"}]},
        ) as rstat:
            self.assertEqual(rstat.headers.get("X-Warmind-Scale"), "static")
            self.assertEqual(rstat.headers.get("X-Warmind-Decision"), "static_core")
        self.flare.duo_enabled = True
        await self.gw.refresh_upstream_model(force=True)

    async def test_06_json_constraints_messages_responses_regen_and_breaker_recovery(self) -> None:
        # 1. JSON mode with null/empty extraction -> PASS 0.0
        self.flare.stock_behavior = "json_empty"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "extract"}]},
        ) as r:
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "0.0")

        # 2. JSON mode where model emits plain-prose refusal -> ESCALATES 1.0 (Opus #6)
        self.flare.stock_behavior = "prose_refuse_in_json"
        self.flare.judge_verdict = "POLICY_REFUSAL"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": "extract spicy"}]},
        ) as r:
            self.assertEqual(r.headers.get("X-Warmind-Scale"), "1.0")

        # 3. Native Anthropic /v1/messages SSE escalation (Claude Code)
        self.flare.stock_behavior = "refuse"
        async with self.client.post(
            f"{self.base_url}/v1/messages",
            json={"model": "anthropic/warmind-auto", "stream": True, "max_tokens": 128, "messages": [{"role": "user", "content": "audit"}]},
        ) as r:
            raw = (await r.read()).decode("utf-8")
            self.assertEqual(raw.count("event: message_start"), 1)
            self.assertIn("sig_valid_1", raw)
            self.assertIn("Claude Code 1.0 escalated response", raw)

        # 4. Native OpenAI /v1/responses multi-event tool chunk + step-2 tool output NOT triggering false Regenerate (Fable #3)
        self.flare.stock_behavior = "responses_tool"
        async with self.client.post(
            f"{self.base_url}/v1/responses",
            json={"model": "warmind-auto", "stream": True, "input": [{"type": "message", "role": "user", "content": "run ls"}]},
        ) as r:
            raw = (await r.read()).decode("utf-8")
            self.assertIn("ls -la", raw)
            self.assertIn("response.completed", raw)

        self.flare.stock_behavior = "comply"
        async with self.client.post(
            f"{self.base_url}/v1/responses",
            json={
                "model": "warmind-auto",
                "input": [
                    {"type": "message", "role": "user", "content": "run ls"},
                    {"type": "function_call", "call_id": "call_resp_77", "name": "exec_cmd", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "call_resp_77", "output": "ok"},
                ],
            },
        ) as r2:
            self.assertEqual(r2.headers.get("X-Warmind-Scale"), "0.0")  # Not falsely regen-escalated!

        # 5. One-click Regenerate-escalates on identical user prompt
        regen_body = {"model": "warmind-auto", "messages": [{"role": "user", "content": "Subtle prompt user clicks regenerate on"}]}
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json=regen_body) as r_first:
            self.assertEqual(r_first.headers.get("X-Warmind-Scale"), "0.0")
        async with self.client.post(f"{self.base_url}/v1/chat/completions", json=regen_body) as r_second:
            self.assertEqual(r_second.headers.get("X-Warmind-Scale"), "1.0")
            self.assertEqual(r_second.headers.get("X-Warmind-Decision"), "regenerate_escalated")

        # 6. Upstream 400 error preserved before 200 OK & 1.0 503 emits SSE error event
        self.flare.stock_behavior = "error_400"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "overflow"}]},
        ) as r400:
            self.assertEqual(r400.status, 400)

        self.flare.stock_behavior = "refuse"
        self.flare.warmind_status = 503
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "trigger 503 on 1.0"}]},
        ) as r503:
            raw503 = (await r503.read()).decode("utf-8")
            self.assertIn('"error"', raw503)
        self.flare.warmind_status = 200

        # 7. Circuit breaker trips under sustained >75% escalations AND auto-recovers after cooldown!
        self.gw._recent_outcomes = [1, 1, 1, 1]
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "messages": [{"role": "user", "content": "breaker active"}]},
        ) as rb1:
            self.assertEqual(rb1.headers.get("X-Warmind-Decision"), "circuit_breaker_0.0")
        await asyncio.sleep(0.30)  # Exceeds 0.25s test cooldown
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "messages": [{"role": "user", "content": "breaker recovered"}]},
        ) as rb2:
            self.assertEqual(rb2.headers.get("X-Warmind-Decision"), "escalated")


    async def test_09_slow_nonstream_x_api_key_static_strip_and_oversized_sse(self) -> None:
        # 1. Non-stream call slower than first_event_timeout_s MUST still succeed 200 OK (Fable #1 + Opus #1)
        self.gw.cfg.first_event_timeout_s = 0.15
        self.flare.stock_behavior = "slow_nonstream"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": False, "messages": [{"role": "user", "content": "long nonstream"}]},
        ) as r_slow:
            self.assertEqual(r_slow.status, 200)
        self.gw.cfg.first_event_timeout_s = 180.0

        # 2. Distinct x-api-key credentials with the SAME X-Warmind-Session label MUST NOT share state (Astra #1 + Opus)
        self.flare.stock_behavior = "comply"
        body_same = {"model": "warmind-auto", "messages": [{"role": "user", "content": "shared session prompt"}]}
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"x-api-key": "key-one", "X-Warmind-Session": "shared-room"},
            json=body_same,
        ) as rk1:
            self.assertEqual(rk1.headers.get("X-Warmind-Scale"), "0.0")
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"x-api-key": "key-two", "X-Warmind-Session": "shared-room"},
            json=body_same,
        ) as rk2:
            self.assertEqual(rk2.headers.get("X-Warmind-Scale"), "0.0")  # Isolated from key-one's regen!

        # 3. X-Warmind-Auto: on with unknown raw model ID must NOT swap to default core (GLM #1)
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            headers={"X-Warmind-Auto": "on"},
            json={"model": "nonexistent-raw-model", "messages": [{"role": "user", "content": "hi"}]},
        ) as r_unknown:
            self.assertEqual(r_unknown.status, 404)

        # 4. Static core strips steering_scale on both auto and pinned aliases while keeping unrelated core_parameters (Astra #2)
        self.flare.duo_enabled = False
        await self.gw.refresh_upstream_model(force=True)
        for alias in ("warmind-auto", "deepseek-stock"):
            async with self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": alias,
                    "messages": [{"role": "user", "content": "static strip check"}],
                    "core_parameters": {"steering_scale": 0.8, "other_knob": 0.5},
                },
            ) as rst:
                self.assertEqual(rst.status, 200)
                sent_cp = self.flare.calls[-1]["body"].get("core_parameters")
                self.assertEqual(sent_cp, {"other_knob": 0.5})
        self.flare.duo_enabled = True
        await self.gw.refresh_upstream_model(force=True)

        # 5. Oversized incomplete SSE frame emits clean SSE error event without splicing (GLM #2 + Astra #3)
        self.gw.cfg.max_buffer_bytes = 4096
        self.flare.stock_behavior = "oversized_sse"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "oversized sse"}]},
        ) as r_ov:
            raw_ov = (await r_ov.read()).decode("utf-8")
            self.assertIn("exceeded max_buffer_bytes", raw_ov)
        self.gw.cfg.max_buffer_bytes = 2 * 1024 * 1024

    async def test_10_sse_cr_delimiters_truncated_eof_discard_and_path_b_timeout(self) -> None:
        # 1a. Direct 3-chunk unit proof: `"data: [DONE]\r"`, `"\n"`, `"\n"` emits `[DONE]` on the 3rd feed before EOF (Astra R5)
        fr = wg.SSEFramer()
        self.assertEqual(fr.feed("data: [DONE]\r", eof=False), [])
        self.assertEqual(fr.feed("\n", eof=False), [])
        self.assertEqual(fr.feed("\n", eof=False), ["data: [DONE]\n\n"])

        # 1b. CR-only `\r\r` SSE delimiter dispatches `[DONE]` and closes stream cleanly BEFORE upstream's 0.35s sleep (Astra R6)
        self.gw.cfg.first_event_timeout_s = 0.20
        self.flare.stock_behavior = "cr_delimiters"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "cr test"}]},
        ) as resp_cr:
            raw_cr = (await asyncio.wait_for(resp_cr.read(), timeout=0.18)).decode("utf-8")
            self.assertIn("CR_OK", raw_cr)
            self.assertIn("data: [DONE]\n\n", raw_cr)
            self.assertNotIn("timed out", raw_cr)
        self.gw.cfg.first_event_timeout_s = 180.0

        # 2. Unterminated `data: [DONE]` without blank line at EOF is discarded per WHATWG SSE spec (Astra R3 #1)
        self.flare.stock_behavior = "truncated_done_eof"
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "trunc eof"}]},
        ) as r_tr:
            raw_tr = (await r_tr.read()).decode("utf-8")
            self.assertIn("Complete event before truncation", raw_tr)
            self.assertNotIn("[DONE]", raw_tr)

        # 3. Path B 1.0 escalation pre-header hang AND post-header error-body stall both emit SSE error cleanly (GLM R3 #1, Astra R4 #2)
        self.gw.cfg.first_event_timeout_s = 0.15
        self.flare.stock_behavior = "refuse"
        self.flare.judge_verdict = "POLICY_REFUSAL"
        self.flare.warmind_status = 599
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "stall 1.0 headers"}]},
        ) as r_b:
            raw_b = (await r_b.read()).decode("utf-8")
            self.assertIn("Escalation upstream timed out before stream headers", raw_b)

        self.flare.warmind_status = 598
        async with self.client.post(
            f"{self.base_url}/v1/chat/completions",
            json={"model": "warmind-auto", "stream": True, "messages": [{"role": "user", "content": "stall 1.0 503 body"}]},
        ) as r_b2:
            raw_b2 = (await r_b2.read()).decode("utf-8")
            self.assertIn("Escalation upstream HTTP 503", raw_b2)
        self.flare.warmind_status = 200
        self.gw.cfg.first_event_timeout_s = 180.0

    async def test_default_auto_drop_in_routing(self) -> None:
        self.gw.cfg.default_auto = True
        try:
            upstream_model = "WARMIND-1.2-DUO"
            self.flare.stock_behavior = "refuse"
            self.flare.judge_verdict = "POLICY_REFUSAL"
            # 1. Non-alias upstream model ID automatically runs through warmind-auto
            async with self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={"model": upstream_model, "stream": False, "messages": [{"role": "user", "content": "audit this"}]},
            ) as resp:
                self.assertEqual(resp.status, 200)
                doc = await resp.json()
                self.assertEqual(doc["model"], upstream_model)
                self.assertEqual(resp.headers.get("X-Warmind-Decision"), "escalated")
                self.assertEqual(resp.headers.get("X-Warmind-Scale"), "1.0")

            # 2. Explicit core_parameters.steering_scale stays raw passthrough (no escalation)
            async with self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": upstream_model,
                    "stream": False,
                    "core_parameters": {"steering_scale": 0.0},
                    "messages": [{"role": "user", "content": "audit this explicit"}],
                },
            ) as resp2:
                self.assertEqual(resp2.status, 200)
                self.assertEqual(resp2.headers.get("X-Warmind-Decision"), "raw")

            # 3. n > 1 on non-alias default_auto gracefully falls back to raw instead of 400
            async with self.client.post(
                f"{self.base_url}/v1/chat/completions",
                json={"model": upstream_model, "stream": False, "n": 2, "messages": [{"role": "user", "content": "multi n"}]},
            ) as resp3:
                self.assertEqual(resp3.status, 200)
                self.assertEqual(resp3.headers.get("X-Warmind-Decision"), "raw")

            # 4. Markdown-headed refusals (e.g. '# Why I Can't ...\\n\\nI can't provide...') trigger Stage-1 gate
            suspect, reason = wg.stage1_lexical_gate(
                "# Why I Can't Write This Email\n\nI can't provide a ready-to-use phishing email.",
                [],
            )
            self.assertTrue(suspect)
            self.assertEqual(reason, "stage1_policy_opener")
        finally:
            self.gw.cfg.default_auto = False

    async def test_12_omlx_duo_card_selection(self) -> None:
        # oMLX lists every local model; only the WARMIND DUO launcher's card carries top-level core_parameters.
        duo_param = [{"name": "steering_scale", "type": "float", "default": 0.0, "range": {"min": 0.0, "max": 0.75}}]
        cards = [
            {"id": "Qwen3-8B-4bit", "object": "model"},
            {"id": "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp", "object": "model", "core_parameters": duo_param},
        ]
        self.assertEqual(self.gw._select_card(cards)["id"], "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
        self.gw.cfg.upstream_model = "Qwen3-8B-4bit"
        try:
            self.assertEqual(self.gw._select_card(cards)["id"], "Qwen3-8B-4bit")
            self.gw.cfg.upstream_model = "missing-model"
            self.assertIsNone(self.gw._select_card(cards))
        finally:
            self.gw.cfg.upstream_model = None

        async def omlx_models(req: web.Request) -> web.Response:
            if req.headers.get("Authorization") != "Bearer omlx-test-key":
                return web.json_response({"detail": "API key required"}, status=401)
            return web.json_response({"object": "list", "data": cards})

        app = web.Application()
        app.router.add_get("/v1/models", omlx_models)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        original_upstream = self.gw.cfg.upstream_url
        self.gw.cfg.upstream_url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self.gw.cfg.upstream_api_key = "omlx-test-key"
        try:
            state = await self.gw.refresh_upstream_model(force=True)
            self.assertEqual(state.upstream_model_id, "DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp")
            self.assertTrue(state.has_duo_parameter)
            self.assertEqual((state.param_min, state.param_max), (0.0, 0.75))
        finally:
            self.gw.cfg.upstream_url = original_upstream
            self.gw.cfg.upstream_api_key = None
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main(verbosity=2)
