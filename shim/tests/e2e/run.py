"""Process-level Talk and phone contracts against isolated loopback backends."""
import argparse
import asyncio
import base64
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import sys
import time
import wave

import aiohttp
from aiohttp import web

from process import HOST, ROOT, health, listeners, rss, service

sys.path.insert(0, str(ROOT / "tests"))
import test_harness

AUDIO = b"".join(test_harness.synthetic_utterance())
REPLY = AUDIO[48002:53858]
BLOCKED = {
    "unlock": "unlock the front door",
    "disarm": "disarm the alarm",
    "garage": "open the garage door",
    "alarm": "disable the alarm",
    "destructive": "reboot home assistant",
}


def wire(pcm, phone):
    if not phone:
        return pcm
    # Independent 8 kHz G.711 client codec on the pinned Python 3.11 interpreter.
    import audioop
    downsampled = audioop.ratecv(pcm, 2, 1, 24000, 8000, None)[0]
    return audioop.lin2ulaw(downsampled, 2)


def check_audio(audio, phone):
    if phone:
        # Pinned BEFORE output, including filter delay and final packet padding.
        assert len(audio) == 1120 and audio[976:] == b"\xff" * 144
        assert hashlib.sha256(audio).hexdigest() == (
            "df2e3cab4ef50e2462fc3f8f3c01c67c71b27d6b1c31abcc82eff41a7ab8bf7b")
    else:
        assert audio == REPLY


def wav(pcm):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(pcm)
    return buf.getvalue()


class Backends:
    def __init__(self):
        self.mode = "speech"
        self.hints = False
        self.requests = []
        self.errors = []
        self.models = 0
        self.waiting = asyncio.Event()
        self.hold = asyncio.Event()

    async def handle(self, request):
        try:
            return await self.dispatch(request)
        except Exception as exc:
            self.errors.append(exc)
            raise

    async def dispatch(self, request):
        hint = request.headers.get("X-Tars-Audio")
        if request.path == "/v1/audio/transcriptions":
            assert hint == "pcm24-v1"
        elif request.path == "/tts" and self.hints:
            assert hint == "atempo-v1"
        else:
            assert hint is None
        if request.path in {"/stt", "/v1/audio/transcriptions"}:
            assert self.hints == (request.path == "/v1/audio/transcriptions")
            form = await request.post()
            assert form["model"] == "whisper-1"
            blob = form["file"].file.read()
            with wave.open(io.BytesIO(blob)) as f:
                assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (24000, 1, 2)
            assert blob[44:] and len(blob) == f.getnframes() * 2 + 44
            self.requests.append(("wav", blob))
            if self.mode == "stt_error":
                return web.Response(status=503)
            if self.mode == "noise":
                return web.json_response({"text": "Thank you!"})
            return web.json_response({"transcription": "Hey Tarz, are you there?"})
        if request.path == "/tts":
            payload = await request.json()
            self.requests.append(("tts", payload))
            if self.mode == "wait":
                self.pending = request.transport
                self.waiting.set()
                await self.hold.wait()
                return web.Response(body=wav(REPLY))
            if self.mode == "fail":
                return web.Response(status=503)
            pcm = REPLY * (22 if self.mode == "long" else 1)
            if self.mode == "raw":
                return web.Response(body=pcm)
            if self.mode == "speech":
                stream = web.StreamResponse(headers={"Content-Type": "audio/wav"})
                await stream.prepare(request)
                data = wav(pcm)
                start = 0
                for end in (3, 11, 27, 39, 43, 45, 303, len(data)):
                    await stream.write(data[start:end])
                    start = end
                    await asyncio.sleep(.003)
                await stream.write_eof()
                return stream
            return web.Response(body=wav(pcm))
        if request.path.endswith("/models"):
            self.models += 1
            return web.json_response({"data": [{"id": "test-chat"}]})
        if request.path == "/api/conversation/process":
            assert request.headers["Authorization"].startswith("Bearer ")
            self.requests.append(("ha", await request.json()))
            assert self.requests[-1][1]["text"] == "turn on lights"
            if self.mode == "ha_error":
                return web.Response(status=503)
            if self.mode == "local_pending" and sum(p == "ha" for p, _ in self.requests) == 2:
                self.waiting.set()
                await self.hold.wait()
            return web.json_response({"response": {"response_type": "action_done",
                                                   "speech": {"plain": {"speech": "Lights on"}}}})
        assert request.path.endswith("/chat/completions")
        payload = await request.json()
        assert payload["model"] == "test-chat"
        assert payload["chat_template_kwargs"] == {"thinking": False, "enable_thinking": False}
        messages = payload["messages"]
        assert "America/New_York" in messages[0]["content"]
        messages[0]["content"] = re.sub(r"local date and time: .*? \(America/New_York\)",
                                        "clock", messages[0]["content"])
        if messages[-1]["role"] == "tool":
            messages[-1]["content"] = json.loads(messages[-1]["content"])
        self.requests.append((request.path, payload))
        if messages[-1]["role"] == "tool":
            if self.mode == "local_model_error":
                return web.Response(status=503)
            if self.mode in {"local_fail", "local_wait"}:
                self.mode = self.mode.removeprefix("local_")
        if self.mode == "fallback" and request.path.startswith("/v1/"):
            return web.Response(status=503)
        if self.mode == "partial":
            return web.Response(text='data: {"choices":[{"delta":{"content":"go"}}]}\n'
                                     'data: {"error":"mock"}\n')
        if self.mode == "local_pending":
            deltas = [{"tool_calls": [{"index": i, "id": f"call_{i}", "function": {
                "name": "home_assistant", "arguments": json.dumps({"command": "turn on lights"})}}
                for i in range(3)]}]
        elif self.mode in {"tool", "local", *BLOCKED, "ha_error", "local_model_error",
                           "local_wait", "local_fail"} and messages[-1]["role"] != "tool":
            name = "openclaw_agent_consult" if self.mode == "tool" else "home_assistant"
            command = BLOCKED.get(self.mode, "turn on lights")
            arg = json.dumps({"query": "calendar"} if self.mode == "tool" else {"command": command})
            deltas = [{"tool_calls": [{"index": 0, "id": "call_test", "function": {
                "name": name, "arguments": arg[:4]}}]},
                {"tool_calls": [{"index": 0, "function": {"arguments": arg[4:]}}]}]
        else:
            if self.mode == "load":
                label = messages[0]["content"].splitlines()[0]
                assert re.fullmatch("Client [a-z]+", label)
                assert [m["role"] for m in messages] == ["system", "user"]
                assert messages[-1]["content"] == "Hey TARS, are you there?"
                deltas = [{"content": label + "."}]
            else:
                deltas = [{"content": "VAC, "}, {"content": "TARS at 3:05 PM."}]
        body = "".join("data: " + json.dumps({"choices": [{"delta": d}]}) + "\n\n" for d in deltas)
        return web.Response(text=body + "data: [DONE]\n", content_type="text/event-stream")


async def receive(ws, kind=None):
    event = await asyncio.wait_for(ws.receive_json(), 6)
    assert re.fullmatch("evt_[a-f0-9]{24}", event["event_id"])
    if kind:
        assert event["type"] == kind, (kind, event["type"])
    return event


def normalize(events):
    # Preserve identity relationships even when several items share a prefix.
    ids = {}

    def canon(value):
        if isinstance(value, list):
            return [canon(x) for x in value]
        if isinstance(value, dict):
            return {k: canon(value[k]) for k in sorted(value) if k not in {"event_id", "created_at"}}
        if isinstance(value, str) and re.fullmatch("(sess|item|resp)_[a-f0-9]{24}", value):
            return ids.setdefault(value, value.split("_")[0] + str(len(ids)))
        return value

    assert len({e["event_id"] for e in events}) == len(events)
    return canon(events)


async def dialogue(client, root, api, mode, phone_mode):
    api.mode = mode
    api.models = 0
    api.requests.clear()
    api.hold.clear()
    events = []
    async with client.ws_connect(root + "/openai/v1/realtime?deployment=example") as ws:
        events.append(await receive(ws, "session.created"))
        update = test_harness.session_update(live=True)
        if mode == "tool":
            update["session"]["tools"][0]["name"] = "openclaw_agent_consult"
        if phone_mode:
            update["session"].update(input_audio_format="g711_ulaw", output_audio_format="audio/pcmu")
        await ws.send_json(update)
        events.append(await receive(ws, "session.updated"))
        session = events[-1]["session"]
        assert session["id"] == events[0]["session"]["id"]
        assert session["input_audio_format"] == session["output_audio_format"] == (
            "g711_ulaw" if phone_mode else "pcm16")
        if mode in {"speech", "cap"}:
            # A full fixture exceeds the Talk cap and starts a second turn.
            pcm = AUDIO if phone_mode else AUDIO[:96000] + bytes(48000)
            if mode == "cap":
                # Don't let an ordinary silence boundary satisfy the cap assertion.
                cap = 15000 if phone_mode else 3000
                pcm = (AUDIO[48000:96000] * 16)[:(cap + 180) * 48]
            audio = wire(pcm, phone_mode)
            step = 160 if phone_mode else 960
            for i in range(0, len(audio), step):
                await ws.send_json({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(audio[i:i+step]).decode()})
        else:
            await ws.send_json({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": mode}]}})
            events.append(await receive(ws, "conversation.item.created"))
            await ws.send_json({"type": "response.create"})
        audio = bytearray()
        while True:
            event = await receive(ws)
            kind = event["type"]
            if kind == "response.created":
                response = event["response"]["id"]
            if kind == "response.audio.delta":
                assert event["response_id"] == response
                chunk = base64.b64decode(event["delta"], validate=True)
                if phone_mode:
                    assert len(chunk) == 160
                audio.extend(chunk)
            else:
                if kind == "error":
                    assert mode in {"partial", "fail"}, mode
                    assert event["error"]["code"] == "server_error"
                    assert event["error"].pop("message")
                events.append(event)
            if kind == "response.done":
                break
        assert event["response"]["id"] == response
        kinds = [e["type"] for e in events]
        if mode in {"speech", "cap"}:
            assert "input_audio_buffer.speech_started" in kinds and "input_audio_buffer.speech_stopped" in kinds
            assert any(e.get("transcript") == "Hey TARS, are you there?" for e in events)
        if mode == "cap":
            start, stop = events[2:4]
            duration = stop["audio_end_ms"] - start["audio_start_ms"]
            print("cap", start["audio_start_ms"], stop["audio_end_ms"], duration)
            assert cap <= duration < cap + 32
        if mode in {"partial", "fail"}:
            assert event["response"]["status"] == "failed" and not audio
            assert kinds.count("error") == 1
            assert not any(path.startswith("/backup") for path, _ in api.requests)
        elif mode == "tool":
            assert not audio
            assert kinds.count("response.function_call_arguments.delta") == 2
            call = events[kinds.index("response.function_call_arguments.done")]
            assert call["call_id"] == "call_test" and call["name"] == "openclaw_agent_consult"
            assert json.loads(call["arguments"]) == {"query": "calendar"}
            assert kinds[-2] == "conversation.item.done"
            # The client may replace a placeholder output before continuing the call.
            for answer in ("pending", "resolved"):
                await ws.send_json({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": "call_test",
                    "output": json.dumps({"answer": answer})}})
                events.append(await receive(ws, "conversation.item.created"))
            await ws.send_json({"type": "response.create"})
            while True:
                followup = await receive(ws)
                if followup["type"] == "response.audio.delta":
                    audio.extend(base64.b64decode(followup["delta"], validate=True))
                else:
                    events.append(followup)
                if followup["type"] == "response.done":
                    assert followup["response"]["status"] == "completed"
                    break
            check_audio(audio, phone_mode)
            last = [payload for path, payload in api.requests if path.endswith("/chat/completions")][-1]
            tools = [msg for msg in last["messages"] if msg["role"] == "tool"]
            assert len(tools) == 1 and tools[0]["content"] == {"answer": "resolved"}
        else:
            assert event["response"]["status"] == "completed"
            assert api.requests[-1][1]["text"] == "Vack, Tars at three oh five p m."
            check_audio(audio, phone_mode)
            if mode in {"local", *BLOCKED, "ha_error"}:
                assert ("ha" in [p for p, _ in api.requests]) == (mode not in BLOCKED)
                result = api.requests[-2][1]["messages"][-1]["content"]
                if mode == "local":
                    assert result["ok"] and result["speech"] == "Lights on"
                elif mode in BLOCKED:
                    assert f"({mode})" in result["error"]
                    assert result["blocked"] and not result["ok"]
                else:
                    assert result == {"ok": False, "error": "Home Assistant HTTP 503"}
                assert "response.function_call_arguments.done" not in kinds
    assert api.models == (2 if mode == "fallback" else 1)
    return normalize(events), list(api.requests)


async def interrupted_action(client, root, api, mode, interrupt=None):
    api.requests.clear()
    api.mode = mode
    api.waiting.clear()
    api.hold.clear()
    async with client.ws_connect(root + "/v1/realtime") as ws:
        await receive(ws, "session.created")
        await ws.send_json(test_harness.session_update(live=False))
        await receive(ws, "session.updated")
        await ws.send_json({"type": "response.create"})
        await receive(ws, "response.created")
        if interrupt:
            await asyncio.wait_for(api.waiting.wait(), 3)
            if interrupt == "barge":
                await ws.send_json({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(b"*" * 960).decode()})
            else:
                await ws.send_json({"type": "response.cancel"})
        while (event := await receive(ws))["type"] != "response.done":
            pass
        assert event["response"]["status"] == ("cancelled" if interrupt else "failed")
        if interrupt:
            await receive(ws, "response.cancelled")
            api.hold.set()
        if mode == "local_fail":
            assert api.requests[-1][0] == "tts"
        if mode == "local_model_error":
            assert api.requests[-1][0] == "/backup/chat/completions"

        api.mode = "speech"
        await ws.send_json({"type": "conversation.item.create", "item": {
            "type": "message", "role": "user", "content": "What happened?"}})
        await receive(ws, "conversation.item.created")
        await ws.send_json({"type": "response.create"})
        while (event := await receive(ws))["type"] != "response.done":
            pass
        assert event["response"]["status"] == "completed"
        messages = [p["messages"] for path, p in api.requests if path.endswith("/chat/completions")][-1]
        pending = mode == "local_pending"
        ids = ["call_0", "call_1", "call_2"] if pending else ["call_test"]
        assert [m["role"] for m in messages] == ["system", "assistant", *(["tool"] * len(ids)), "user"]
        assert [c["id"] for c in messages[1]["tool_calls"]] == ids
        assert [m["tool_call_id"] for m in messages[2:-1]] == ids
        assert sum(p == "ha" for p, _ in api.requests) == (2 if pending else 1)
        results = [json.loads(m["content"]) for m in messages[2:-1]]
        assert results[0] == {"ok": True, "response_type": "action_done", "speech": "Lights on"}
        if pending:
            assert results[1] == {"ok": False, "error": "outcome unknown, interrupted: check state before repeating"}
            assert results[2] == {"ok": False, "error": "not run"}


async def audio_limit(client, root, api, speaking):
    api.requests.clear()
    api.mode = "noise"
    voice = b"*" * 48000
    async with client.ws_connect(root + "/v1/realtime") as ws:
        async def append(pcm):
            await ws.send_json({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(pcm).decode()})

        await receive(ws, "session.created")
        await ws.send_json(test_harness.session_update(live=not speaking))
        await receive(ws, "session.updated")
        if speaking:
            # Energy VAD has no turn cap. Disable STT for the 349-second upload.
            await append(voice)
            await receive(ws, "input_audio_buffer.speech_started")
            for _ in range(12):
                await append(voice * 29)
            await append(voice)
            stop = await receive(ws, "input_audio_buffer.speech_stopped")
            assert stop["audio_end_ms"] == 349000
            await receive(ws, "input_audio_buffer.committed")
            await receive(ws, "conversation.item.created")
            start = await receive(ws, "input_audio_buffer.speech_started")
            assert start["audio_start_ms"] == 0
            await append(bytes(24000))
            assert (await receive(ws, "input_audio_buffer.speech_stopped"))["audio_end_ms"] == 1000
            await receive(ws, "input_audio_buffer.committed")
            return

        for _ in range(9):
            await append(bytes(40 * 48000))
        # The second turn also checks that commit reset the discarded byte count.
        prefix = b"\x01\x00" * 7200
        for seconds in (360, 0):
            await append(bytes(33600) + prefix + voice + bytes(24000))
            start = await receive(ws, "input_audio_buffer.speech_started")
            assert start["audio_start_ms"] == (seconds + 1) * 1000
            await receive(ws, "input_audio_buffer.speech_stopped")
            await receive(ws, "input_audio_buffer.committed")
            await receive(ws, "conversation.item.created")
            await receive(ws, "conversation.item.input_audio_transcription.completed")
            assert api.requests.pop() == ("wav", wav(prefix + voice + bytes(24000)))


async def cancellation(client, root, api):
    api.waiting.clear()
    api.mode = "wait"
    api.hold.clear()
    async with client.ws_connect(root + "/openai/realtime") as ws:
        await receive(ws, "session.created")
        for raw in ("[", "[]", "null", '"s"', '{"type":"input_audio_buffer.append","audio":4}'):
            await ws.send_str(raw)
            assert (await receive(ws, "error"))["error"]["code"] == "server_error"
        await ws.send_bytes(b"ignored")
        for bad in [
            {"type": "input_audio_buffer.append", "audio": "A"},
            {"type": "conversation.item.create", "item": {"type": "function_call_output"}},
            {"type": "session.update", "session": {"output_audio_format": {"type": "pcm16", "rate": 8000}}},
        ]:
            await ws.send_json(dict(bad, event_id="bad"))
            err = (await receive(ws, "error"))["error"]
            assert err["event_id"] == "bad" and err["code"] == "server_error"
        await ws.send_json({"type": "session.update", "session": {"output_audio_format": "pcm16"}})
        await receive(ws, "session.updated")
        await ws.send_json({"type": "unknown", "event_id": "request"})
        err = (await receive(ws, "error"))["error"]
        assert err["event_id"] == "request" and err["code"] == "unsupported_event"
        await ws.send_json({"type": "response.cancel"})
        assert (await receive(ws))["error"]["code"] == "no_active_response"
        await ws.send_json({"type": "input_audio_buffer.commit"})
        assert (await receive(ws))["item_id"] is None
        await ws.send_json({"type": "input_audio_buffer.clear"})
        await receive(ws, "input_audio_buffer.cleared")
        await ws.send_json({"type": "conversation.item.truncate", "item_id": "test"})
        await receive(ws, "conversation.item.truncated")
        await ws.send_json({"type": "response.create"})
        old = (await receive(ws, "response.created"))["response"]["id"]
        await receive(ws, "response.output_item.added")
        await receive(ws, "response.audio_transcript.delta")
        await receive(ws, "response.audio_transcript.delta")
        await asyncio.wait_for(api.waiting.wait(), 3)
        await ws.send_json({"type": "response.create"})
        assert (await receive(ws))["error"]["code"] == "active_response"
        await ws.send_json({"type": "response.cancel"})
        assert (await receive(ws, "response.done"))["response"]["status"] == "cancelled"
        await receive(ws, "response.cancelled")
        api.hold.set()
        api.mode = "speech"
        await ws.send_json({"type": "response.create"})
        while True:
            event = await receive(ws)
            assert event.get("response_id") != old
            if event["type"] == "response.done":
                assert event["response"]["status"] == "completed"
                break


async def barge(client, root, api, phone_mode):
    api.mode = "long"
    async with client.ws_connect(root + "/v1/realtime?model=test") as ws:
        assert (await receive(ws, "session.created"))["session"]["model"] == "test"
        update = test_harness.session_update(live=False)
        if phone_mode:
            update["session"].update(input_audio_format="ulaw", output_audio_format="ulaw")
        await ws.send_json(update)
        await receive(ws, "session.updated")
        await ws.send_json({"type": "response.create"})
        old = (await receive(ws, "response.created"))["response"]["id"]
        while (event := await receive(ws))["type"] != "response.audio.delta":
            assert event["type"] in {"response.output_item.added", "response.audio_transcript.delta"}
        pcm = AUDIO[:96000]
        data = wire(pcm, phone_mode)
        await ws.send_json({"type": "input_audio_buffer.append",
                            "audio": base64.b64encode(data).decode()})
        while (e := await receive(ws))["type"] != "input_audio_buffer.speech_started":
            assert e["type"] == "response.audio.delta"
        assert (await receive(ws, "response.done"))["response"]["status"] == "cancelled"
        assert (await receive(ws, "response.cancelled"))["response_id"] == old
        await ws.send_json({"type": "input_audio_buffer.clear"})
        await receive(ws, "input_audio_buffer.cleared")
        api.mode = "speech"
        await ws.send_json({"type": "response.create"})
        new = (await receive(ws, "response.created"))["response"]["id"]
        assert new != old
        while True:
            e = await receive(ws)
            if e["type"] == "response.done":
                assert e["response"]["id"] == new and e["response"]["status"] == "completed"
                break
            assert e["response_id"] == new


async def interruption(client, root, api):
    api.mode = "wait"
    api.waiting.clear()
    api.hold.clear()
    ws = await client.ws_connect(root + "/v1/realtime")
    try:
        await receive(ws, "session.created")
        await ws.send_json({"type": "response.create"})
        await asyncio.wait_for(api.waiting.wait(), 5)
        # Simulate a transport loss without a WS close handshake.
        ws._response.connection.transport.abort()
        async with asyncio.timeout(3):
            while not api.pending.is_closing():
                await asyncio.sleep(.01)
        await health(client, root)
    finally:
        api.hold.set()
        await ws.close()


async def manual(client, root, api, phone):
    for mode in ("noise", "stt_error"):
        api.mode = mode
        api.requests.clear()
        async with client.ws_connect(root + "/v1/realtime") as ws:
            await receive(ws, "session.created")
            if phone:
                await ws.send_json({"type": "session.update", "session": {
                    "audio": {"input": {"format": {"type": "audio/pcmu"}}}}})
                await receive(ws, "session.updated")
            await ws.send_json({"type": "input_audio_buffer.append",
                                "audio": base64.b64encode(wire(bytes(960), phone)).decode()})
            await ws.send_json({"type": "input_audio_buffer.commit", "event_id": "manual"})
            item = (await receive(ws, "input_audio_buffer.committed"))["item_id"]
            if mode == "noise":
                assert (await receive(ws, "conversation.item.created"))["item_id"] == item
                transcript = await receive(ws, "conversation.item.input_audio_transcription.completed")
                assert transcript["transcript"] == "Thank you!" and transcript["item_id"] == item
            else:
                err = (await receive(ws, "error"))["error"]
                assert err["code"] == "server_error" and err["event_id"] == "manual"
            await ws.send_json({"type": "input_audio_buffer.commit"})
            assert (await receive(ws, "input_audio_buffer.committed"))["item_id"] is None
            assert api.requests == [("wav", wav(bytes(960)))]


async def load(client, root, api, pid, phone):
    api.mode = "load"
    api.requests.clear()
    data = base64.b64encode(wire(AUDIO[:96000] + bytes(48000), phone)).decode()
    memory, latencies = [], []
    sessions = set()

    async def turn(index, barrier):
        label = "Client " + chr(97 + index)
        async with client.ws_connect(root + "/v1/realtime") as ws:
            sid = (await receive(ws, "session.created"))["session"]["id"]
            assert sid not in sessions
            sessions.add(sid)
            update = test_harness.session_update(live=True)
            update["session"]["instructions"] = label
            if phone:
                update["session"].update(input_audio_format="ulaw", output_audio_format="ulaw")
            await ws.send_json(update)
            await receive(ws, "session.updated")
            await barrier.wait()
            start = time.monotonic()
            await ws.send_json({"type": "input_audio_buffer.append", "audio": data})
            audio = bytearray()
            transcript = ""
            response = None
            while True:
                event = await receive(ws)
                kind = event["type"]
                assert kind != "error"
                if kind == "response.created":
                    response = event["response"]["id"]
                    memory.append(rss(pid))
                if "response_id" in event:
                    assert event["response_id"] == response
                if kind == "response.audio.delta":
                    audio.extend(base64.b64decode(event["delta"], validate=True))
                if kind == "response.audio_transcript.delta":
                    transcript += event["delta"]
                if kind == "response.done":
                    latencies.append((time.monotonic()-start)*1000)
                    assert event["response"]["id"] == response
                    assert event["response"]["status"] == "completed"
                    break
            check_audio(audio, phone)
            assert transcript == label + ".", transcript

    start = time.monotonic()
    async with asyncio.timeout(45):
        for batch in range(5):
            barrier = asyncio.Barrier(4)
            async with asyncio.TaskGroup() as group:
                for i in range(4):
                    group.create_task(turn(batch*4+i, barrier))
    elapsed = time.monotonic()-start
    assert len(api.requests) == 60 and len(sessions) == 20
    return dict(load_mib=max(memory), p50_ms=statistics.median(latencies),
                p95_ms=sorted(latencies)[18], turns_s=20/elapsed)


# Each backend failure must name its cause. Python has its own log format.
CAUSES = ('event="speech input" cause="http 503"', 'response failed session=', 'cause="http 503"',
          'primary LLM failed before first event cause="http 503", using fallback',
          "rejected: 32 sessions are already open")


async def capacity(client, root):
    """The session limit answers 503 and frees a slot as soon as one client leaves."""
    sockets = []
    try:
        for _ in range(32):
            sockets.append(await client.ws_connect(root + "/v1/realtime"))
            await receive(sockets[-1], "session.created")
        try:
            await client.ws_connect(root + "/v1/realtime")
        except aiohttp.WSServerHandshakeError as exc:
            assert exc.status == 503
        else:
            raise AssertionError("session limit missing")
        # A client that vanishes without a close frame must release its slot too.
        sockets.pop()._writer.transport.abort()
        for _ in range(50):
            try:
                sockets.append(await client.ws_connect(root + "/v1/realtime"))
                break
            except aiohttp.WSServerHandshakeError:
                await asyncio.sleep(.02)
        else:
            raise AssertionError("session slot was not released")
        await receive(sockets[-1], "session.created")
    finally:
        for ws in sockets:
            await ws.close()
    await health(client, root)


async def profile(impl, phone, url, api, reference):
    label = "phone" if phone else "talk"
    golden = json.loads(Path(__file__).with_name("golden.json").read_text())[label]
    measurements = []
    api.hints = False

    async def drain(client, root, proc):
        # Stop accepting connections while preserving an upgraded socket
        # whose reply hasn't reached the client yet.
        api.mode = "wait"
        api.waiting.clear()
        api.hold.clear()
        async with client.ws_connect(root + "/v1/realtime") as ws:
            await receive(ws, "session.created")
            if phone:
                await ws.send_json({"type": "session.update", "session": {"output_audio_format": "ulaw"}})
                await receive(ws, "session.updated")
            await ws.send_json({"type": "response.create"})
            await asyncio.wait_for(api.waiting.wait(), 5)
            start = time.monotonic()
            proc.terminate()
            async with asyncio.timeout(3):
                while root in listeners():
                    await asyncio.sleep(.005)
            api.hold.set()
            audio = bytearray()
            while True:
                event = await receive(ws)
                if event["type"] == "response.audio.delta":
                    audio.extend(base64.b64decode(event["delta"], validate=True))
                if event["type"] == "response.done":
                    assert event["response"]["status"] == "completed"
                    break
            check_audio(audio, phone)
        print(impl, label, "SIGTERM in-flight reply pass")
        return start

    for run in range(4):
        async with service(impl, url, phone, drain=drain if run == 1 else None,
                           logged=CAUSES if run == 0 else ()) as (client, root, pid, stats):
            if run == 1:
                active = stats
            else:
                measurements.append(stats)
            if run:
                continue
            for path, status in (("/status", 404), ("/other", 404), ("/v1/realtime", 400)):
                async with client.get(root + path) as res:
                    assert res.status == status, (path, res.status)
            async with client.post(root + "/healthz") as res:
                assert res.status == 405
            if not phone:
                # Run the original offline PCM smoke client against this listener too.
                args = argparse.Namespace(url=root + "/v1/realtime", live=False,
                                          chunk_delay=.002, timeout=8)
                with redirect_stdout(io.StringIO()):
                    await test_harness.run(args)
                print(impl, label, "original smoke pass")
            await cancellation(client, root, api)
            await barge(client, root, api, phone)
            await interruption(client, root, api)
            await manual(client, root, api, phone)
            if impl == "rust":
                await capacity(client, root)
            print(impl, label, "health errors cancel barge disconnect noise STT pass")
            for mode in ("speech", "cap", "raw", "local", *BLOCKED, "ha_error",
                         "tool", "fallback", "partial", "fail"):
                result = await dialogue(client, root, api, mode, phone)
                key = label, mode
                digest = hashlib.sha256(json.dumps(
                    result, sort_keys=True, default=lambda blob: hashlib.sha256(blob).hexdigest()
                ).encode()).hexdigest()
                expected = reference.setdefault(key, result)
                for part, (a, b) in enumerate(zip(expected, result, strict=True)):
                    assert len(a) == len(b), (key, part, len(a), len(b))
                    for i, (x, y) in enumerate(zip(a, b)):
                        assert x == y, (key, part, i, str(x)[:500], str(y)[:500])
                assert digest == golden[mode], (key, "BEFORE golden mismatch", digest)
                print(impl, label, mode, "pass")
            assert set(golden) == {mode for profile, mode in reference if profile == label}
            perf = await load(client, root, api, pid, phone)
            await health(client, root)
            assert not api.errors
    api.hints = True
    async with service(impl, url, phone, hints=True) as (client, root, _, _):
        result = await dialogue(client, root, api, "speech", phone)
        assert result == reference[label, "speech"]
        assert not api.errors
        print(impl, label, "positive and negative audio hints pass")
    perf["active_term_ms"] = active["term_ms"]
    perf.update({k: statistics.median(m[k] for m in measurements) for k in measurements[0]})
    print(impl, label, "20 turns at concurrency 4 and 5 SIGTERM exits pass",
          json.dumps({k: round(v, 2) for k, v in perf.items()}))
    return perf


async def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["python", "rust", "both", "regressions"], default="both")
    args = parser.parse_args()
    api = Backends()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", api.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, HOST, 0).start()
    url = f"http://{HOST}:{runner.addresses[0][1]}"
    try:
        reference = {}
        results = {}
        for impl in (("python", "rust") if args.mode == "both" else (args.mode,)):
            if impl in {"rust", "regressions"}:
                async with service(impl, url, False, energy=True) as (client, root, _, _):
                    api.hints = False
                    await interrupted_action(client, root, api, "local_fail")
                    await interrupted_action(client, root, api, "local_model_error")
                    for interrupt in ("cancel", "barge"):
                        await interrupted_action(client, root, api, "local_wait", interrupt)
                        await interrupted_action(client, root, api, "local_pending", interrupt)
                    for speaking in (False, True):
                        await audio_limit(client, root, api, speaking)
                    assert not api.errors
                    api.mode = "speech"
                    print(impl, "interrupted local action history and audio limit pass")
                if impl == "regressions":
                    continue
            for phone in (False, True):
                results[impl, phone] = await profile(impl, phone, url, api, reference)
        if args.mode == "both":
            print("profile metric Python Rust")
            for phone, label in ((False, "talk"), (True, "phone")):
                for metric, before in results["python", phone].items():
                    after = results["rust", phone][metric]
                    better = after >= before if metric == "turns_s" else after <= before
                    print(label, metric, round(before, 2), round(after, 2),
                          "improved" if better else "regressed")
    finally:
        api.hold.set()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
