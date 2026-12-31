#!/usr/bin/env python3
"""Hermetic late-callback race tests for the Talk (PCM16) response path.

After a barge-in cancels response A and response B starts at once, nothing
belonging to A may reach the client once B's response.created is out: no
audio, transcript, or done events. Also covers a TTS stream that is still
mid-chunk when cancelled. No live STT, LLM, TTS, or websocket client.
"""

from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tests.net_guard as net_guard

net_guard.install()


def setUpModule():
    net_guard.install()


os.environ["RTSHIM_VAD"] = "energy"

from aiohttp.test_utils import make_mocked_request  # noqa: E402

from server import RealtimeSession  # noqa: E402

CHUNK = b"\x10\x00" * 2400  # 50 ms of PCM16 at 24 kHz


class RecordingWS:
    def __init__(self) -> None:
        self.closed = False
        self.sent: list[dict] = []

    async def send_json(self, event: dict) -> None:
        self.sent.append(event)


def response_of(event: dict) -> str | None:
    if "response_id" in event:
        return event["response_id"]
    resp = event.get("response")
    if isinstance(resp, dict):
        return resp.get("id")
    return None


async def talk_session(ws: RecordingWS) -> RealtimeSession:
    session = RealtimeSession(make_mocked_request("GET", "/v1/realtime?model=tars-local"), ws)
    ws.sent.clear()
    return session


class LateCallbackTests(unittest.TestCase):
    def run_race(self, tts, *, cancel_after: float) -> tuple[list[dict], str, str]:
        async def scenario():
            ws = RecordingWS()
            session = await talk_session(ws)
            try:
                async def fake_chat(messages, tools=None):
                    yield {"type": "content", "text": "First sentence here. Second sentence here."}
                    await asyncio.sleep(0.05)
                    yield {"type": "content", "text": " Third sentence here."}

                session.pipeline.stream_tts_pcm = tts
                session.pipeline.stream_chat = fake_chat
                await session.start_response()
                first = session.active_response_id
                await asyncio.sleep(cancel_after)
                await session.cancel_active("barge_in", emit_no_active_error=False)
                await session.start_response()
                second = session.active_response_id
                self.assertNotEqual(first, second)
                await asyncio.wait_for(session.active_task, timeout=5)
                await asyncio.sleep(0.2)  # let any straggler from A surface
                return ws.sent, first, second
            finally:
                await session.close()

        return asyncio.run(scenario())

    def assert_no_stale_events(self, events: list[dict], first: str, second: str) -> None:
        created = [
            i for i, e in enumerate(events)
            if e.get("type") == "response.created" and response_of(e) == second
        ]
        self.assertEqual(len(created), 1, [e.get("type") for e in events])
        late = [e.get("type") for e in events[created[0]:] if response_of(e) == first]
        self.assertEqual(late, [], "events from the cancelled response arrived after the next one started")
        first_types = [e.get("type") for e in events if response_of(e) == first]
        self.assertIn("response.cancelled", first_types)
        done = [e for e in events if e.get("type") == "response.done" and response_of(e) == second]
        self.assertEqual(len(done), 1)

    def test_barge_in_mid_audio_then_new_response_gets_no_stale_events(self):
        async def steady_tts(text):
            for _ in range(20):
                await asyncio.sleep(0.01)
                yield CHUNK

        events, first, second = self.run_race(steady_tts, cancel_after=0.15)
        self.assertTrue(any(e.get("type", "").endswith("audio.delta") and response_of(e) == first for e in events))
        self.assert_no_stale_events(events, first, second)

    def test_cancel_while_tts_is_blocked_before_first_chunk(self):
        async def slow_first_chunk(text):
            await asyncio.sleep(0.3)
            yield CHUNK

        events, first, second = self.run_race(slow_first_chunk, cancel_after=0.05)
        self.assert_no_stale_events(events, first, second)

    def test_tts_that_swallows_one_cancel_still_cannot_leak(self):
        async def stubborn_tts(text):
            try:
                await asyncio.sleep(0.3)
            except asyncio.CancelledError:
                yield CHUNK  # misbehaving backend emits one more chunk after cancel
                return
            yield CHUNK

        events, first, second = self.run_race(stubborn_tts, cancel_after=0.05)
        self.assert_no_stale_events(events, first, second)


if __name__ == "__main__":
    unittest.main()
