#!/usr/bin/env python3
"""HA voice route: the Wyoming bridge hands HA the name-fixed transcript.

Inputs are real Parakeet :31411 output from the 2026-11-02 HA route probe
(Chatterbox speech resampled to 16 kHz, the format HA's Wyoming stream
carries). The HTTP call is faked; no network, no live STT.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from wyoming.asr import Transcript  # noqa: E402
from wyoming.audio import AudioChunk, AudioStart, AudioStop  # noqa: E402
from wyoming.error import Error  # noqa: E402

import bridge  # noqa: E402  (finds the shared names.py in tars-realtime-shim)
import names  # noqa: E402

assert Path(names.__file__).resolve() == HERE.parents[2] / "tars-realtime-shim" / "names.py"

HEARD = {
    "Hey Taris, turn on the kitchen lights.": "Hey TARS, turn on the kitchen lights.",
    "Thanks, Tarz.": "Thanks, TARS.",
    "Good morning, Tarz.": "Good morning, TARS.",
    "Hey, Tars, turn on the kitchen lights.": "Hey, TARS, turn on the kitchen lights.",
    "The stars are bright tonight, Taras.": "The stars are bright tonight, TARS.",
    "Hey Taurus, what time is it?": "Hey TARS, what time is it?",
    # Real words outside an address stay.
    "I love looking at the stars at night.": "I love looking at the stars at night.",
    "Give it five stars!": "Give it five stars!",
}


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.status = 200
        self._text = text

    async def json(self):
        return {"text": self._text}

    async def text(self):
        return ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class FakeSession:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def post(self, url, data=None, timeout=None):
        self.calls += 1
        return FakeResponse(self.text)


class Reader:
    async def readline(self):
        return b""


class Writer:
    def write(self, data):
        pass

    def writelines(self, data):
        pass

    async def drain(self):
        pass

    def close(self):
        pass


async def run_turn_events(heard: str) -> list:
    session = FakeSession(heard)
    handler = bridge.BridgeHandler(
        Reader(), Writer(), http_url="http://stt.invalid/v1/audio/transcriptions",
        model_name="parakeet-tdt-0.6b-v2", session=session, timeout=5.0,
    )
    sent = []

    async def write_event(event):
        sent.append(event)

    handler.write_event = write_event
    assert await handler.handle_event(AudioStart(rate=16000, width=2, channels=1).event())
    assert await handler.handle_event(AudioChunk(rate=16000, width=2, channels=1, audio=b"\x00\x01" * 800).event())
    assert await handler.handle_event(AudioStop().event())
    assert session.calls == 1
    assert not handler.audio
    return sent


async def run_turn(heard: str) -> str:
    sent = await run_turn_events(heard)
    transcripts = [Transcript.from_event(e).text for e in sent if Transcript.is_type(e.type)]
    assert len(transcripts) == 1, sent
    return transcripts[0]


class BridgeNameFixTests(unittest.TestCase):
    def test_ha_gets_tars(self):
        for heard, want in HEARD.items():
            with self.subTest(heard=heard):
                self.assertEqual(asyncio.run(run_turn(heard)), want)

    def test_unknown_event_keeps_stream_open(self):
        handler = bridge.BridgeHandler(Reader(), Writer(), http_url="unused", model_name="fixture",
                                       session=FakeSession("unused"), timeout=5)
        self.assertIs(asyncio.run(handler.handle_event(bridge.Event(type="extension"))), True)

    def test_failed_delivery_resets_audio(self):
        async def exercise():
            handler = bridge.BridgeHandler(Reader(), Writer(), http_url="unused", model_name="fixture",
                                           session=FakeSession("hello"), timeout=5)
            handler.audio.extend(bytes(100))
            handler.write_event = mock.AsyncMock(side_effect=OSError("closed"))
            with self.assertRaises(OSError):
                await handler.handle_event(AudioStop().event())
            self.assertFalse(handler.audio)
        asyncio.run(exercise())

    def assert_error_event(self, logged):
        with self.assertLogs(level="ERROR") as logs:
            sent = asyncio.run(run_turn_events("ignored"))
        self.assertEqual([e.type for e in sent], ["error"])
        self.assertTrue(Error.from_event(sent[0]).text)
        self.assertIn(logged, logs.output[-1])

    def test_invalid_responses_reach_ha_as_errors(self):
        for data in ([], {}, {"text": 42}, {"text": None}):
            with self.subTest(data=data), mock.patch.object(FakeResponse, "json", return_value=data):
                self.assert_error_event("missing a text string")
        with mock.patch.object(FakeResponse, "json", side_effect=ValueError("invalid JSON")):
            self.assert_error_event("invalid JSON")

    def test_recognizer_outage_reaches_ha_as_an_error(self):
        for failure in (ConnectionRefusedError("refused"), asyncio.TimeoutError()):
            with self.subTest(failure=failure), \
                    mock.patch.object(FakeResponse, "__aenter__", side_effect=failure):
                self.assert_error_event("STT HTTP request failed: " + type(failure).__name__)
        with mock.patch.object(FakeResponse, "__aenter__", return_value=mock.Mock(
                status=503, text=mock.AsyncMock(return_value="loading"))):
            self.assert_error_event("STT HTTP 503: loading")

    def test_hearing_nothing_is_still_an_empty_transcript(self):
        self.assertEqual(asyncio.run(run_turn("  ")), "")

        async def no_audio():
            handler = bridge.BridgeHandler(Reader(), Writer(), http_url="unused", model_name="fixture",
                                           session=FakeSession("unused"), timeout=5)
            handler.write_event = mock.AsyncMock()
            await handler.handle_event(AudioStop().event())
            return handler.write_event.await_args.args[0]
        self.assertEqual(Transcript.from_event(asyncio.run(no_audio())).text, "")

    def test_elapsed_time_from_request_start(self):
        with mock.patch.object(bridge.time, "perf_counter", side_effect=[7, 7.125]), \
                self.assertLogs(level="INFO") as logs:
            self.assertEqual(asyncio.run(run_turn("hello")), "hello")
        self.assertTrue(logs.output[-1].endswith("0.05s audio in 0.125s: 'hello'"), logs.output[-1])

    def test_kill_switch(self):
        clean = {k: v for k, v in os.environ.items() if k not in ("TARS_NAME_FIX", "RTSHIM_NAME_FIX")}
        try:
            with mock.patch.dict(os.environ, {**clean, "TARS_NAME_FIX": "0"}, clear=True):
                importlib.reload(names)
                importlib.reload(bridge)
                self.assertEqual(asyncio.run(run_turn("Thanks, Tarz.")), "Thanks, Tarz.")
        finally:
            importlib.reload(names)
            importlib.reload(bridge)
        self.assertEqual(asyncio.run(run_turn("Thanks, Tarz.")), "Thanks, TARS.")


if __name__ == "__main__":
    unittest.main()
