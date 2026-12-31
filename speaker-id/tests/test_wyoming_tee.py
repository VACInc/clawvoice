from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Optional

import pytest
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.asr import Transcribe
from wyoming.event import Event, async_read_event, async_write_event

from wyoming_tee.dispatch import IdentityDispatcher, Utterance
from wyoming_tee.proxy import ConnectionTee, TeeProxy

from .helpers import tee_config


class MemoryWriter:
    def __init__(self):
        self.data = bytearray()
        self.eof = False
        self.closed = False

    def write(self, data: bytes) -> None:
        self.data.extend(data)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    async def drain(self) -> None:
        await asyncio.sleep(0)

    def can_write_eof(self) -> bool:
        return True

    def write_eof(self) -> None:
        self.eof = True

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        pass


def memory_reader(data: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    reader.feed_eof()
    return reader


def exact_transcript_frame(text: str = "bytes stay exact") -> bytes:
    data = json.dumps({"text": text}, separators=(",", ":")).encode()
    # Deliberate key order and whitespace prove the tee did not reserialize it.
    header = (
        b'{ "payload_length": 0, "type": "transcript", "data_length": '
        + str(len(data)).encode()
        + b', "version": "1.10.0" }\n'
    )
    return header + data


async def utterance_wire_bytes(pcm: bytes) -> bytes:
    writer = MemoryWriter()
    await async_write_event(Transcribe(language="en").event(), writer)
    await async_write_event(AudioStart(rate=16000, width=2, channels=1).event(), writer)
    await async_write_event(
        AudioChunk(rate=16000, width=2, channels=1, audio=pcm).event(), writer
    )
    await async_write_event(AudioStop().event(), writer)
    return bytes(writer.data)


class RecordingDispatcher:
    def __init__(self):
        self.calls: list[tuple[Utterance, str, float, str]] = []
        self.called = asyncio.Event()

    async def process(
        self,
        utterance: Utterance,
        *,
        device_id: str,
        utterance_ts: float,
        capture_user: str = "",
    ) -> None:
        self.calls.append((utterance, device_id, utterance_ts, capture_user))
        self.called.set()

    async def close(self) -> None:
        pass


@pytest.mark.asyncio
async def test_loopback_transcript_wire_bytes_are_identical_with_tee() -> None:
    pcm = (b"\x01\x00\xff\xff") * 800
    client_wire = await utterance_wire_bytes(pcm)
    expected_transcript = exact_transcript_frame()
    dispatcher = RecordingDispatcher()
    proxy = TeeProxy(tee_config(10300), dispatcher)

    # Client -> tee -> STT: exact input frames are forwarded while the tee observes
    # the Wyoming audio events and dispatches a copy.
    stt_input = MemoryWriter()
    await proxy._relay_client_to_stt(
        memory_reader(client_wire), stt_input, ConnectionTee(proxy)
    )
    await asyncio.wait_for(dispatcher.called.wait(), timeout=1.0)
    assert bytes(stt_input.data) == client_wire

    parsed_types = []
    parsed_reader = memory_reader(bytes(stt_input.data))
    while True:
        event = await async_read_event(parsed_reader)
        if event is None:
            break
        parsed_types.append(event.type)

    # STT -> tee -> client: response bytes are copied as an opaque stream.
    client_output = MemoryWriter()
    await proxy._relay_stt_to_client(memory_reader(expected_transcript), client_output)
    await proxy.close()

    assert bytes(client_output.data) == expected_transcript
    assert parsed_types == [
        "transcribe",
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]
    assert dispatcher.calls[0][0].pcm == pcm
    assert dispatcher.calls[0][1] == "test-satellite"


class FakeResponse:
    def __init__(
        self,
        status: int,
        *,
        json_value: Optional[dict[str, Any]] = None,
        entered: Optional[asyncio.Event] = None,
        release: Optional[asyncio.Event] = None,
    ):
        self.status = status
        self.headers: dict[str, str] = {}
        self.json_value = json_value
        self.entered = entered
        self.release = release

    async def __aenter__(self) -> "FakeResponse":
        if self.entered is not None:
            self.entered.set()
        if self.release is not None:
            await self.release.wait()
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        pass

    async def read(self) -> bytes:
        return b""

    async def json(self, content_type=None) -> dict[str, Any]:
        assert self.json_value is not None
        return self.json_value


class FakeHttpSession:
    def __init__(self):
        self.ha_entered = asyncio.Event()
        self.release_ha = asyncio.Event()
        self.ha_succeeded = asyncio.Event()
        self.stamps: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs):
        if url.endswith("/identify"):
            return FakeResponse(
                200,
                json_value={
                    "user_id": "owner",
                    "confidence": 0.93,
                    "model": "fake",
                    "ms": 1.0,
                    "enforced": True,
                },
            )
        stamp = dict(kwargs["json"])
        self.stamps.append(stamp)
        if len(self.stamps) == 1:
            return FakeResponse(503, entered=self.ha_entered, release=self.release_ha)
        self.ha_succeeded.set()
        return FakeResponse(200)


@pytest.mark.asyncio
async def test_webhook_retries_while_transcript_path_remains_unblocked(monkeypatch) -> None:
    monkeypatch.setattr(time, "time", lambda: 1234.0)
    real_sleep = asyncio.sleep

    async def yield_only(_delay):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", yield_only)
    expected = exact_transcript_frame("retry proof")
    fake_session = FakeHttpSession()
    config = tee_config(
        10300,
        embed_url="http://embed.test/identify",
        ha_webhook_url="http://ha.test/hook",
        webhook_retry_base_seconds=0.001,
        webhook_retry_max_seconds=0.001,
    )
    dispatcher = IdentityDispatcher(config, session=fake_session)  # type: ignore[arg-type]
    proxy = TeeProxy(config, dispatcher)
    pcm = (b"\x02\x00") * 1600

    # The stop frame schedules identity work; the relay itself completes without
    # awaiting embed or webhook I/O.
    original_to_thread = asyncio.to_thread

    async def inline_to_thread(function, *args, **kwargs):
        return function(*args, **kwargs)

    # The execution sandbox cannot shut down executor threads. Production uses
    # the real asyncio.to_thread path tested structurally above.
    asyncio.to_thread = inline_to_thread  # type: ignore[assignment]
    try:
        stt_input = MemoryWriter()
        await proxy._relay_client_to_stt(
            memory_reader(await utterance_wire_bytes(pcm)),
            stt_input,
            ConnectionTee(proxy),
        )
        await asyncio.wait_for(fake_session.ha_entered.wait(), timeout=1.0)

        client_output = MemoryWriter()
        await asyncio.wait_for(
            proxy._relay_stt_to_client(memory_reader(expected), client_output),
            timeout=0.1,
        )
        assert bytes(client_output.data) == expected
        assert not fake_session.release_ha.is_set()

        fake_session.release_ha.set()
        await asyncio.wait_for(fake_session.ha_succeeded.wait(), timeout=1.0)
        await proxy.close()
    finally:
        asyncio.to_thread = original_to_thread  # type: ignore[assignment]

    assert len(fake_session.stamps) == 2
    assert fake_session.stamps[0] == fake_session.stamps[1]
    stamp = fake_session.stamps[-1]
    assert stamp["device_id"] == "test-satellite"
    assert stamp["user_id"] == "owner"
    assert stamp["confidence"] == pytest.approx(0.93)
    assert stamp["enforced"] is False
    assert stamp["ts"] == 1234.0


class ScoringDispatcher(RecordingDispatcher):
    """Reports `result` through on_result; None means the scorer gave nothing."""

    def __init__(self, result, delay: float = 0.0):
        super().__init__()
        self.result = result
        self.delay = delay
        self.asked: list[bool] = []

    async def process(self, utterance, *, on_result=None, **kwargs) -> None:
        self.asked.append(on_result is not None)
        await asyncio.sleep(self.delay)
        if on_result is not None and self.result is not None:
            on_result(self.result)


class PeerWriter(MemoryWriter):
    def __init__(self, peer: str = "127.0.0.1"):
        super().__init__()
        self.peer = peer

    def get_extra_info(self, name):
        return (self.peer, 4000) if name == "peername" else None


async def _spoken_turn(result, *, context=None, peer="127.0.0.1", delay=0.0, clients=("missing.test", "ha.test"), **config):
    """One turn through both relay directions. Returns the client bytes after the transcript."""
    async def resolve(host, _port):
        if host != "ha.test":
            raise OSError("no such host")
        return [(2, 1, 6, "", ("127.0.0.1", 0))]

    asyncio.get_running_loop().getaddrinfo = resolve  # type: ignore[method-assign]
    dispatcher = ScoringDispatcher(result, delay)
    proxy = TeeProxy(tee_config(10300, identity_clients=clients, **config), dispatcher)
    tee = ConnectionTee(proxy)
    ask = MemoryWriter()
    await async_write_event(Event("transcribe", {"language": "en", "context": context} if context else {}), ask)
    wire = bytes(ask.data) + (await utterance_wire_bytes(b"\x01\x00" * 800)).split(b"\n", 1)[1][len(b'{"language": "en"}'):]
    stt_input, client = MemoryWriter(), PeerWriter(peer)
    await proxy._relay_client_to_stt(memory_reader(wire), stt_input, tee)
    assert bytes(stt_input.data) == wire
    transcript = exact_transcript_frame()
    await proxy._relay_stt_to_client(memory_reader(transcript), client, tee)
    await proxy.close()
    assert bytes(client.data).startswith(transcript)
    assert client.eof
    return bytes(client.data)[len(transcript):], dispatcher


SCORES = {"user": "owner", "score": 0.7, "lowest_window": 0.6, "speech_ms": 1500.0}


@pytest.mark.asyncio
async def test_voice_result_follows_the_transcript_only_when_asked() -> None:
    extra, dispatcher = await _spoken_turn(SCORES, context={"speaker": True}, delay=0.01)
    event = await async_read_event(memory_reader(extra))
    assert (event.type, event.data) == ("speaker", SCORES)
    assert dispatcher.asked == [True]
    for context in (None, {"speaker": 1}, {"speaker": "true"}, {"other": True}):
        extra, dispatcher = await _spoken_turn(SCORES, context=context)
        assert extra == b""
        assert dispatcher.asked == [False]


@pytest.mark.asyncio
async def test_no_voice_result_when_scoring_fails_or_is_too_slow() -> None:
    asked = {"speaker": True}
    assert (await _spoken_turn(None, context=asked))[0] == b""
    extra, _ = await _spoken_turn(SCORES, context=asked, delay=0.3, identify_timeout_seconds=0.05)
    assert extra == b""


@pytest.mark.asyncio
async def test_scores_go_only_to_listed_hosts() -> None:
    asked = {"speaker": True}
    assert (await _spoken_turn(SCORES, context=asked, clients=()))[0] == b""
    assert (await _spoken_turn(SCORES, context=asked, peer="192.0.2.9"))[0] == b""


@pytest.mark.asyncio
async def test_request_does_not_leak_into_the_next_turn() -> None:
    proxy = TeeProxy(tee_config(10300), ScoringDispatcher(SCORES))
    tee = ConnectionTee(proxy)
    tee.observe(Event("transcribe", {"context": {"speaker": True}}))
    tee.observe(AudioChunk(rate=16000, width=2, channels=1, audio=b"\x01\x00").event())
    tee.observe(AudioStop().event())
    assert tee.identity is not None
    tee.observe(Event("transcribe", {}))
    assert tee.identity is None
    assert tee.wants_identity is False
    await proxy.close()


@pytest.mark.asyncio
async def test_dispatcher_reports_scores_before_the_webhook(monkeypatch) -> None:
    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    body = {"user_id": "unknown", "candidate_user_id": "owner", "status": "uncertain", "confidence": 0.65,
            "margin": 0.12, "top2": [{"user_id": "owner", "score": 0.65}, {"user_id": "member", "score": 0.53}],
            "lowest_window": 0.55, "lowest_piece": 0.4, "unscored_ms": 0.0,
            "vad": {"enabled": True, "speech_ms": 1400.0}}
    seen: list[Any] = []

    class Session:
        def post(self, url, **kwargs):
            if url.endswith("/identify"):
                seen.append(kwargs["params"])
                return FakeResponse(200, json_value=body)
            seen.append("webhook")
            return FakeResponse(200)

    dispatcher = IdentityDispatcher(tee_config(1, ha_webhook_url="http://ha.test/hook"), session=Session())  # type: ignore[arg-type]
    turn = dict(device_id="sat", utterance_ts=1.0)
    utterance = Utterance((b"\x01\x00",), 16000, 2, 1)
    await dispatcher.process(utterance, on_result=seen.append, **turn)
    expected = {"user": "owner", "user_id": "unknown", "status": "uncertain", "score": 0.65,
                "margin": 0.12, "top2": [{"user_id": "owner", "score": 0.65}, {"user_id": "member", "score": 0.53}],
                "lowest_window": 0.55, "lowest_piece": 0.4, "speech_ms": 1400.0,
                "unscored_ms": 0.0}
    assert seen == [{"device_id": "sat", "windows": "1"}, expected, "webhook"]

    # Untrimmed length is not speech length, so it is not reported as such.
    seen.clear()
    body["vad"]["enabled"] = False
    await dispatcher.process(utterance, on_result=seen.append, **turn)
    assert seen[1]["speech_ms"] is None

    seen.clear()
    await dispatcher.process(utterance, **turn)
    assert seen == [{"device_id": "sat"}, "webhook"]
