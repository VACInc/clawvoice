#!/usr/bin/env python3
"""Offline/live smoke harness for the TARS realtime shim."""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import sys
import time
import wave
from pathlib import Path
from typing import Any

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RATE = 24000
CHUNK_MS = 20


def synthetic_utterance() -> list[bytes]:
    # Real speech: the Silero VAD (default) ignores tones, so a sine never opens a turn.
    with wave.open(str(ROOT / "tests" / "fixtures" / "speech_24k.wav")) as w:
        speech = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    samples: list[np.ndarray] = []
    samples.append(np.zeros(int(RATE * 0.20), dtype=np.int16))
    samples.append(speech)
    samples.append(np.zeros(int(RATE * 0.85), dtype=np.int16))
    pcm = np.concatenate(samples).astype("<i2").tobytes()
    chunk_bytes = int(RATE * CHUNK_MS / 1000) * 2
    return [pcm[i : i + chunk_bytes] for i in range(0, len(pcm), chunk_bytes)]


def session_update(*, live: bool) -> dict[str, Any]:
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "model": "tars-realtime-shim",
            "instructions": "You are a concise local voice assistant. If audio is unclear, say so briefly.",
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": RATE},
                    "transcription": {"model": "whisper-1"} if live else None,
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.45,
                        "prefix_padding_ms": 100,
                        "silence_duration_ms": 500,
                        "create_response": live,
                        "interrupt_response": True,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": RATE},
                    "voice": "tars.wav",
                },
            },
            "tools": [
                {
                    "type": "function",
                    "name": "dummy_lookup",
                    "description": "Dummy harness tool; do not call unless explicitly asked.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                }
            ],
            "tool_choice": "auto",
        },
    }


async def recv_loop(ws: aiohttp.ClientWebSocketResponse, events: list[dict[str, Any]], audio: bytearray) -> None:
    while True:
        msg = await ws.receive()
        if msg.type in {aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR}:
            return
        if msg.type != aiohttp.WSMsgType.TEXT:
            continue
        event = json.loads(msg.data)
        events.append(event)
        etype = event.get("type")
        print(f"< {etype}")
        if etype == "response.audio.delta" and isinstance(event.get("delta"), str):
            audio.extend(base64.b64decode(event["delta"]))


async def wait_for(events: list[dict[str, Any]], wanted: set[str], timeout: float) -> set[str]:
    deadline = time.monotonic() + timeout
    seen: set[str] = set()
    while time.monotonic() < deadline:
        seen = {str(event.get("type")) for event in events}
        if wanted.issubset(seen):
            return seen
        await asyncio.sleep(0.05)
    return seen


async def run(args: argparse.Namespace) -> None:
    events: list[dict[str, Any]] = []
    reply_audio = bytearray()
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(args.url, headers={"Authorization": "Bearer harness-local"}) as ws:
            receiver = asyncio.create_task(recv_loop(ws, events, reply_audio))
            print("> session.update")
            await ws.send_json(session_update(live=args.live))
            seen = await wait_for(events, {"session.updated"}, 5)
            if "session.updated" not in seen:
                raise SystemExit("session.updated not received")

            for chunk in synthetic_utterance():
                await ws.send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(chunk).decode("ascii"),
                    }
                )
                await asyncio.sleep(args.chunk_delay)

            wanted = {"input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"}
            seen = await wait_for(events, wanted, args.timeout)
            missing = wanted - seen
            if missing:
                raise SystemExit(f"missing expected events: {sorted(missing)}")

            if args.live:
                await wait_for(events, {"response.done"}, args.live_timeout)
                if reply_audio:
                    from pipeline import pcm16_to_wav

                    out = Path("/tmp") / f"tars-realtime-shim-reply-{int(time.time())}.wav"
                    out.write_bytes(pcm16_to_wav(bytes(reply_audio), RATE))
                    print(f"saved reply audio: {out}")
                else:
                    print("live run completed without reply audio")

            receiver.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await receiver


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="ws://127.0.0.1:8820/v1/realtime?model=tars-realtime-shim")
    parser.add_argument("--live", action="store_true", help="enable STT/LLM/TTS and save returned audio to /tmp")
    parser.add_argument("--timeout", type=float, default=8.0)
    parser.add_argument("--live-timeout", type=float, default=45.0)
    parser.add_argument("--chunk-delay", type=float, default=0.002)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
