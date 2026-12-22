#!/usr/bin/env python3
"""VAD regression: real speech opens a turn; breaths, sniffs, clicks, and room noise do not.

Run: .venv/bin/python tests/test_vad.py
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server import is_noise_transcript  # noqa: E402
from vad import EnergyVAD, SileroVAD  # noqa: E402

RATE = 24000
CHUNK = int(RATE * 0.02)  # 20 ms appends, like the OpenClaw relay
MODEL = ROOT / "models" / "silero_vad.onnx"
rng = np.random.default_rng(7)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(RATE * seconds), dtype=np.float32)


def room(seconds: float, level: float = 0.004) -> np.ndarray:
    """Faint broadband hiss plus 60 Hz hum."""
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    return (rng.normal(0, level, n) + 0.003 * np.sin(2 * np.pi * 60 * t)).astype(np.float32)


def shaped_noise(seconds: float, peak: float, lowpass: int) -> np.ndarray:
    """Noise burst with a rise/fall envelope; lowpass by moving average (breath is dull, sniff is bright)."""
    n = int(RATE * seconds)
    noise = rng.normal(0, 1, n + lowpass)
    noise = np.convolve(noise, np.ones(lowpass) / lowpass, mode="valid")[:n]
    noise /= np.max(np.abs(noise)) + 1e-9
    env = np.sin(np.linspace(0, np.pi, n)) ** 2
    return (noise * env * peak).astype(np.float32)


def breath() -> np.ndarray:
    return shaped_noise(0.9, 0.12, lowpass=12)


def sniff() -> np.ndarray:
    return shaped_noise(0.25, 0.35, lowpass=2)


def click() -> np.ndarray:
    x = np.zeros(int(RATE * 0.03), dtype=np.float32)
    x[:40] = rng.normal(0, 0.6, 40)
    return x


def speech() -> np.ndarray:
    with wave.open(str(ROOT / "tests" / "fixtures" / "speech_24k.wav")) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def tv(seconds: float, db: float) -> np.ndarray:
    """Continuous background speech (other voices, looped) at ``db`` relative to the user fixture."""
    clips = []
    for name in ("eve_movie15_test1.wav", "eve_ddv_test1.wav"):
        path = ROOT / "tests" / "fixtures" / name
        with wave.open(str(path)) as w:
            clips.append(np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0)
    loop = np.concatenate(clips)
    n = int(RATE * seconds)
    out = np.tile(loop, n // len(loop) + 1)[:n]
    scale = np.sqrt(np.mean(speech() ** 2)) / np.sqrt(np.mean(loop**2)) * 10 ** (db / 20)
    return (out * scale).astype(np.float32)


def over_tv(user: np.ndarray, db: float, lead: float = 3.0, tail: float = 3.0) -> np.ndarray:
    bed = tv(lead + len(user) / RATE + tail, db)
    start = int(RATE * lead)
    bed[start : start + len(user)] += user
    return bed


def run(vad, audio: np.ndarray) -> list[str]:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    events: list[str] = []
    for i in range(0, len(pcm), CHUNK * 2):
        events += [e.type for e in vad.feed(pcm[i : i + CHUNK * 2])]
    return events


def silero():
    return SileroVAD(model_path=MODEL, sample_rate=RATE, threshold=0.5, silence_duration_ms=500, min_speech_ms=200)


def energy():
    return EnergyVAD(sample_rate=RATE, threshold=0.45, silence_duration_ms=500)


NOISE_CASES = {
    "breath": lambda: np.concatenate([room(0.3), breath(), room(0.8)]),
    "three breaths": lambda: np.concatenate([room(0.2), breath(), room(0.4), breath(), room(0.4), breath(), room(0.8)]),
    "sniff": lambda: np.concatenate([room(0.3), sniff(), room(0.8)]),
    "double sniff": lambda: np.concatenate([room(0.3), sniff(), room(0.15), sniff(), room(0.8)]),
    "click": lambda: np.concatenate([room(0.3), click(), room(0.3), click(), room(0.8)]),
    "room noise 5s": lambda: room(5.0, level=0.01),
}

SPEECH_CASES = {
    "speech": lambda: np.concatenate([silence(0.3), speech(), silence(0.8)]),
    "speech over room noise": lambda: np.concatenate([room(0.3), speech() + room(len(speech()) / RATE), room(0.8)]),
    "speech after sniff": lambda: np.concatenate([room(0.3), sniff(), room(0.3), speech(), room(0.8)]),
    "quiet speech (-12dB)": lambda: np.concatenate([room(0.3), speech() * 0.25, room(0.8)]),
    "speech right at start": lambda: np.concatenate([speech(), room(1.0), speech(), room(0.8)]),
}


def main() -> int:
    failures = 0
    print(f"{'case':26s} {'silero':>28s} {'energy (old)':>28s}")
    for name, make in {**NOISE_CASES, **SPEECH_CASES}.items():
        audio = make()
        new, old = run(silero(), audio), run(energy(), audio)
        print(f"{name:26s} {str(new.count('speech_started')) + ' starts':>28s} {str(old.count('speech_started')) + ' starts':>28s}")
        if name in NOISE_CASES and new:
            print(f"  FAIL: silero opened a turn on {name}: {new}")
            failures += 1
        if name in SPEECH_CASES and (new[:1] != ["speech_started"] or "speech_stopped" not in new):
            print(f"  FAIL: silero missed speech in {name}: {new}")
            failures += 1

    # Continuous TV is speech to Silero; the max-turn cap must still close the turn so it gets sent.
    capped = SileroVAD(model_path=MODEL, sample_rate=RATE, silence_duration_ms=500, min_speech_ms=200, max_turn_ms=4000)
    events = run(capped, tv(12.0, -12))
    print(f"{'tv 12s, 4s turn cap':26s} {str(events.count('speech_started')) + ' starts':>28s}")
    if "speech_stopped" not in events:
        print(f"  FAIL: turn cap never closed the tv turn: {events}")
        failures += 1

    # Opt-in TV mode (turn_drop_ratio): two user turns over constant TV each end when the user stops, and the TV cannot reopen a turn after.
    bed = tv(14.0, -12)
    for start in (2.0, 7.2):
        bed[int(start * RATE) : int(start * RATE) + len(speech())] += speech()
    tv_mode = SileroVAD(model_path=MODEL, sample_rate=RATE, silence_duration_ms=500, min_speech_ms=200, turn_drop_ratio=0.4)
    events = run(tv_mode, bed)
    print(f"{'2 turns over tv (tv mode)':26s} {str(events.count('speech_started')) + ' starts':>28s}")
    if events != ["speech_started", "speech_stopped"] * 2:
        print(f"  FAIL: expected TV-opened turn + one user turn, then nothing: {events}")
        failures += 1

    for text, voiced, expected in [
        ("", 3000, True),
        (" you ", 400, True),
        ("Thank you.", 600, True),
        ("Thank you.", 2500, False),
        ("Turn off the kitchen lights.", 900, False),
        ("Yes.", 300, False),
    ]:
        if is_noise_transcript(text, voiced) is not expected:
            print(f"  FAIL: is_noise_transcript({text!r}, {voiced}) != {expected}")
            failures += 1

    print("OK" if not failures else f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
