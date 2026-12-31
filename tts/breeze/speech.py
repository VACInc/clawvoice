"""Text and audio helpers for the Breeze service. No torch, no HTTP."""

from __future__ import annotations

import re
import struct

import numpy as np

SAMPLE_RATE = 24000
MAX_CHUNK_CHARS = 300
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:—–])\s+")
_MARKUP = re.compile(r"[*_`#]+|</?[a-zA-Z][^<>]{0,80}>")


def _pack(parts: list[str], limit: int) -> list[str]:
    out: list[str] = []
    for part in parts:
        if out and len(out[-1]) + 1 + len(part) <= limit:
            out[-1] += " " + part
        else:
            out.append(part)
    return out


def split_text(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Whole sentences where possible, then clauses, then words."""
    text = " ".join(_MARKUP.sub(" ", text).split())
    if not re.search(r"\w", text):
        return []
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if len(sentence) <= limit:
            pieces.append(sentence)
            continue
        for clause in _pack(_CLAUSE_END.split(sentence), limit):
            pieces.extend([clause] if len(clause) <= limit else _pack(clause.split(), limit))
    return _pack([p for p in pieces if p], limit)


def max_seconds(text: str) -> float:
    """Longest believable reading. Normal speech is near 0.07 s a character,
    digits take longer, and anything past this is the model rambling on."""
    digits = sum(c.isdigit() for c in text)
    return 3.0 + 0.13 * len(text) + 0.5 * digits


def finish(audio: np.ndarray, gain_db: float, *, limit_peak: bool = False) -> bytes:
    """Fixed gain, then a soft knee so loud peaks bend instead of clipping."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1) * np.float32(10.0 ** (gain_db / 20.0))
    knee = 0.84
    ceiling = 0.89 if limit_peak else 1.0
    level = np.abs(x)
    over = level > knee
    if over.any():
        x[over] = np.sign(x[over]) * (knee + (ceiling - knee) * np.tanh((level[over] - knee) / (ceiling - knee)))
    return (x * 32767.0).astype("<i2").tobytes()


def silence(ms: int) -> bytes:
    return b"\0\0" * (SAMPLE_RATE * ms // 1000)


def wav_header(size: int | None = None) -> bytes:
    """Unknown sizes are marked 0xFFFFFFFF, which streaming readers accept."""
    data = 0xFFFFFFFF if size is None else size
    riff = 0xFFFFFFFF if size is None else size + 36
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", riff, b"WAVE", b"fmt ", 16, 1, 1,
                       SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16, b"data", data)


def audio_format(name: str | None) -> str:
    name = (name or "mp3").lower()
    name = {"mpeg": "mp3", "mpga": "mp3", "pcm16": "pcm", "s16le": "pcm", "raw": "pcm"}.get(name, name)
    return name if name in ("mp3", "pcm", "wav", "flac", "opus") else "mp3"


# Output shaped for one kind of speaker, picked by the caller's `profile` field.
# small_speaker (small speaker): its speaker plays no bass and the plain voice is about
# 12 LU quieter than HA's chime. Cut the lows, lift presence, squeeze the swings and limit under full scale:
# about -12.5 LUFS with peaks below -1 dBFS, measured on a real TARS line.
PROFILES = {
    "small_speaker": "highpass=f=220,highpass=f=220,equalizer=f=2800:t=q:w=1:g=5,"
                     "acompressor=threshold=0.02:ratio=10:attack=1:release=40:knee=3:makeup=24,"
                     "alimiter=limit=0.89:attack=1:release=30:level=disabled",
}


def output_profile(name) -> str | None:
    return name if isinstance(name, str) and name in PROFILES else None


def ffmpeg_args(fmt: str, rate: int, speed: float, profile: str | None = None, *,
                speaker_filter: str | None = None) -> list[str]:
    cmd = ["ffmpeg", "-loglevel", "error", "-nostdin", "-fflags", "nobuffer", "-flags", "low_delay",
           "-probesize", "32", "-analyzeduration", "0",
           "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", "-i", "pipe:0"]
    filters = [f"atempo={speed:.4f}"] if abs(speed - 1.0) > 1e-3 else []
    if output_profile(profile):
        filters.append(speaker_filter or PROFILES[profile])
    if filters:
        cmd += ["-filter:a", ",".join(filters)]
    cmd += ["-ar", str(rate)]
    # No ID3 or Xing headers: HA joins per-sentence responses into one stream.
    cmd += {
        "mp3": ["-c:a", "libmp3lame", "-q:a", "2", "-write_xing", "0", "-id3v2_version", "0", "-f", "mp3"],
        "pcm": ["-f", "s16le"],
        "wav": ["-f", "s16le"],
        "flac": ["-f", "flac"],
        "opus": ["-c:a", "libopus", "-f", "ogg"],
    }[fmt]
    return cmd + ["-flush_packets", "1", "pipe:1"]
