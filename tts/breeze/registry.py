"""Validate the local Breeze catalog before making a new generation visible."""
from __future__ import annotations

import datetime
import hashlib
import hmac
import ipaddress
import json
import math
import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import speech


def authorize_reload(peer: str, header: str | None, value: str) -> bool:
    try:
        local = ipaddress.ip_address(peer).is_loopback
    except ValueError:
        return False
    return bool(local and value and header and hmac.compare_digest(header.encode(), f"Bearer {value}".encode()))


def _number(value, low: float, high: float) -> float:
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError("invalid voice setting")
    return float(value)


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("missing voice metadata")
    return value.strip()


def _check_audio(path: Path, legacy: bool):
    with wave.open(str(path), "rb") as wav:
        n = wav.getnframes()
        if (wav.getsampwidth(), wav.getframerate(), wav.getnchannels()) != (2, 24000, 1):
            raise ValueError("expected 24 kHz mono PCM16")
        if not legacy and not 4 * 24000 <= n <= 10 * 24000:
            raise ValueError("use a four to ten second clip")
        pcm = np.frombuffer(wav.readframes(n), dtype="<i2")
        if len(pcm) != n or not n:
            raise ValueError("incomplete reference")
        if not legacy and math.sqrt(np.mean(np.square(pcm.astype(float)/32768))) < 10**(-26/20):
            raise ValueError("reference too quiet")


@dataclass(frozen=True, repr=False)
class Voice:
    name: str
    plain_gain: float
    small_gain: float
    small_filter: str
    pronunciation: tuple
    instruction: str | None = None
    audio: Path | None = None
    text: str | None = None

    def __str__(self):
        return self.name

    def gain(self, profile):
        return self.small_gain if profile == "small_speaker" else self.plain_gain

    def filter(self, profile):
        return self.small_filter if profile == "small_speaker" else None

    def pronounce(self, text):
        for pattern, replacement in self.pronunciation:
            text = pattern.sub(replacement, text)
        return text


def _voice(name: str, data: dict, folder: Path, legacy_files: dict) -> Voice:
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,23}", name):
        raise ValueError("invalid voice name")
    _text(data.get("source"))
    _text(data.get("owner"))
    gain = _number(data["gain_db"], -30, 30)
    small = data.get("profiles", {}).get("small_speaker", {})
    small_gain = _number(small.get("gain_db", gain), -30, 30)
    presence = _number(small.get("presence_db", 5), -6, 9)
    makeup = _number(small.get("makeup", 24), 1, 32)
    chain = speech.PROFILES["small_speaker"].replace("w=1:g=5,", f"w=1:g={presence:g},")
    chain = chain.replace("makeup=24,", f"makeup={makeup:g},")
    rules = tuple((re.compile(_text(pattern)), _text(replacement))
                  for pattern, replacement in data.get("pronunciation", []))
    for pattern, replacement in rules:
        pattern.sub(replacement, "")
    common = (name, gain, small_gain, chain, rules)
    kind = data.get("kind")
    if data.get("mode") == "designed":
        if kind != "designed" or "audio" in data or "text" in data:
            raise ValueError("designed voices use only an instruction")
        return Voice(*common, instruction=_text(data.get("instruction")))
    if kind not in ("fictional", "consented_human", "legacy") or "instruction" in data:
        raise ValueError("invalid reference metadata")
    if kind == "consented_human":
        _text(data.get("consent_by"))
        datetime.date.fromisoformat(_text(data.get("consent_date")))
    filename = _text(data.get("audio"))
    path = folder / filename
    if path.name != filename or path.suffix != ".wav" or path.is_symlink():
        raise ValueError("use a local WAV filename")
    legacy = kind == "legacy"
    if legacy:
        # Only the two installed pre-migration recordings qualify. No new
        # recording inherits their duration exception by reusing a filename.
        if (name not in ("tars", "eve") or filename != f"{name}.wav"
                or legacy_files.get(filename) != hashlib.sha256(path.read_bytes()).hexdigest()):
            raise ValueError("unrecognized legacy recording")
    _check_audio(path, legacy)
    return Voice(*common, audio=path, text=_text(data.get("text")))


def load_voices(index: Path) -> dict[str, Voice]:
    entries = json.loads(index.read_text())
    if not isinstance(entries, dict) or "tars" not in entries or len(entries) > 16:
        raise ValueError("expected tars and at most 16 voices")
    legacy = index.with_name("legacy.json")
    digest = json.loads(legacy.read_text()) if legacy.exists() else {}
    return {name: _voice(name, data, index.parent, digest) for name, data in entries.items()}


def choose_voice(voices, name):
    # Home Assistant sends its default selector literally.
    if name is None or name == "default":
        return "tars"
    if not isinstance(name, str) or name not in voices:
        raise KeyError("unknown voice")
    return name


def request_for(voice: Voice, text: str) -> dict:
    request = {"id": "tars", "text": text, "speaker": "S0"}
    if voice.instruction:
        request["instruction"] = voice.instruction
    else:
        request.update(ref_audio_path=str(voice.audio), ref_text=voice.text)
    return request
