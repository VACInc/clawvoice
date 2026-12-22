"""Hints for the two local buffered audio paths; no credentials or routing changes."""


def stt_hint(url, rate, model):
    if (rate == 24000 and model == "whisper-1" and
            url == "http://127.0.0.1:31411/v1/audio/transcriptions"):
        return {"headers": {"X-Tars-Audio": "pcm24-v1"}}
    return {}


def tts_hint(url, voice, speed):
    if (voice == "tars.wav" and speed == 1.15 and
            url == "http://127.0.0.1:31420/tts"):
        return {"headers": {"X-Tars-Audio": "atempo-v1"}}
    return {}
