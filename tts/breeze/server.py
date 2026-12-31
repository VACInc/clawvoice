"""Breeze TTS 2 on port 5051. The legacy API stays available for rollback."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import speech
from registry import authorize_reload, choose_voice, load_voices
from engine import Engine, Job
from pronounce import fix_pronunciation

HERE = Path(__file__).resolve().parent
VOICES = Path(os.environ.get("BREEZE_VOICES", HERE / "voices" / "voices.json"))
WEIGHTS = Path(os.environ["BREEZE_WEIGHTS"])
PORTS = [int(p) for p in os.environ.get("BREEZE_PORTS", "5051").split(",")]
DEFAULT_VOICE = "tars"
FIRST_AUDIO_SECONDS = 25
MIME = {"mp3": "audio/mpeg", "pcm": "audio/pcm", "wav": "audio/wav", "flac": "audio/flac", "opus": "audio/ogg"}
log = logging.getLogger("breeze")


def _load():
    from model import Breeze
    return Breeze(WEIGHTS, KNOWN, HERE / "profile.json")


engine = Engine(_load)
app = FastAPI(title="TARS Breeze TTS")


KNOWN = load_voices(VOICES)
# A service-private runtime file exists only for this process lifetime.
_reload_key = ""


def _start_admin():
    global _reload_key
    if os.environ.get("RUNTIME_DIRECTORY"):
        directory = Path(os.environ["RUNTIME_DIRECTORY"])
        value = secrets.token_urlsafe(32)
        tmp = directory / "reload.tmp"
        with open(tmp, "w", opener=lambda path, flags: os.open(path, flags, 0o600)) as out:
            out.write(value)
        tmp.replace(directory / "reload")
        _reload_key = value


@app.post("/admin/reload-voices")
async def reload_voices(request: Request):
    global KNOWN
    peer = request.client.host if request.client else ""
    if not authorize_reload(peer, request.headers.get("authorization"), _reload_key):
        raise HTTPException(403, "Forbidden")
    try:
        updated = await asyncio.to_thread(load_voices, VOICES)
    except Exception as exc:
        log.warning("catalog rejected (%s)", type(exc).__name__)
        raise HTTPException(400, "Invalid voice catalog") from None
    engine.clear_cache()
    KNOWN = updated
    return {"voices": sorted(KNOWN)}


class SpeechResponse(StreamingResponse):
    """Stops the GPU job whenever the response ends, including hang-ups."""

    def __init__(self, body, job: Job, **kw):
        super().__init__(body, **kw)
        self._job = job

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._job.cancel()


async def _encode(pcm, args):
    """Stream PCM through ffmpeg."""
    proc = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)

    async def feed():
        try:
            async for data in pcm:
                proc.stdin.write(data)
                await proc.stdin.drain()
        finally:
            proc.stdin.close()

    feeder = asyncio.create_task(feed())
    try:
        while data := await proc.stdout.read(4096):
            yield data
        await feeder
    finally:
        feeder.cancel()
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()


async def _respond(text: str, voice: str, fmt: str, rate: int, speed: float, stream: bool, open_wav: bool,
                   profile: str | None = None):
    if engine.status() != "ok":
        raise HTTPException(503, f"voice is {engine.status()}")
    if not 0.5 <= speed <= 2.0:
        raise HTTPException(400, "speed must be between 0.5 and 2.0")
    selected = KNOWN[voice]
    chunks = speech.split_text(selected.pronounce(fix_pronunciation(text)))
    if not chunks:
        raise HTTPException(400, "nothing to say")

    loop, inbox = asyncio.get_running_loop(), asyncio.Queue()
    job = engine.submit(Job(chunks, selected, lambda item: loop.call_soon_threadsafe(inbox.put_nowait, item), profile))
    log.info("request voice=%s format=%s rate=%d speed=%.2f profile=%s chars=%d", voice, fmt, rate, speed,
             profile or "-", len(text))
    try:
        first = await asyncio.wait_for(inbox.get(), FIRST_AUDIO_SECONDS)
        if not isinstance(first, bytes):
            raise HTTPException(500, "speech failed")
    except BaseException as exc:
        job.cancel()
        if isinstance(exc, asyncio.TimeoutError):
            raise HTTPException(503, "voice is busy") from exc
        raise

    async def pcm():
        item = first
        while isinstance(item, bytes):
            yield item
            item = await inbox.get()
        if item is not None:
            raise RuntimeError("speech failed part way")

    plain = fmt in ("pcm", "wav") and rate == speech.SAMPLE_RATE and abs(speed - 1.0) <= 1e-3 and not profile
    body = pcm() if plain else _encode(pcm(), speech.ffmpeg_args(
        fmt, rate, speed, profile, speaker_filter=selected.filter(profile)))
    headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    if stream and fmt != "wav" or open_wav:
        async def out():
            if fmt == "wav":
                yield speech.wav_header()
            async for data in body:
                yield data
        return SpeechResponse(out(), job, media_type=MIME[fmt], headers=headers)
    try:
        data = b"".join([part async for part in body])
    finally:
        job.cancel()
    if fmt == "wav":
        data = speech.wav_header(len(data)) + data
    return Response(data, media_type=MIME[fmt], headers=headers)


def _number(value, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        raise HTTPException(400, "speed must be a number") from None


@app.post("/v1/audio/speech")
async def openai_speech(request: Request):
    data = await request.json()
    text = data.get("input") or data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, "Missing input/text field")
    try:
        voice = choose_voice(KNOWN, data.get("voice"))
    except KeyError:
        raise HTTPException(404, "Unknown voice") from None
    fmt = speech.audio_format(data.get("response_format"))
    # WAV here is always 24 kHz; everything else keeps the old default rates.
    rate = speech.SAMPLE_RATE if fmt in ("pcm", "wav") else 48000
    if fmt != "wav" and data.get("sample_rate"):
        rate = int(data["sample_rate"])
    stream = str(data.get("stream", "1")).lower() not in ("0", "false", "no")
    return await _respond(text, voice, fmt, rate, _number(data.get("speed"), 1.0), stream, False,
                          speech.output_profile(data.get("profile")))


@app.post("/tts")
async def tts(request: Request):
    data = await request.json()
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise HTTPException(400, "Missing text")
    voice = Path(str(data.get("predefined_voice_id") or data.get("reference_audio_filename") or DEFAULT_VOICE)).stem
    if voice not in KNOWN:
        raise HTTPException(404, f"voice {voice!r} not found")
    stream = bool(data.get("stream", False))
    fmt = "wav" if stream else speech.audio_format(data.get("output_format") or "wav")
    rate = 48000 if fmt == "opus" else speech.SAMPLE_RATE
    speed = _number(data.get("speed_factor", data.get("speed")), 1.0)
    return await _respond(text, voice, fmt, rate, speed, stream, stream)


@app.get("/health")
def health():
    status = engine.status()
    return JSONResponse({"status": status, "model": "breeze-tts-2", "model_loaded": engine.ready.is_set(),
                         "default_voice": DEFAULT_VOICE, "voices": sorted(KNOWN)},
                        status_code=200 if status == "ok" else 503)


@app.get("/api/model-info")
def model_info():
    return {"loaded": engine.ready.is_set(), "type": "breeze-tts-2", "sample_rate": speech.SAMPLE_RATE}


async def main():
    _start_admin()
    engine.start()
    servers = [uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, proxy_headers=False, log_level="warning")) for port in PORTS]
    tasks = [asyncio.create_task(server.serve()) for server in servers]
    # Either listener stopping means the service is no longer whole.
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for server in servers:
        server.should_exit = True
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    asyncio.run(main())
