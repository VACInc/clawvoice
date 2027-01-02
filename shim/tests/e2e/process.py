"""Start unmodified service entry points in a private directory on kernel-chosen ports."""
import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"


def rss(pid):
    status = Path(f"/proc/{pid}/status").read_text()
    return int(re.search(r"VmRSS:\s+(\d+)", status)[1]) / 1024


def listeners():
    # The private namespace has only the mock and this server. Python logs
    # the configured zero, so read the actual listener without guessing a port.
    for line in Path("/proc/net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        if fields[3] == "0A":
            addr, port = fields[1].split(":")
            assert addr == "0100007F"
            yield f"http://{HOST}:{int(port, 16)}"


async def listener(proc, api):
    async with asyncio.timeout(10):
        while proc.returncode is None:
            for root in listeners():
                if root != api:
                    return root
            await asyncio.sleep(.002)
    raise AssertionError(f"early exit {proc.returncode}")


async def health(client, root):
    async with client.get(root + "/healthz") as res:
        assert res.status == 200
        assert await res.json() == {"ok": True, "service": "tars-realtime-shim"}


@asynccontextmanager
async def service(impl, api, phone, *, hints=False, drain=None, energy=False, logged=()):
    if not Path("/run/mutation-guard").is_file():
        raise RuntimeError("Use tests/e2e/run.sh for an isolated network")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if not energy:
            model = Path(os.environ.get("RTSHIM_SILERO_MODEL", ROOT / "models/silero_vad.onnx"))
            shutil.copyfile(model, work / "silero.onnx")
        env = dict(ORT_DISABLE_TELEMETRY="1", PATH=os.defpath, HOME=tmp, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1",
                   RTSHIM_SILERO_MODEL=str(work / "silero.onnx"), RTSHIM_HOST=HOST, RTSHIM_PORT="0",
                   RTSHIM_STT_URL=api + "/stt", RTSHIM_TTS_URL=api + "/tts",
                   RTSHIM_LLM_URL=api + "/v1/chat/completions",
                   RTSHIM_LLM_FALLBACK_URL=api + "/backup/chat/completions",
                   RTSHIM_HA_URL=api, RTSHIM_HA_SECRET_HELPER="/usr/bin/uuidgen")
        if hints:
            # Only exercise the literal default URL contracts inside the private
            # test network. Never resolve those names on the host.
            library = work / "audio_loopback.so"
            subprocess.run(["cc", "-Wall", "-Werror", "-shared", "-fPIC",
                            Path(__file__).with_name("audio_loopback.c"), "-ldl", "-o", library],
                           check=True)
            del env["RTSHIM_STT_URL"], env["RTSHIM_TTS_URL"]
            env.update(LD_PRELOAD=str(library), TEST_AUDIO_PORT=api.rsplit(":", 1)[1])
        if phone:
            env["RTSHIM_VAD_MAX_TURN_MS"] = "15000"
            # These clients send one utterance and then go quiet. On a busy host a
            # reply can start after the 250 ms stall limit, which holds every frame.
            # The pacing unit test covers that limit.
            env["RTSHIM_PHONE_INPUT_STALL_MS"] = "10000"
        if impl == "python":
            for source in ROOT.glob("*.py"):
                shutil.copyfile(source, work / source.name)
            cmd = [sys.executable, "server.py"]
        else:
            # The guard hides /etc/ssl. Reqwest initializes TLS even for plain HTTP.
            env["SSL_CERT_DIR"] = "/usr/share/ca-certificates/mozilla"
            target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "rust/target"))
            if energy:
                env["RTSHIM_VAD"] = "energy"
            else:
                env["ORT_DYLIB_PATH"] = str(Path(os.environ["ORT_DYLIB_PATH"]).resolve())
            profile = "debug" if impl == "regressions" else "release"
            cmd = [str((target / profile / "tars-realtime-shim").resolve())]

        def snapshot():
            return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in work.iterdir()}

        initial = snapshot()
        start = time.monotonic()
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=tmp, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        logs = asyncio.create_task(proc.stdout.read())
        try:
            try:
                root = await listener(proc, api)
            except AssertionError:
                if proc.returncode is not None:
                    print((await logs).decode(errors="replace")[:400])
                raise
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as client:
                await health(client, root)
                healthy = time.monotonic()
                async with client.ws_connect(root + "/v1/realtime") as ws:
                    assert (await ws.receive_json())["type"] == "session.created"
                    ready = time.monotonic()
                stats = dict(health_ms=(healthy-start)*1000, ready_ms=(ready-start)*1000,
                             idle_mib=rss(proc.pid))
                yield client, root, proc.pid, stats
                if drain:
                    start = await drain(client, root, proc)
                else:
                    start = time.monotonic()
                    proc.terminate()
            code = await asyncio.wait_for(proc.wait(), 5)
            stats["term_ms"] = (time.monotonic()-start)*1000
            assert code == 0, f"SIGTERM exit {code}"
            log = await logs
            assert b"falling back to energy" not in log and b"panicked" not in log
            if impl == "rust" and not energy:
                assert b"silero=true" in log
                for line in logged:
                    assert line.encode() in log, line
            assert snapshot() == initial
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            await logs
