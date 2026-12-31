"""Hermetic guards for thresholds, audio bounds, store, config, and device choice."""

from __future__ import annotations

import asyncio

from types import SimpleNamespace

import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request

from speaker_embed.app import create_app, enroll, health, identify
from speaker_embed.audio import AudioError, DecodedAudio, decode_audio, pcm16_wav_bytes
from speaker_embed.config import SpeakerConfig
from speaker_embed.core import SpeakerEngine, Thresholds, decide
from speaker_embed.models import resolve_device
from speaker_embed.store import FlatFileEmbeddingStore, normalize

from .helpers import MemoryStore, QueueBackend, speaker_config, synthetic_wav


def test_http_dependency_security_floor() -> None:
    """Keep production and test installs past the reviewed HTTP parser fixes."""
    from pathlib import Path
    import re
    import aiohttp
    from packaging.version import Version

    root = Path(__file__).resolve().parents[1]
    selected = []
    for manifest in ("pyproject.toml", "requirements.txt", "requirements-test.txt"):
        versions = re.findall(r'\baiohttp==([0-9.]+)', (root / manifest).read_text())
        # CVE-2026-69244 and CVE-2026-111066: all entry points need the patch.
        assert len(versions) == 1
        assert Version(versions[0]) >= Version("3.14.4")
        selected.append(versions[0])
    assert len(set(selected)) == 1
    assert Version(aiohttp.__version__) >= Version("3.14.4")


class _Backend:
    def __init__(self, ready: bool = True, vectors=None, name: str = "primary"):
        self.name = name
        self.store_key = name
        self.ready = ready
        self.loaded = ready
        self._vectors = list(vectors or [[1.0, 0.0]])

    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        return np.asarray(self._vectors.pop(0), dtype=np.float32)


class _Boom:
    name = "titanet"
    store_key = "titanet"
    ready = True
    loaded = False

    def embed(self, samples: np.ndarray, sample_rate: int) -> np.ndarray:
        raise RuntimeError("boom")


class _Cuda:
    def __init__(self, available: bool):
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _Torch:
    def __init__(self, available: bool):
        self.cuda = _Cuda(available)


def _audio(count: int, rate: int = 16000) -> DecodedAudio:
    return DecodedAudio(np.zeros(count, dtype=np.float32), rate)


def _engine(**overrides) -> SpeakerEngine:
    values = dict(
        primary=_Backend(),
        store=MemoryStore(),
        thresholds=Thresholds(0.5, 0.9),
        allowed_users=frozenset({"alice"}),
        shadow=True,
        min_audio_ms=300,
        max_audio_seconds=30.0,
    )
    values.update(overrides)
    return SpeakerEngine(**values)


def test_threshold_edges_and_candidate_omission() -> None:
    Thresholds(-1.0, 1.0)
    Thresholds(0.5, 0.5)
    with pytest.raises(ValueError):
        Thresholds(0.8, 0.2)
    with pytest.raises(ValueError):
        Thresholds(-1.1, 0.0)

    centroids = {"alice": np.asarray([1.0, 0.0], dtype=np.float64)}
    accepted = decide(np.asarray([1.0, 0.0]), centroids, Thresholds(0.0, 1.0))
    assert accepted.status == "accepted"
    assert accepted.as_dict()["candidate_user_id"] == "alice"

    on_low = decide(np.asarray([0.0, 1.0]), centroids, Thresholds(0.0, 0.5))
    assert on_low.status == "uncertain"
    assert on_low.candidate_user_id == "alice"

    below = decide(np.asarray([0.0, 1.0]), centroids, Thresholds(0.2, 0.5))
    assert below.status == "unknown"
    assert below.candidate_user_id == "alice"

    empty = decide(np.asarray([1.0, 0.0]), {}, Thresholds(-1.0, 1.0))
    assert empty.status == "unknown"
    assert "candidate_user_id" not in empty.as_dict()


def test_audio_duration_edges_nan_and_enroll_user() -> None:
    exact = _engine()
    exact.identify(_audio(4800), "kitchen")
    with pytest.raises(ValueError, match="at least"):
        exact.identify(_audio(4799), "kitchen")

    bounded = _engine(min_audio_ms=1, max_audio_seconds=0.3, primary=_Backend())
    bounded.identify(_audio(4800), "kitchen")
    with pytest.raises(ValueError, match="no longer"):
        bounded.identify(_audio(4801), "kitchen")

    noisy = _audio(4800)
    noisy.samples[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _engine().identify(noisy, "kitchen")

    enrolled = _engine(min_audio_ms=1, primary=_Backend(vectors=[[1.0, 0.0]]))
    assert enrolled.enroll(_audio(1600), "alice")["user"] == "alice"
    with pytest.raises(ValueError, match="unsupported"):
        enrolled.enroll(_audio(1600), "../x")
    with pytest.raises(PermissionError):
        enrolled.enroll(_audio(1600), "other")


def test_secondary_failure_does_not_override_and_enforced_follows_shadow() -> None:
    primary = _Backend(name="primary")
    store = MemoryStore()
    store.add("primary", "alice", np.asarray([1.0, 0.0]))
    engine = _engine(
        primary=primary,
        secondary=_Boom(),
        store=store,
        min_audio_ms=1,
        thresholds=Thresholds(0.5, 0.9),
    )
    result = engine.identify(_audio(1600), "kitchen")
    assert result["user_id"] == "alice"
    assert result["shadow_error"] == "RuntimeError"
    assert "shadow_score" not in result
    assert result["enforced"] is False

    engine.shadow = False
    engine.primary = _Backend(name="primary")
    again = engine.identify(_audio(1600), "kitchen")
    assert again["enforced"] is True


def test_health_status_and_http_code() -> None:
    ready = _engine(primary=_Backend(ready=True), min_audio_ms=1)
    assert ready.health()["status"] == "ok"
    assert ready.health()["enrollment_quality"] is False
    missing = _engine(primary=_Backend(ready=False), min_audio_ms=1)
    assert missing.health()["status"] == "model_missing"
    assert missing.health()["ready"] is False


@pytest.mark.asyncio
async def test_http_device_rate_user_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    engine = _engine(min_audio_ms=10, max_audio_seconds=5.0, primary=_Backend())
    app = create_app(speaker_config(), engine)

    ok = make_mocked_request("POST", "/identify?device_id=" + ("d" * 128), app=app)
    ok._read_bytes = synthetic_wav(duration_seconds=0.05)
    response = await identify(ok)
    assert response.status == 200

    long_id = make_mocked_request("POST", "/identify?device_id=" + ("d" * 129), app=app)
    long_id._read_bytes = synthetic_wav(duration_seconds=0.05)
    with pytest.raises(web.HTTPBadRequest):
        await identify(long_id)

    slow = make_mocked_request(
        "POST", "/identify?device_id=kitchen&sample_rate=0", app=app
    )
    slow._read_bytes = b"\x00\x00"
    with pytest.raises(web.HTTPBadRequest) as caught:
        await identify(slow)
    assert "sample_rate must be positive" in caught.value.text

    missing_user = make_mocked_request("POST", "/enroll?user=", app=app)
    with pytest.raises(web.HTTPBadRequest):
        await enroll(missing_user)

    forbidden = make_mocked_request("POST", "/enroll?user=other", app=app)
    forbidden._read_bytes = synthetic_wav(duration_seconds=0.05)
    with pytest.raises(web.HTTPForbidden):
        await enroll(forbidden)

    live = await health(make_mocked_request("GET", "/health", app=app))
    assert live.status == 200
    down = _engine(primary=_Backend(ready=False), min_audio_ms=1)
    down_app = create_app(speaker_config(), down)
    dead = await health(make_mocked_request("GET", "/health", app=down_app))
    assert dead.status == 503


def test_decode_edges_and_wav_roundtrip() -> None:
    pcm = np.array([1, -1], dtype="<i2").tobytes()
    wav = pcm16_wav_bytes(pcm, sample_rate=8000)
    decoded = decode_audio(wav)
    assert decoded.sample_rate == 8000
    np.testing.assert_allclose(decoded.samples, np.array([1, -1], dtype=np.float32) / 32768.0)

    left = np.array([32767, -32768], dtype="<i2")
    right = np.array([0, 0], dtype="<i2")
    stereo = np.column_stack([left, right]).ravel().astype("<i2").tobytes()
    mixed = decode_audio(stereo, raw_sample_rate=8000, raw_channels=2)
    np.testing.assert_allclose(
        mixed.samples,
        np.array([16383.5, -16384.0], dtype=np.float32) / 32768.0,
    )

    with pytest.raises(AudioError, match="big-endian"):
        decode_audio(b"RIFX" + b"\x00" * 32)
    with pytest.raises(AudioError, match="empty"):
        decode_audio(b"", raw_sample_rate=16000)
    with pytest.raises(AudioError, match="frame"):
        decode_audio(b"\x00\x01\x02", raw_sample_rate=16000)
    with pytest.raises(AudioError, match="channels"):
        decode_audio(b"\x00\x00", raw_sample_rate=16000, raw_channels=0)
    with pytest.raises(AudioError, match="raw sample rate"):
        decode_audio(b"\x00\x00", raw_sample_rate=0)
    with pytest.raises(AudioError):
        pcm16_wav_bytes(b"\x00\x00", sample_rate=0)
    with pytest.raises(AudioError):
        pcm16_wav_bytes(b"", sample_rate=8000, channels=0)


def test_store_rejects_bad_vectors_paths_and_keeps_unit_centroids(tmp_path) -> None:
    with pytest.raises(ValueError):
        normalize(np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        normalize(np.array([np.inf, 0.0], dtype=np.float32))

    store = FlatFileEmbeddingStore(tmp_path)
    with pytest.raises(ValueError):
        store.add("../x", "alice", np.array([1.0, 0.0]))
    assert store.add("model", "alice", np.array([1.0, 0.0])) == 1
    assert store.add("model", "alice", np.array([0.0, 1.0])) == 2
    with pytest.raises(ValueError, match="dimension"):
        store.add("model", "alice", np.ones(3))

    np.save(tmp_path / "model--bad.npy", np.array([1.0, 0.0], dtype=np.float32))
    centroids = store.centroids("model")
    assert "bad" not in centroids
    assert abs(float(np.linalg.norm(centroids["alice"])) - 1.0) < 1e-5


def test_config_bools_users_thresholds_and_channels() -> None:
    assert SpeakerConfig.from_env({"SHADOW": "yes"}).shadow is True
    assert SpeakerConfig.from_env({"SHADOW": "off"}).shadow is False
    with pytest.raises(ValueError):
        SpeakerConfig.from_env({"SHADOW": "maybe"})
    with pytest.raises(ValueError):
        SpeakerConfig.from_env({"ALLOWED_ENROLL_USERS": " , "})
    with pytest.raises(ValueError):
        SpeakerConfig.from_env({"LOW_THRESHOLD": "0.8", "HIGH_THRESHOLD": "0.2"})
    equal = SpeakerConfig.from_env(
        {
            "LOW_THRESHOLD": "0.5",
            "HIGH_THRESHOLD": "0.5",
            "TITANET_LOW_THRESHOLD": "0.4",
            "TITANET_HIGH_THRESHOLD": "0.4",
        }
    )
    assert equal.low_threshold == 0.5
    assert equal.high_threshold == 0.5
    with pytest.raises(ValueError):
        SpeakerConfig.from_env({"RAW_CHANNELS": "9"})
    assert SpeakerConfig.from_env({"RAW_CHANNELS": "8"}).raw_channels == 8


def test_resolve_device_cpu_cuda_and_prefix() -> None:
    assert resolve_device(_Torch(True), "auto") == "cuda"
    assert resolve_device(_Torch(False), "auto") == "cpu"
    assert resolve_device(_Torch(False), "cpu") == "cpu"
    assert resolve_device(_Torch(True), "cuda:0") == "cuda:0"
    with pytest.raises(RuntimeError):
        resolve_device(_Torch(False), "cuda")
    with pytest.raises(RuntimeError):
        resolve_device(_Torch(False), "cuda:1")


def test_lowest_window_exposes_a_second_voice() -> None:
    rate = 1000
    # Whole turn 0.8, then 1.2 s windows every 0.6 s over 2.6 s of speech, plus the tail.
    vectors = [[0.8, 0.6], [1.0, 0.0], [0.9, 0.436], [0.3, 0.954], [0.6, 0.8]]
    backend = _Backend(vectors=vectors)
    engine = _engine(primary=backend)
    engine.store.add(backend.store_key, "owner", np.asarray([1.0, 0.0]))
    engine.max_audio_seconds = 5.0
    result = engine.identify(_audio(2600, rate), "den", windows=True)
    assert result["confidence"] == pytest.approx(0.8)
    assert result["lowest_window"] == pytest.approx(0.3, abs=1e-3)

    backend = _Backend(vectors=[[1.0, 0.0]] * 4)
    engine = _engine(primary=backend)
    engine.store.add(backend.store_key, "owner", np.asarray([1.0, 0.0]))
    assert engine.identify(_audio(1199, rate), "den", windows=True)["lowest_window"] is None
    assert "lowest_window" not in engine.identify(_audio(1300, rate), "den")
    assert engine.identify(_audio(1200, rate), "den", windows=True)["lowest_window"] == pytest.approx(1.0)


def test_a_short_second_voice_and_unscored_speech_are_reported() -> None:
    # Whole turn, one 1.2 s window plus the tail, then the two pieces: VAC and a short guest.
    backend = _Backend(vectors=[[0.9, 0.436], [1.0, 0.0], [0.8, 0.6], [1.0, 0.0], [0.1, 0.995]])
    engine = _engine(primary=backend)
    engine.store.add(backend.store_key, "owner", np.asarray([1.0, 0.0]))
    turn = _audio(1300, 1000)
    engine.trimmer = SimpleNamespace(
        trim=lambda audio: audio, split=lambda audio: ([turn.samples[:900], turn.samples[900:]], 420.0)
    )
    result = engine.identify(turn, "den", windows=True)
    assert result["lowest_window"] == pytest.approx(0.8, abs=1e-3)
    assert result["lowest_piece"] == pytest.approx(0.1, abs=1e-3)
    assert result["unscored_ms"] == 420.0

    backend._vectors[:] = [[1.0, 0.0]] * 9
    assert "lowest_piece" not in engine.identify(turn, "den")
    engine.trimmer = None
    result = engine.identify(turn, "den", windows=True)
    assert (result["lowest_piece"], result["unscored_ms"]) == (None, None)


def test_open_set_margin_and_top2_scoring() -> None:
    centroids = {
        "owner": np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        "member": np.asarray([0.92, 0.3919, 0.0], dtype=np.float32),
    }
    thresholds = Thresholds(low=0.50, high=0.70, margin=0.10)
    # Close to both centroids -> top1 >= 0.70 but margin < 0.10 -> fail closed as uncertain.
    ambiguous = decide(np.asarray([0.98, 0.199, 0.0]), centroids, thresholds)
    assert ambiguous.user_id == "unknown"
    assert ambiguous.status == "uncertain"
    assert ambiguous.candidate_user_id == "owner"
    assert ambiguous.margin is not None and ambiguous.margin < 0.10
    as_dict = ambiguous.as_dict()
    assert len(as_dict["top2"]) == 2
    assert as_dict["top2"][0]["user_id"] == "owner"
    assert as_dict["top2"][1]["user_id"] == "member"
    assert as_dict["margin"] == pytest.approx(
        as_dict["top2"][0]["score"] - as_dict["top2"][1]["score"], abs=1e-5
    )

    # Clearly separated -> accepted.
    clear_centroids = {
        "owner": np.asarray([1.0, 0.0, 0.0], dtype=np.float32),
        "member": np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
    }
    clear = decide(np.asarray([0.95, 0.3122, 0.0]), clear_centroids, thresholds)
    assert clear.user_id == "owner"
    assert clear.status == "accepted"
    assert clear.margin is not None and clear.margin >= 0.10
    assert len(clear.top2) == 2

    # Single user -> margin is None, accepted normally.
    single = decide(
        np.asarray([1.0, 0.0, 0.0]),
        {"owner": np.asarray([1.0, 0.0, 0.0], dtype=np.float32)},
        thresholds,
    )
    assert single.user_id == "owner"
    assert single.status == "accepted"
    assert single.margin is None
    assert len(single.top2) == 1

    with pytest.raises(ValueError, match="margin"):
        Thresholds(0.5, 0.8, margin=-0.01)
    with pytest.raises(ValueError, match="margin"):
        Thresholds(0.5, 0.8, margin=2.5)


def test_store_strict_modes_sample_metadata_reset_and_delete(tmp_path) -> None:
    import json
    import stat

    store_dir = tmp_path / "enrollments"
    store = FlatFileEmbeddingStore(store_dir)
    assert stat.S_IMODE(store_dir.stat().st_mode) == 0o700

    # Simulate legacy enrollment without sample_records (like existing owner files).
    legacy_npy = store_dir / "redim--owner.npy"
    legacy_json = store_dir / "redim--owner.json"
    np.save(legacy_npy, np.asarray([[1.0, 0.0]], dtype=np.float32), allow_pickle=False)
    legacy_json.write_text(json.dumps({"model": "redim", "user": "owner", "samples": 1, "dimension": 2, "updated_at": 100.0}))

    count = store.add(
        "redim",
        "owner",
        np.asarray([0.0, 1.0]),
        sample_meta={
            "sample_id": "s-2",
            "device_class": "room",
            "source_device": "respeaker",
            "created_at": 200.0,
            "speech_ms": 2100.0,
        },
    )
    assert count == 2
    assert stat.S_IMODE(legacy_npy.stat().st_mode) == 0o600
    assert stat.S_IMODE(legacy_json.stat().st_mode) == 0o600
    meta = json.loads(legacy_json.read_text())
    assert len(meta["sample_records"]) == 2
    assert meta["sample_records"][0]["sample_id"] == "legacy-1"
    assert meta["sample_records"][1]["device_class"] == "room"
    assert meta["sample_records"][1]["source_device"] == "respeaker"
    assert meta["sample_records"][1]["speech_ms"] == 2100.0

    store.add("redim", "member", np.asarray([0.0, 1.0]))
    assert store.reset("redim", "member") is True
    assert store.reset("redim", "member") is False
    assert "member" not in store.centroids("redim")
    assert "owner" in store.centroids("redim")

    store.add("other", "owner", np.asarray([1.0, 0.0]))
    removed = store.delete_user("owner")
    assert removed == ["other", "redim"]
    assert store.summary() == {}


@pytest.mark.asyncio
async def test_auth_enroll_reset_delete_and_eager_preload(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import uuid
    from speaker_embed.app import delete_enrolled, reset_enrolled

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline)

    bearer_file = tmp_path / "enroll.cred"
    bearer_val = uuid.uuid4().hex
    bearer_file.write_text(bearer_val + "\n")

    captures = tmp_path / "captures"
    (captures / "member").mkdir(parents=True)
    (captures / "member" / "clip.wav").write_bytes(b"RIFF")
    (captures / "owner").mkdir(parents=True)
    (captures / "owner" / "keep.wav").write_bytes(b"RIFF")

    backend = QueueBackend([[1.0, 0.0], [0.0, 1.0]])
    store = FlatFileEmbeddingStore(tmp_path / "enrollments")
    engine = SpeakerEngine(
        primary=backend,
        store=store,
        thresholds=Thresholds(0.5, 0.7, margin=0.10),
        allowed_users=frozenset({"owner", "member"}),
        min_audio_ms=10,
        max_audio_seconds=5.0,
        capture_dir=captures,
    )
    cfg = speaker_config(
        enrollment_dir=tmp_path / "enrollments",
        allowed_enroll_users=frozenset({"owner", "member"}),
        enroll_token_file=bearer_file,
        require_enroll_auth=True,
        eager_load=True,
        capture_dir=captures,
    )
    app = create_app(cfg, engine)

    # Eager load hook preloads backend on startup.
    assert backend.loaded is False
    app.freeze()
    await app.on_startup.send(app)
    assert backend.loaded is True

    # Missing or wrong bearer -> 401.
    unauth = make_mocked_request("POST", "/enroll?user=member&device_class=room", app=app)
    unauth._read_bytes = synthetic_wav(duration_seconds=0.05)
    with pytest.raises(web.HTTPUnauthorized):
        await enroll(unauth)

    wrong = make_mocked_request(
        "POST",
        "/enroll?user=member",
        headers={"Authorization": "Bearer wrong"},
        app=app,
    )
    wrong._read_bytes = synthetic_wav(duration_seconds=0.05)
    with pytest.raises(web.HTTPUnauthorized):
        await enroll(wrong)

    # Valid bearer -> 200 with metadata.
    ok_req = make_mocked_request(
        "POST",
        "/enroll?user=member&device_class=room&source_device=respeaker",
        headers={"Authorization": f"Bearer {bearer_val}"},
        app=app,
    )
    ok_req._read_bytes = synthetic_wav(duration_seconds=0.05)
    ok_resp = await enroll(ok_req)
    assert ok_resp.status == 200
    payload = json.loads(ok_resp.body)
    assert payload["samples"] == 1
    assert payload["device_class"] == "room"
    assert payload["source_device"] == "respeaker"

    # Bad device_class -> 400.
    bad_cls = make_mocked_request(
        "POST",
        "/enroll?user=member&device_class=invalid",
        headers={"Authorization": f"Bearer {bearer_val}"},
        app=app,
    )
    bad_cls._read_bytes = synthetic_wav(duration_seconds=0.05)
    with pytest.raises(web.HTTPBadRequest):
        await enroll(bad_cls)

    # Reset requires auth and clears samples.
    reset_unauth = make_mocked_request(
        "POST", "/enrolled/member/reset", match_info={"user": "member"}, app=app
    )
    with pytest.raises(web.HTTPUnauthorized):
        await reset_enrolled(reset_unauth)

    reset_req = make_mocked_request(
        "POST",
        "/enrolled/member/reset",
        headers={"Authorization": f"Bearer {bearer_val}"},
        match_info={"user": "member"},
        app=app,
    )
    reset_resp = await reset_enrolled(reset_req)
    assert reset_resp.status == 200
    assert json.loads(reset_resp.body)["removed_models"] == [backend.store_key]

    # Re-enroll then DELETE removes embeddings AND captures without touching owner.
    ok_req2 = make_mocked_request(
        "POST",
        "/enroll?user=member&device_class=close_mic",
        headers={"Authorization": f"Bearer {bearer_val}"},
        app=app,
    )
    ok_req2._read_bytes = synthetic_wav(duration_seconds=0.05)
    await enroll(ok_req2)

    del_req = make_mocked_request(
        "DELETE",
        "/enrolled/member",
        headers={"Authorization": f"Bearer {bearer_val}"},
        match_info={"user": "member"},
        app=app,
    )
    del_resp = await delete_enrolled(del_req)
    del_body = json.loads(del_resp.body)
    assert del_resp.status == 200
    assert del_body["deleted"] is True
    assert del_body["removed_models"] == [backend.store_key]
    assert del_body["removed_captures"] == 1
    assert not (captures / "member").exists()
    assert (captures / "owner" / "keep.wav").is_file()

    # Missing token file fails closed with 503.
    bearer_file.unlink()
    with pytest.raises(web.HTTPServiceUnavailable):
        await delete_enrolled(del_req)


def test_config_users_file_margin_and_auth_validation(tmp_path) -> None:
    users_file = tmp_path / "users.txt"
    users_file.write_text("# household\nowner\nmember # partner\n")
    cfg = SpeakerConfig.from_env({"ALLOWED_ENROLL_USERS_FILE": str(users_file)})
    assert cfg.allowed_enroll_users == frozenset({"owner", "member"})
    assert cfg.margin_threshold == pytest.approx(0.10)
    assert cfg.eager_load is True

    with pytest.raises(ValueError, match="MARGIN_THRESHOLD"):
        SpeakerConfig.from_env({"MARGIN_THRESHOLD": "2.5"})
    with pytest.raises(ValueError, match="REQUIRE_ENROLL_AUTH"):
        SpeakerConfig.from_env({"REQUIRE_ENROLL_AUTH": "1"})
    with pytest.raises(ValueError, match="invalid user"):
        SpeakerConfig.from_env({"ALLOWED_ENROLL_USERS": "../bad"})


def guided_engine(tmp_path, speech, vectors):
    return SpeakerEngine(
        primary=_Backend(vectors=vectors),
        store=FlatFileEmbeddingStore(tmp_path),
        thresholds=Thresholds(0.50, 0.60),
        allowed_users=frozenset({"alice", "bob"}),
        trimmer=SimpleNamespace(trim=lambda audio: DecodedAudio(audio.samples[:speech], 16000)),
    )


@pytest.mark.parametrize("speech,length,clipped,reason", [
    (19199, 32000, 0, "1.2 seconds"),
    (19200, 57601, 0, "silence"),
    (32000, 32000, 33, "clipping"),
])
def test_guided_enrollment_rejects_bad_audio_before_embedding(
    tmp_path, speech, length, clipped, reason
):
    engine = guided_engine(tmp_path, speech, [[1, 0]])
    samples = np.full(length, 0.1, dtype=np.float32)
    samples[:clipped] = -1
    with pytest.raises(ValueError, match=reason):
        engine.enroll(DecodedAudio(samples, 16000), "alice", device_class="close_mic")
    assert engine.primary._vectors == [[1, 0]]
    assert list(tmp_path.iterdir()) == []


def test_guided_enrollment_uses_speech_and_first_two_anchors(tmp_path):
    import json

    # A later room sample must not pull the reference towards the next speaker.
    engine = guided_engine(tmp_path, 19200, [[1, 0], [0, 1], [0.6, 0.8],
                                            [0.3, 0.954], [0, 1], [0, 1]])
    audio = DecodedAudio(np.full(57600, 0.1, dtype=np.float32), 16000)
    assert engine.health()["enrollment_quality"] is True
    first = engine.enroll(audio, "alice", device_class="close_mic")
    assert first["speech_ms"] == 1200
    assert json.loads(next(tmp_path.glob("*.json")).read_text())["sample_records"][0]["speech_ms"] == 1200
    with pytest.raises(ValueError, match="match"):
        engine.enroll(audio, "alice", device_class="room")
    for count in (2, 3):
        assert engine.enroll(audio, "alice", device_class="room")["samples"] == count
    before = {f: f.read_bytes() for f in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="match"):
        engine.enroll(audio, "alice", device_class="room")
    assert {f: f.read_bytes() for f in tmp_path.iterdir()} == before
    assert engine.enroll(audio, "bob", device_class="close_mic")["samples"] == 1


def test_guided_enrollment_preserves_twenty_existing_rows(tmp_path):
    engine = guided_engine(tmp_path, 32000, [[1, 0], [1, 0]])
    for _ in range(19):
        engine.store.add("primary", "alice", np.array([1., 0.]))
    audio = DecodedAudio(np.full(32000, 0.1, dtype=np.float32), 16000)
    assert engine.enroll(audio, "alice")["samples"] == 20
    before = {f: f.read_bytes() for f in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="20"):
        engine.enroll(audio, "alice")
    assert {f: f.read_bytes() for f in tmp_path.iterdir()} == before


def test_decision_is_immutable_and_empty_enrollment_matrices_are_invalid(tmp_path):
    from dataclasses import FrozenInstanceError

    decision = decide(np.ones(2), {}, Thresholds(0.50, 0.60))
    with pytest.raises(FrozenInstanceError):
        decision.user_id = "alice"
    store = FlatFileEmbeddingStore(tmp_path)
    for shape in ((0, 2), (2, 0), (1, 1, 2)):
        path = tmp_path / "primary--alice.npy"
        np.save(path, np.zeros(shape))
        with pytest.raises(ValueError, match="invalid embedding matrix"):
            store.add("primary", "alice", np.ones(2))


def test_window_batch_keeps_every_window_and_the_short_second_speaker():
    backend = _Backend(vectors=[[1,0],[1,0],[0,1]])
    batches = []
    def embed_windows(parts, rate):
        batches.append((len(parts), rate))
        return [np.array([1,0])] * (len(parts)-1) + [np.array([0,1])]
    backend.embed_windows = embed_windows
    engine = _engine(primary=backend)
    engine.store.add(backend.store_key, "owner", np.array([1,0]))
    turn = _audio(16000 * 9, 16000)
    engine.trimmer = SimpleNamespace(trim=lambda audio: audio,
        split=lambda audio: ([turn.samples[:-3200], turn.samples[-3200:]], 10))
    scores = engine.identify(turn, "room", windows=True)
    assert batches == [(14,16000)]
    assert scores["lowest_window"] == scores["lowest_piece"] == 0
    assert scores["unscored_ms"] == 10
    backend.embed_windows = lambda parts, rate: [np.array([1,0])]
    backend._vectors[:] = [[1,0]] * 4
    with pytest.raises(ValueError,match="window count"):
        engine.identify(turn,"room",windows=True)
