"""Speaker enrollment, averaging, scoring, and threshold policy."""

from __future__ import annotations

import logging
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from .audio import DecodedAudio
from .models import EmbeddingBackend
from .store import EmbeddingStore, normalize

_LOGGER = logging.getLogger(__name__)
_SAFE_USER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_SAFE_SOURCE_DEVICE = re.compile(r"^[A-Za-z0-9_.:/@ -]{0,128}$")
VALID_DEVICE_CLASSES = frozenset({"room", "close_mic", "telephony", "unknown"})
WINDOW_SECONDS = 1.2


@dataclass(frozen=True)
class Thresholds:
    low: float
    high: float
    margin: float = 0.0

    def __post_init__(self) -> None:
        if not (-1.0 <= self.low <= self.high <= 1.0):
            raise ValueError("thresholds must satisfy -1 <= low <= high <= 1")
        if not (0.0 <= self.margin <= 2.0):
            raise ValueError("margin must satisfy 0 <= margin <= 2")


@dataclass(frozen=True)
class Decision:
    user_id: str
    confidence: float
    status: str
    candidate_user_id: Optional[str]
    margin: Optional[float] = None
    top2: tuple[tuple[str, float], ...] = ()

    def as_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "user_id": self.user_id,
            "confidence": round(float(self.confidence), 6),
            "status": self.status,
            "margin": round(float(self.margin), 6) if self.margin is not None else None,
            "top2": [
                {"user_id": user, "score": round(float(score), 6)}
                for user, score in self.top2
            ],
        }
        if self.candidate_user_id is not None:
            result["candidate_user_id"] = self.candidate_user_id
        return result


def decide(
    embedding: np.ndarray,
    centroids: Mapping[str, np.ndarray],
    thresholds: Thresholds,
) -> Decision:
    if not centroids:
        return Decision("unknown", 0.0, "unknown", None, margin=None, top2=())
    query = normalize(embedding)
    scores = [
        (
            user,
            max(-1.0, min(1.0, float(np.dot(query, normalize(centroid))))),
        )
        for user, centroid in centroids.items()
    ]
    scores.sort(key=lambda item: (-item[1], item[0]))
    top2 = tuple(scores[:2])
    user, score = top2[0]
    margin = float(top2[0][1] - top2[1][1]) if len(top2) >= 2 else None
    if score >= thresholds.high:
        if margin is not None and margin < thresholds.margin:
            return Decision("unknown", score, "uncertain", user, margin=margin, top2=top2)
        return Decision(user, score, "accepted", user, margin=margin, top2=top2)
    if score >= thresholds.low:
        return Decision("unknown", score, "uncertain", user, margin=margin, top2=top2)
    return Decision("unknown", score, "unknown", user, margin=margin, top2=top2)


class SpeakerEngine:
    def __init__(
        self,
        *,
        primary: EmbeddingBackend,
        store: EmbeddingStore,
        thresholds: Thresholds,
        allowed_users: frozenset[str],
        shadow: bool = True,
        secondary: Optional[EmbeddingBackend] = None,
        secondary_thresholds: Optional[Thresholds] = None,
        min_audio_ms: int = 300,
        max_audio_seconds: float = 30.0,
        trimmer=None,
        capture_dir: Optional[Path] = None,
    ):
        if trimmer is not None and not shadow:
            raise ValueError("speech trimming is SHADOW-only")
        self.trimmer = trimmer
        self.primary = primary
        self.secondary = secondary
        self.store = store
        self.thresholds = thresholds
        self.secondary_thresholds = secondary_thresholds or thresholds
        self.allowed_users = allowed_users
        self.shadow = shadow
        self.min_audio_ms = min_audio_ms
        self.max_audio_seconds = max_audio_seconds
        self.capture_dir = Path(capture_dir) if capture_dir is not None else None

    def preload(self) -> None:
        if self.primary.ready and hasattr(self.primary, "preload"):
            self.primary.preload()
        if (
            self.secondary is not None
            and self.secondary.ready
            and hasattr(self.secondary, "preload")
        ):
            self.secondary.preload()

    def _validate_audio(self, audio: DecodedAudio) -> None:
        if audio.seconds * 1000.0 < self.min_audio_ms:
            raise ValueError(f"audio must be at least {self.min_audio_ms} ms")
        if audio.seconds > self.max_audio_seconds:
            raise ValueError(
                f"audio must be no longer than {self.max_audio_seconds:g} seconds"
            )
        if not np.isfinite(audio.samples).all():
            raise ValueError("audio contains non-finite samples")

    def _lowest(self, parts, sample_rate: int, user: str, *, windows=False) -> Optional[float]:
        """Lowest score for `user` over parts of a turn; a second voice in it lowers it."""
        centroid = normalize(self.store.centroids(self.primary.store_key)[user])
        batch = getattr(self.primary, "embed_windows", None)
        if windows and batch is not None:
            vectors = batch(parts, sample_rate)
            if len(vectors) != len(parts):
                raise ValueError("unexpected speaker window count")
        else:
            vectors = (self.primary.embed(part, sample_rate) for part in parts)
        return min((float(np.dot(normalize(row), centroid)) for row in vectors), default=None)

    @staticmethod
    def _windows(audio: DecodedAudio):
        size = int(WINDOW_SECONDS * audio.sample_rate)
        last = audio.samples.size - size
        starts = sorted({*range(0, last + 1, size // 2), last}) if last >= 0 else ()
        return [audio.samples[start : start + size] for start in starts]

    def identify(
        self, audio: DecodedAudio, device_id: str, windows: bool = False
    ) -> Dict[str, Any]:
        self._validate_audio(audio)
        original_ms = round(audio.seconds * 1000, 3)
        pieces, unscored_ms = [], None
        if self.trimmer is not None:
            if windows:
                pieces, unscored_ms = self.trimmer.split(audio)
            audio = self.trimmer.trim(audio)
        started = time.perf_counter()
        embedding = self.primary.embed(audio.samples, audio.sample_rate)
        decision = decide(
            embedding,
            self.store.centroids(self.primary.store_key),
            self.thresholds,
        )
        result = decision.as_dict()
        if windows and decision.candidate_user_id is not None:
            user = decision.candidate_user_id
            result["lowest_window"] = self._lowest(
                self._windows(audio), audio.sample_rate, user, windows=True
            )
            # Someone who adds two words is too short to fill a window.
            result["lowest_piece"] = self._lowest(pieces, audio.sample_rate, user)
            result["unscored_ms"] = unscored_ms
        result.update(
            {
                "device_id": device_id,
                "model": self.primary.name,
                "ms": round((time.perf_counter() - started) * 1000.0, 3),
                "enforced": not self.shadow,
                "vad": {"enabled": self.trimmer is not None, "input_ms": original_ms, "speech_ms": round(audio.seconds * 1000, 3)},
            }
        )

        if self.secondary is not None:
            try:
                secondary_embedding = self.secondary.embed(
                    audio.samples, audio.sample_rate
                )
                secondary_decision = decide(
                    secondary_embedding,
                    self.store.centroids(self.secondary.store_key),
                    self.secondary_thresholds,
                )
                shadow_result = secondary_decision.as_dict()
                shadow_result["model"] = self.secondary.name
                result["shadow_score"] = shadow_result
            except Exception as exc:  # secondary is never allowed to break primary
                _LOGGER.exception("TitaNet shadow scoring failed")
                result["shadow_error"] = type(exc).__name__
        return result

    def enroll(
        self,
        audio: DecodedAudio,
        user: str,
        *,
        device_class: str = "unknown",
        source_device: str = "",
    ) -> Dict[str, Any]:
        self._validate_audio(audio)
        if not _SAFE_USER.fullmatch(user):
            raise ValueError("user contains unsupported characters")
        if user not in self.allowed_users:
            raise PermissionError(f"enrollment is not allowed for user {user!r}")
        normalized_class = (device_class or "unknown").strip().lower()
        if normalized_class not in VALID_DEVICE_CLASSES:
            raise ValueError(
                f"device_class must be one of {sorted(VALID_DEVICE_CLASSES)}"
            )
        cleaned_source = (source_device or "").strip()
        if not _SAFE_SOURCE_DEVICE.fullmatch(cleaned_source):
            raise ValueError("source_device contains unsupported characters")

        started = time.perf_counter()
        if self.trimmer is not None:
            frames = audio.samples.size
            if np.count_nonzero(np.abs(audio.samples) >= 32767 / 32768) * 1000 > frames:
                raise ValueError("Audio is clipping. Move away from the microphone and try again.")
            audio = self.trimmer.trim(audio)
            if audio.seconds < 1.2:
                raise ValueError("Please record at least 1.2 seconds of speech.")
            if audio.samples.size * 3 < frames:
                raise ValueError("Too much silence. Start speaking as soon as recording begins.")
        speech_ms = round(audio.seconds * 1000.0, 3)
        primary_embedding = self.primary.embed(audio.samples, audio.sample_rate)
        secondary_embedding: Optional[np.ndarray] = None
        secondary_error: Optional[str] = None
        if self.secondary is not None:
            try:
                secondary_embedding = self.secondary.embed(
                    audio.samples, audio.sample_rate
                )
            except Exception as exc:
                _LOGGER.exception("TitaNet shadow enrollment failed")
                secondary_error = type(exc).__name__

        sample_meta = {
            "sample_id": uuid.uuid4().hex,
            "device_class": normalized_class,
            "source_device": cleaned_source,
            "created_at": round(time.time(), 3),
            "speech_ms": speech_ms,
        }
        count = self.store.add(
            self.primary.store_key, user, primary_embedding, sample_meta=sample_meta,
            check_reference=self.trimmer is not None,
        )
        result: Dict[str, Any] = {
            "user": user,
            "samples": count,
            "sample_id": sample_meta["sample_id"],
            "device_class": normalized_class,
            "source_device": cleaned_source,
            "speech_ms": speech_ms,
            "model": self.primary.name,
            "ms": round((time.perf_counter() - started) * 1000.0, 3),
        }
        if (self.secondary is not None) and (secondary_embedding is not None):
            secondary_count = self.store.add(
                self.secondary.store_key,
                user,
                secondary_embedding,
                sample_meta=sample_meta,
            )
            result["shadow_model"] = self.secondary.name
            result["shadow_samples"] = secondary_count
        elif secondary_error is not None:
            result["shadow_error"] = secondary_error
        return result

    def reset_user(self, user: str) -> Dict[str, Any]:
        if not _SAFE_USER.fullmatch(user):
            raise ValueError("user contains unsupported characters")
        if user not in self.allowed_users:
            raise PermissionError(f"reset is not allowed for user {user!r}")
        removed: list[str] = []
        if self.store.reset(self.primary.store_key, user):
            removed.append(self.primary.store_key)
        if self.secondary is not None and self.store.reset(
            self.secondary.store_key, user
        ):
            removed.append(self.secondary.store_key)
        _LOGGER.info("Audit: reset voiceprint user=%s removed_models=%s", user, removed)
        return {"user": user, "reset": True, "removed_models": removed}

    def delete_user(self, user: str) -> Dict[str, Any]:
        if not _SAFE_USER.fullmatch(user):
            raise ValueError("user contains unsupported characters")
        removed_models = self.store.delete_user(user)
        removed_captures = 0
        if self.capture_dir is not None:
            base = self.capture_dir.resolve()
            target = (base / user).resolve()
            if target.parent == base and target.is_dir():
                removed_captures = sum(1 for item in target.rglob("*") if item.is_file())
                shutil.rmtree(target)
        _LOGGER.info(
            "Audit: deleted voiceprint user=%s removed_models=%s removed_captures=%d",
            user,
            removed_models,
            removed_captures,
        )
        return {
            "user": user,
            "deleted": True,
            "removed_models": removed_models,
            "removed_captures": removed_captures,
        }

    def enrolled(self) -> Mapping[str, Mapping[str, int]]:
        return self.store.summary()

    def health(self) -> Dict[str, Any]:
        primary_ready = bool(self.primary.ready)
        result: Dict[str, Any] = {
            "status": "ok" if primary_ready else "model_missing",
            "ready": primary_ready,
            "shadow": self.shadow,
            "primary": {
                "model": self.primary.name,
                "ready": primary_ready,
                "loaded": bool(self.primary.loaded),
            },
            "titanet_enabled": self.secondary is not None,
            "enrollment_quality": self.trimmer is not None,
        }
        if self.secondary is not None:
            result["secondary"] = {
                "model": self.secondary.name,
                "ready": bool(self.secondary.ready),
                "loaded": bool(self.secondary.loaded),
            }
        return result
