"""Flat-file enrollment embedding store."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol

import numpy as np

_LOGGER = logging.getLogger(__name__)
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_DIR_MODE = 0o700
_FILE_MODE = 0o600


def normalize(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("embedding has zero or non-finite norm")
    return np.ascontiguousarray(value / norm, dtype=np.float32)


class EmbeddingStore(Protocol):
    def add(
        self,
        model_key: str,
        user: str,
        embedding: np.ndarray,
        *,
        sample_meta: Optional[Mapping[str, Any]] = None,
        check_reference: bool = False,
    ) -> int:
        """Append an embedding and return the user's sample count."""

    def centroids(self, model_key: str) -> Mapping[str, np.ndarray]:
        """Return normalized per-user average embeddings."""

    def summary(self) -> Mapping[str, Mapping[str, int]]:
        """Return model -> user -> sample count."""

    def reset(self, model_key: str, user: str) -> bool:
        """Remove a user's stored samples for one model. Returns True if removed."""

    def delete_user(self, user: str) -> list[str]:
        """Remove a user's stored samples across all models. Returns removed model keys."""


class FlatFileEmbeddingStore:
    """One NPY plus one metadata JSON file per model/user pair."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True, mode=_DIR_MODE)
        os.chmod(self.root, _DIR_MODE)
        self._lock = threading.RLock()

    @staticmethod
    def _validate_component(value: str, label: str) -> None:
        if not _SAFE_COMPONENT.fullmatch(value):
            raise ValueError(f"invalid {label}: {value!r}")

    def _path(self, model_key: str, user: str) -> Path:
        self._validate_component(model_key, "model key")
        self._validate_component(user, "user")
        return self.root / f"{model_key}--{user}.npy"

    @staticmethod
    def _load_matrix(path: Path) -> np.ndarray:
        matrix = np.load(path, allow_pickle=False)
        if (matrix.ndim != 2) or (matrix.shape[0] < 1) or (matrix.shape[1] < 1):
            raise ValueError(f"invalid embedding matrix in {path.name}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"non-finite embedding in {path.name}")
        return np.asarray(matrix, dtype=np.float32)

    @staticmethod
    def _open_private_temp(temp_path: Path):
        fd = os.open(
            str(temp_path),
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            _FILE_MODE,
        )
        os.chmod(temp_path, _FILE_MODE)
        return os.fdopen(fd, "wb")

    @staticmethod
    def _load_sample_records(metadata_path: Path, existing_rows: int) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        legacy_ts: Optional[float] = None
        if metadata_path.is_file():
            try:
                loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    legacy_ts = loaded.get("updated_at")
                    raw = loaded.get("sample_records")
                    if isinstance(raw, list):
                        records = [dict(item) for item in raw if isinstance(item, dict)]
            except Exception:
                _LOGGER.warning("Ignoring unreadable metadata file %s", metadata_path.name)
        while len(records) < existing_rows:
            records.append(
                {
                    "sample_id": f"legacy-{len(records) + 1}",
                    "device_class": "unknown",
                    "source_device": "",
                    "created_at": legacy_ts,
                    "speech_ms": None,
                }
            )
        return records[:existing_rows]

    def add(
        self,
        model_key: str,
        user: str,
        embedding: np.ndarray,
        *,
        sample_meta: Optional[Mapping[str, Any]] = None,
        check_reference: bool = False,
    ) -> int:
        value = normalize(embedding)
        path = self._path(model_key, user)
        metadata_path = path.with_suffix(".json")
        with self._lock:
            os.chmod(self.root, _DIR_MODE)
            if path.exists():
                current = self._load_matrix(path)
                if current.shape[1] != value.size:
                    raise ValueError(
                        f"embedding dimension changed from {current.shape[1]} "
                        f"to {value.size} for {model_key}/{user}"
                    )
                existing_rows = int(current.shape[0])
                if check_reference:
                    # Compare and append under the same lock, even for simultaneous uploads.
                    if existing_rows >= 20:
                        raise ValueError("All 20 sample slots are full. Your saved samples are unchanged.")
                    anchor = normalize(current[:2].mean(axis=0))
                    if float(np.dot(anchor, value)) < 0.55:
                        raise ValueError("Voice did not match the first samples. Try again in a quiet spot.")
                matrix = np.concatenate((current, value[None, :]), axis=0)
            else:
                existing_rows = 0
                matrix = value[None, :]

            records = self._load_sample_records(metadata_path, existing_rows)
            now = time.time()
            record: dict[str, Any] = {
                "sample_id": uuid.uuid4().hex,
                "device_class": "unknown",
                "source_device": "",
                "created_at": round(now, 3),
                "speech_ms": None,
            }
            if sample_meta is not None:
                record.update(dict(sample_meta))
            records.append(record)

            token = uuid.uuid4().hex
            temp_path = path.with_name(f".{path.name}.{token}.tmp")
            with self._open_private_temp(temp_path) as temp_file:
                np.save(temp_file, matrix, allow_pickle=False)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(temp_path, path)
            os.chmod(path, _FILE_MODE)

            metadata = {
                "model": model_key,
                "user": user,
                "samples": int(matrix.shape[0]),
                "dimension": int(matrix.shape[1]),
                "updated_at": now,
                "sample_records": records,
            }
            metadata_temp = metadata_path.with_name(
                f".{metadata_path.name}.{token}.tmp"
            )
            encoded = (json.dumps(metadata, sort_keys=True) + "\n").encode("utf-8")
            with self._open_private_temp(metadata_temp) as temp_file:
                temp_file.write(encoded)
                temp_file.flush()
                os.fsync(temp_file.fileno())
            os.replace(metadata_temp, metadata_path)
            os.chmod(metadata_path, _FILE_MODE)
            return int(matrix.shape[0])

    def reset(self, model_key: str, user: str) -> bool:
        path = self._path(model_key, user)
        metadata_path = path.with_suffix(".json")
        removed = False
        with self._lock:
            for target in (path, metadata_path):
                if target.exists():
                    target.unlink()
                    removed = True
        return removed

    def delete_user(self, user: str) -> list[str]:
        self._validate_component(user, "user")
        suffix = f"--{user}"
        removed_models: set[str] = set()
        with self._lock:
            for ext in (".npy", ".json"):
                for path in sorted(self.root.glob(f"*{suffix}{ext}")):
                    stem = path.stem
                    if not stem.endswith(suffix):
                        continue
                    model_key = stem[: -len(suffix)]
                    try:
                        self._validate_component(model_key, "model key")
                    except ValueError:
                        continue
                    path.unlink()
                    removed_models.add(model_key)
        return sorted(removed_models)

    def centroids(self, model_key: str) -> Mapping[str, np.ndarray]:
        self._validate_component(model_key, "model key")
        result: Dict[str, np.ndarray] = {}
        prefix = f"{model_key}--"
        with self._lock:
            for path in sorted(self.root.glob(f"{prefix}*.npy")):
                user = path.stem[len(prefix) :]
                try:
                    self._validate_component(user, "user")
                    matrix = self._load_matrix(path)
                    result[user] = normalize(matrix.mean(axis=0))
                except Exception:  # fail closed if one enrollment file is corrupt
                    _LOGGER.exception("Ignoring invalid enrollment file %s", path.name)
        return result

    def summary(self) -> Mapping[str, Mapping[str, int]]:
        result: Dict[str, Dict[str, int]] = {}
        with self._lock:
            for path in sorted(self.root.glob("*.npy")):
                try:
                    model_key, user = path.stem.split("--", 1)
                    self._validate_component(model_key, "model key")
                    self._validate_component(user, "user")
                    matrix = self._load_matrix(path)
                except Exception:
                    _LOGGER.exception("Ignoring invalid enrollment file %s", path.name)
                    continue
                result.setdefault(model_key, {})[user] = int(matrix.shape[0])
        return result
