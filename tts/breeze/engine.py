"""One GPU worker thread that speaks jobs in order.

Everything that touches CUDA (load, graph capture, sampling) stays on this
thread. A job hands PCM to its listener as it is made and stops at the next
frame once cancelled, so a barge-in frees the voice in well under a second.
"""

from __future__ import annotations

from itertools import chain
import logging
import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from typing import Protocol

import numpy as np

import speech
from registry import Voice

log = logging.getLogger("breeze")
PAUSE_MS = 120
TAIL_MS = 180
STUCK_SECONDS = 60
WATCH_SECONDS = 5


class Backend(Protocol):
    def speak(self, text: str, voice: Voice) -> Iterator[np.ndarray]: ...
    def clear_cache(self) -> None: ...


class Job:
    """`emit` gets PCM bytes, then None at the end or an exception on failure."""

    def __init__(self, chunks: list[str], voice: Voice, emit: Callable[[bytes | None | Exception], None],
                 profile: str | None = None):
        self.profile = profile
        self.chunks, self.voice, self.emit = chunks, voice, emit
        self.cancelled = threading.Event()
        self.created = time.monotonic()

    def cancel(self) -> None:
        self.cancelled.set()


def house_frames(stream: Iterator[np.ndarray], cancelled: threading.Event) -> Iterator[np.ndarray]:
    """Lift unusually quiet designed speech without turning up pauses.

    The first 160 ms often contains only a soft consonant. Measure two
    frames together, then only reduce the boost if a louder vowel arrives.
    The configured voice gain and peak limiter still run after this.
    """
    target = 0.36  # about -12 dBFS after the house voice gain
    start = []
    for _ in range(2):
        if cancelled.is_set():
            return
        frame = next(stream, None)
        if frame is None:
            break
        start.append(frame.copy())
    peak = max((np.max(np.abs(x), initial=0.) for x in start), default=0.)
    boost = min(8., max(1., target / peak)) if peak > .005 else 1.
    for frame in chain(start, stream):
        if boost > 1.:
            peak = np.max(np.abs(frame), initial=0.)
            reduced = min(boost, max(1., target / peak)) if peak > 0 else boost
            adjusted = frame * reduced
            if reduced < boost:
                # Smooth the transition over at most five milliseconds.
                n = min(frame.size, speech.SAMPLE_RATE // 200)
                adjusted.flat[:n] = frame.flat[:n] * np.linspace(boost, reduced, n)
            frame, boost = adjusted, reduced
        yield frame
        if cancelled.is_set():
            return


class Engine:
    def __init__(self, load: Callable[[], Backend], die: Callable[[int], None] = os._exit):
        self._load, self._die = load, die
        self._jobs: queue.Queue[Job | None] = queue.Queue()
        self._progress: float | None = None
        self._failures = 0
        self.ready = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, name="breeze-gpu", daemon=True).start()
        threading.Thread(target=self._watch, name="breeze-watch", daemon=True).start()

    def submit(self, job: Job) -> Job:
        self._jobs.put(job)
        return job

    def clear_cache(self):
        # Ordered after previously admitted jobs, before the next catalog's jobs.
        self._jobs.put(None)

    def status(self) -> str:
        if not self.ready.is_set():
            return "loading"
        since = self._progress
        return "stuck" if since is not None and time.monotonic() - since > STUCK_SECONDS else "ok"

    def _watch(self) -> None:
        # A hung GPU call never raises, so only leaving lets systemd restart us.
        while self.status() != "stuck":
            time.sleep(WATCH_SECONDS)
        log.error("no speech progress for over %ds, restarting", STUCK_SECONDS)
        self._die(1)

    def _run(self) -> None:
        try:
            backend = self._load()
        except BaseException:
            log.exception("load failed")
            self._die(1)
            return
        self.ready.set()
        while True:
            job = self._jobs.get()
            if job is None:
                backend.clear_cache()
            else:
                self.handle(job, backend)

    def handle(self, job: Job, backend: Backend) -> None:
        if job.cancelled.is_set():
            return
        self._progress = time.monotonic()
        try:
            self._speak(job, backend)
        except Exception as exc:
            log.exception("speech failed")
            job.emit(exc)
            self._failures += 1
            if self._failures >= 2:
                # Twice in a row means a sick GPU context. systemd restarts us clean.
                self._die(1)
        else:
            self._failures = 0
            job.emit(None)
        finally:
            self._progress = None

    def _speak(self, job: Job, backend: Backend) -> None:
        gain, first, samples = job.voice.gain(job.profile), None, 0
        for index, text in enumerate(job.chunks):
            if index:
                job.emit(speech.silence(PAUSE_MS))
            budget = int(speech.max_seconds(text) * speech.SAMPLE_RATE)
            stream = backend.speak(text, job.voice)
            try:
                level_house = job.voice.name == "house" and job.voice.instruction and job.profile is None
                frames = house_frames(stream, job.cancelled) if level_house else stream
                for audio in frames:
                    if job.cancelled.is_set():
                        log.info("cancelled after %.2fs of audio", samples / speech.SAMPLE_RATE)
                        return
                    self._progress = time.monotonic()
                    first = first or self._progress - job.created
                    job.emit(speech.finish(audio, gain, limit_peak=job.profile is None))
                    samples += len(audio)
                    budget -= len(audio)
                    if budget <= 0:
                        log.warning("cut a runaway reading of %d characters", len(text))
                        break
            finally:
                stream.close()
            if job.cancelled.is_set():
                return
        if not samples:
            raise RuntimeError("model returned no audio")
        job.emit(speech.silence(TAIL_MS))
        log.info("spoke voice=%s chunks=%d audio=%.2fs first=%.0fms total=%.2fs", job.voice, len(job.chunks),
                 samples / speech.SAMPLE_RATE, first * 1000, time.monotonic() - job.created)
