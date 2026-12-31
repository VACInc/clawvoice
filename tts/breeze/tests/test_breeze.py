import io
import queue
import sys
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import engine  # noqa: E402
import speech  # noqa: E402
from registry import Voice

TEST_VOICE = Voice("tars", 0, 0, "", (), instruction="test")


class Fake:
    def __init__(self, seconds=0.5, error=None):
        self.seconds, self.error, self.closed, self.made, self.texts = seconds, error, 0, 0, []

    def clear_cache(self):
        pass

    def speak(self, text, voice):
        self.texts.append(text)
        try:
            for _ in range(round(self.seconds / 0.1)):
                if self.error:
                    raise self.error
                self.made += 1
                yield np.full(2400, 0.1, dtype=np.float32)
        finally:
            self.closed += 1


def run(backend, chunks, cancel_after=None):
    got, died = [], []
    eng = engine.Engine(lambda: backend, die=died.append)

    def emit(item):
        got.append(item)
        if cancel_after and len(got) == cancel_after:
            job.cancel()
    job = engine.Job(chunks, TEST_VOICE, emit)
    eng.handle(job, backend)
    return got, died, eng


class Text(unittest.TestCase):
    def test_short_text_stays_whole(self):
        self.assertEqual(speech.split_text(" Back online.  All good. "), ["Back online. All good."])

    def test_long_text_splits_on_sentences_and_keeps_every_word(self):
        text = "The garage door is closed and locked. " * 20
        chunks = speech.split_text(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 300 and c.endswith(".") for c in chunks))
        self.assertEqual(" ".join(chunks), text.strip())

    def test_run_on_text_still_fits(self):
        text = "word " * 200
        self.assertTrue(all(len(c) <= 300 for c in speech.split_text(text)))
        self.assertEqual(" ".join(speech.split_text(text)), text.strip())

    def test_markup_goes_but_comparisons_stay(self):
        self.assertEqual(speech.split_text("**Hi** <b>VAC</b>"), ["Hi VAC"])
        self.assertEqual(speech.split_text("5 < 10 and 20 > 3"), ["5 < 10 and 20 > 3"])

    def test_nothing_to_say(self):
        self.assertEqual(speech.split_text(" ... "), [])


class Audio(unittest.TestCase):
    def test_gain_and_soft_limit(self):
        half = np.frombuffer(speech.finish(np.array([0.1]), 6.0206), "<i2")[0]
        self.assertAlmostEqual(half / 32767, 0.2, places=3)
        loud = np.frombuffer(speech.finish(np.array([0.9, -0.9, 5.0]), 6.0), "<i2") / 32767
        self.assertTrue((np.abs(loud) <= 1).all() and loud[0] > 0.84 and loud[1] < -0.84)

    def test_wav_header_reads_back(self):
        with wave.open(io.BytesIO(speech.wav_header(480) + speech.silence(10))) as wav:
            self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getnframes()), (24000, 1, 240))

    def test_formats(self):
        self.assertEqual([speech.audio_format(x) for x in (None, "PCM16", "mpeg", "aac", "wav")],
                         ["mp3", "pcm", "mp3", "mp3", "wav"])
        self.assertIn("atempo=1.1500", speech.ffmpeg_args("mp3", 48000, 1.15))
        self.assertNotIn("-filter:a", speech.ffmpeg_args("mp3", 48000, 1.0))

    def test_small_speaker_profile(self):
        args = speech.ffmpeg_args("flac", 48000, 1.1, "small_speaker")
        chain = args[args.index("-filter:a") + 1]
        self.assertTrue(chain.startswith("atempo=1.1000,"))
        self.assertIn("highpass=f=220", chain)
        self.assertIn("alimiter=limit=0.89", chain)
        self.assertEqual(speech.ffmpeg_args("flac", 48000, 1.0, "nonsense"), speech.ffmpeg_args("flac", 48000, 1.0))
        self.assertEqual(speech.output_profile("small_speaker"), "small_speaker")
        self.assertIsNone(speech.output_profile("loud"))
        self.assertIsNone(speech.output_profile(None))

    def test_small_speaker_is_louder_without_clipping(self):
        import shutil, subprocess
        if not shutil.which("ffmpeg"):
            self.skipTest("no ffmpeg")
        t = np.arange(speech.SAMPLE_RATE * 2) / speech.SAMPLE_RATE
        voice = (0.05 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.4 * (t % 0.5 < 0.01))
        pcm = speech.finish(voice, 0.0)
        def run(profile):
            out = subprocess.run(speech.ffmpeg_args("pcm", speech.SAMPLE_RATE, 1.0, profile), input=pcm,
                                 capture_output=True, check=True).stdout
            return np.frombuffer(out, "<i2").astype(np.float32) / 32767
        plain, small = run(None), run("small_speaker")
        rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
        self.assertGreater(rms(small), 2 * rms(plain))
        self.assertLessEqual(float(np.max(np.abs(small))), 0.9)


class Speaking(unittest.TestCase):
    def test_first_frame_time_is_elapsed(self):
        eng = engine.Engine(lambda: None)
        job = engine.Job(["Hi."], TEST_VOICE, lambda item: None)
        job.created = 10.0
        with mock.patch.object(engine.time, "monotonic", return_value=10.125), self.assertLogs("breeze") as logs:
            eng.handle(job, Fake())
        self.assertIn("first=125ms", logs.output[-1])

    def test_streams_in_order_then_ends(self):
        backend = Fake()
        got, died, eng = run(backend, ["One.", "Two."])
        self.assertIsNone(got[-1])
        self.assertEqual(backend.texts, ["One.", "Two."])
        audio = sum(len(b) for b in got[:-1]) / 48000
        self.assertAlmostEqual(audio, 1.0 + 0.12 + 0.18, places=2)
        self.assertEqual(died, [])

    def test_barge_in_stops_at_the_next_frame(self):
        backend = Fake(seconds=5)
        got, _, eng = run(backend, ["A long answer that nobody wants. " * 5, "More."], cancel_after=2)
        self.assertLessEqual(backend.made, 3)
        self.assertEqual((backend.closed, len(backend.texts)), (1, 1))

    def test_cancelled_while_queued_never_speaks(self):
        backend, eng = Fake(), None
        eng = engine.Engine(lambda: backend)
        job = engine.Job(["One."], TEST_VOICE, lambda item: self.fail("spoke"))
        job.cancel()
        eng.handle(job, backend)
        self.assertEqual(backend.texts, [])

    def test_runaway_reading_is_cut(self):
        backend = Fake(seconds=60)
        got, _, _ = run(backend, ["Done."])
        self.assertLess(sum(len(b) for b in got[:-1]) / 48000, 5)
        self.assertEqual(backend.closed, 1)

    def test_one_failure_reports_two_in_a_row_restart(self):
        backend, died, got = Fake(error=RuntimeError("cuda")), [], []
        eng = engine.Engine(lambda: backend, die=died.append)
        eng.handle(engine.Job(["One."], TEST_VOICE, got.append), backend)
        self.assertIsInstance(got[0], RuntimeError)
        self.assertEqual(died, [])
        eng.handle(engine.Job(["One."], TEST_VOICE, got.append), backend)
        self.assertEqual(died, [1])

    def test_a_good_reading_clears_the_failure_count(self):
        bad, good, died = Fake(error=RuntimeError("x")), Fake(), []
        eng = engine.Engine(lambda: good, die=died.append)
        for backend in (bad, good, bad):
            eng.handle(engine.Job(["One."], TEST_VOICE, lambda item: None), backend)
        self.assertEqual(died, [])

    def test_silent_model_is_a_failure(self):
        got, _, _ = run(Fake(seconds=0), ["One."])
        self.assertIsInstance(got[-1], RuntimeError)

    def test_status(self):
        eng = engine.Engine(lambda: None)
        self.assertEqual(eng.status(), "loading")
        eng.ready.set()
        self.assertEqual(eng.status(), "ok")
        eng._progress = 0.0
        engine.time, real = type("T", (), {"monotonic": staticmethod(lambda: 61.0)}), engine.time
        try:
            self.assertEqual(eng.status(), "stuck")
        finally:
            engine.time = real


class Watchdog(unittest.TestCase):
    def start(self, backend):
        died = queue.Queue()
        eng = engine.Engine(lambda: backend, die=died.put)
        eng.start()
        self.assertTrue(eng.ready.wait(5))
        return eng, died

    def test_hung_gpu_call_restarts_the_service_once(self):
        release, got = threading.Event(), []

        class Hung(Fake):
            def speak(self, text, voice):
                yield np.full(2400, 0.1, dtype=np.float32)
                release.wait(10)

        with mock.patch.multiple(engine, create=True, STUCK_SECONDS=0.1, WATCH_SECONDS=0.01), \
                self.assertLogs("breeze", "ERROR"):
            eng, died = self.start(Hung())
            try:
                eng.submit(engine.Job(["One."], TEST_VOICE, got.append))
                self.assertEqual(died.get(timeout=5), 1)
                self.assertEqual(eng.status(), "stuck")
                time.sleep(0.05)
                self.assertTrue(died.empty())
            finally:
                release.set()
        self.assertIsInstance(got[0], bytes)

    def test_idle_and_steady_speech_are_left_alone(self):
        class Slow(Fake):
            def speak(self, text, voice):
                for _ in range(20):
                    time.sleep(0.05)
                    yield np.full(2400, 0.1, dtype=np.float32)

        done = threading.Event()
        with mock.patch.multiple(engine, create=True, STUCK_SECONDS=0.6, WATCH_SECONDS=0.01):
            eng, died = self.start(Slow())
            eng.submit(engine.Job(["A line of words to say."], TEST_VOICE, lambda item: item is None and done.set()))
            self.assertTrue(done.wait(5))
            time.sleep(0.7)
            self.assertTrue(died.empty())


if __name__ == "__main__":
    unittest.main()
