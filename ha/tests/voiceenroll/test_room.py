"""No microphone, network, credentials, model or service calls."""
import asyncio
import base64
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

TARGET = "assist_satellite.test_assist_satellite"
SOURCE = Path(__file__).resolve().parents[2] / "pyscript/voiceenroll.py"


class Satellite:
    state = "idle"
    entity_id = TARGET
    available = True
    supported_features = 3
    _pipeline_task = _ask_question_future = None
    _is_announcing = False
    _run_has_tts = True
    platform = NS(platform_name="esphome")

    def __init__(self):
        self.events = []
        self.calls = []
        self.chunks = [b"AB" * 16000] * 8
        self.options = {"start_stage": "stt", "wake_word_phrase": None}

    async def async_accept_pipeline_from_satellite(self, **kwargs):
        raise AssertionError("normal pipeline would retain enrollment audio")

    def _internal_on_pipeline_event(self, e):
        self.events.append(e.type)
        if e.type == "stt-end":
            self._ask_question_future.set_result(e.data["stt_output"]["text"])
        if e.type == "run-end" and not self._ask_question_future.done():
            self._ask_question_future.set_result(None)

    async def async_internal_ask_question(self, question, **kwargs):
        async def frames():
            for chunk in self.chunks:
                yield chunk
        self.calls.append(question)
        self._ask_question_future = asyncio.get_running_loop().create_future()
        try:
            await self.async_accept_pipeline_from_satellite(audio_stream=frames(), **self.options)
            return await self._ask_question_future
        finally:
            self._ask_question_future = None


class Room(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.device = Satellite()
        self.user = NS(is_admin=True, is_active=True)
        self.mute = NS(state="off")
        self.hass = NS(data={"assist_satellite": NS(entities=[self.device])},
                       states=NS(get=lambda name: self.mute if name=="switch.test_mute" else NS(attributes={"user_id":"owner"})),
                       auth=NS(async_get_user=AsyncMock(return_value=self.user)),
                       services=Mock())
        self.hass.services.has_service.return_value = False
        kinds = NS(RUN_START="run-start", STT_START="stt-start", STT_END="stt-end",
                   STT_VAD_END="vad-end", RUN_END="run-end")
        self.vad = NS(Process10ms=Mock(return_value=.9))
        self.segmenter = NS(process=Mock(return_value=True))
        types = {"pymicro_vad":NS(MicroVad=lambda:self.vad),
                 "homeassistant.components.assist_pipeline.vad":NS(
                     VoiceCommandSegmenter=lambda:self.segmenter),
                 "custom_components.pyscript.function":NS(Function=NS(hass=self.hass)),
                 "homeassistant.core":NS(SupportsResponse=NS(ONLY="only")),
                 "homeassistant.components.assist_pipeline":NS(
                     PipelineStage=NS(STT="stt"), PipelineEventType=kinds,
                     PipelineEvent=lambda kind, data=None: NS(type=kind, data=data))}
        self.enterContext(patch.dict(sys.modules, types))
        spec = importlib.util.spec_from_file_location("room", SOURCE)
        self.room = importlib.util.module_from_spec(spec)
        self.room.pyscript_compile = lambda x: x
        self.room.time_trigger = lambda *_: lambda x: x
        spec.loader.exec_module(self.room)
        self.room.SATELLITES = {TARGET:"switch.test_mute"}
        self.room.install()
        args, kw = self.hass.services.async_register.call_args
        self.assertEqual(args[:2], ("voiceenroll", "prompt"))
        self.assertEqual(kw["supports_response"], "only")
        self.handler = args[2]

    async def request(self, uid="owner", **overrides):
        data = dict(satellite=TARGET, prompt=0, capture=True)
        data.update(overrides)
        return await self.handler(NS(context=NS(user_id=uid), data=data))

    async def watch(self, uid="owner", **extra):
        handlers = {call.args[1]:call.args[2] for call in self.hass.services.async_register.call_args_list}
        self.assertIn("watch", handlers)
        return await handlers["watch"](NS(context=NS(user_id=uid), data={"satellite":TARGET, **extra}))

    def turn(self, cid="real", target=TARGET, age=0, pending=False):
        import time
        now = time.monotonic() - age
        turn = NS(satellite=target, started=now, heard_at=now, heard="private", used=False,
                  voice=asyncio.get_running_loop().create_future())
        if not pending:
            turn.voice.set_result(dict(user="person",score=.78,margin=.31,lowest_window=.61,
                lowest_piece=.52,speech_ms=2000,unscored_ms=0, text="private",
                top2=[dict(user_id="person",score=.78,extra="private"),dict(user_id="other",score=.47)]))
        self.hass.data.setdefault("voiceturn",{})[cid] = turn
        return turn

    async def test_watch_only_next_real_score_on_requested_device(self):
        previous = self.turn()
        task = asyncio.create_task(self.watch())
        await asyncio.sleep(0)
        self.turn("voicetest-synthetic")
        self.turn("another", "assist_satellite.other")
        await asyncio.sleep(.12)
        self.assertFalse(task.done())
        current = self.turn()
        reply = await asyncio.wait_for(task,1)
        self.assertEqual(reply["status"],"scored")
        self.assertEqual(reply["satellite"],TARGET)
        self.assertEqual(reply["scores"], dict(user="person",score=.78,margin=.31,lowest_window=.61,
            lowest_piece=.52,speech_ms=2000,unscored_ms=0,
            top2=[dict(user_id="person",score=.78),dict(user_id="other",score=.47)]))
        self.assertNotIn("private",str(reply))
        self.assertFalse(previous.used or current.used)
        self.assertFalse(self.device.calls)
        self.clean()

    async def test_watch_checks_account_mute_scope_and_overlapping_guides(self):
        for uid in (None,"someone"):
            self.assertEqual((await self.watch(uid))["status"],"denied")
        self.user.is_admin = False
        self.assertEqual((await self.watch())["status"],"denied")
        self.user.is_admin = True
        for bad in [dict(capture=True), dict(satellite="other"),dict(context="other")]:
            self.assertEqual((await self.watch(**bad))["status"],"invalid")
        self.mute.state = "on"
        self.assertEqual((await self.watch())["status"],"muted")
        self.mute.state = "off"
        task = asyncio.create_task(self.watch())
        await asyncio.sleep(0)
        self.assertEqual((await self.request())["status"],"busy")
        self.assertEqual((await self.watch())["status"],"busy")
        self.mute.state = "on"
        self.turn()
        self.assertNotIn("scores", await asyncio.wait_for(task,1))
        self.assertFalse(self.device.calls)
        self.clean()

    async def test_watch_does_not_cancel_or_accept_a_late_score(self):
        task = asyncio.create_task(self.watch())
        await asyncio.sleep(0)
        turn = self.turn(pending=True)
        self.assertEqual((await asyncio.wait_for(task,1))["status"],"incomplete")
        self.assertFalse(turn.voice.done())
        self.clean()

    async def test_watch_incomplete_voice_measurements_and_unavailable_stream(self):
        for sample in (None, {}, {"user":"alice", "top2":[]},
                       {"user":"alice","top2":[{"user_id":"alice","score":.91},None]}):
            task = asyncio.create_task(self.watch())
            await asyncio.sleep(0)
            turn = self.turn(pending=True)
            turn.voice.set_result(sample)
            self.assertEqual((await asyncio.wait_for(task,1))["status"], "incomplete")
            self.clean()

    async def test_watch_waits_for_transcription_and_does_not_claim_the_turn(self):
        task = asyncio.create_task(self.watch())
        await asyncio.sleep(0)
        turn = self.turn(pending=True)
        turn.heard_at = None
        await asyncio.sleep(.08)
        self.assertFalse(task.done())
        import time
        turn.heard_at = time.monotonic()
        turn.voice.set_result(self.turn("voicetest-other").voice.result())
        self.assertEqual((await asyncio.wait_for(task,1))["status"], "scored")
        self.assertFalse(turn.used)
        self.assertFalse(self.device.calls)
        self.clean()

    async def test_watch_replacement_and_cancellation_leave_ordinary_voice_alone(self):
        task = asyncio.create_task(self.watch())
        await asyncio.sleep(0)
        first = self.turn(pending=True)
        await asyncio.sleep(.08)
        second = self.turn()
        first.voice.set_result(second.voice.result())
        self.assertEqual((await asyncio.wait_for(task,1))["status"],"incomplete")
        self.clean()
        task = asyncio.create_task(self.watch())
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.clean()

    def clean(self):
        self.assertNotIn("async_accept_pipeline_from_satellite", vars(self.device))
        self.assertNotIn("voiceenroll_active", self.hass.data)

    async def test_one_question_no_pipeline(self):
        result = await self.request()
        self.assertEqual(result["satellite"], TARGET)
        self.assertEqual(result["phrase"], self.room.PHRASES[0])
        self.assertEqual(base64.b64decode(result["pcm"]), b"AB" * 112000)
        self.assertEqual(self.device.events, ["run-start","stt-start","vad-end","stt-end","run-end"])
        self.assertIn("record",self.device.calls[0].lower())
        self.assertFalse(self.device._run_has_tts)
        self.clean()

    async def test_readiness_is_silent(self):
        for val in (False, None, "true", 1):
            result = await self.request(capture=val)
            self.assertNotIn("pcm", result)
            self.assertEqual(result["status"], "ready")
        self.assertFalse(self.device.calls)
        self.clean()

    async def test_unlinked_or_inactive(self):
        for uid in (None, "other"):
            self.assertEqual((await self.request(uid))["status"], "denied")
        for attr in ("is_admin", "is_active"):
            setattr(self.user,attr,False)
            self.assertEqual((await self.request())["status"], "denied")
            setattr(self.user,attr,True)
        self.assertFalse(self.device.calls)

    async def test_exact_request(self):
        for values in (dict(satellite="other"), dict(prompt=-1),dict(prompt=9),dict(prompt=True),
                       dict(prompt="1"),dict(context="other")):
            self.assertEqual((await self.request(**values))["status"], "invalid")
        self.assertFalse(self.device.calls)

    async def test_muted_device_never_listens(self):
        for value in ("on","unavailable","unknown",None):
            self.mute = NS(state=value) if value else None
            for capture in (False,True):
                reply = await self.request(capture=capture)
                self.assertEqual(reply["status"],"muted" if value=="on" else "unavailable")
        self.assertFalse(self.device.calls)
        self.clean()

    async def test_mute_during_answer_discards_audio(self):
        original = self.device.async_internal_ask_question
        async def switch(**kw):
            self.mute.state = "on"
            return await original(**kw)
        self.device.async_internal_ask_question = switch
        result = await self.request()
        self.assertNotIn("pcm", result)
        self.clean()

    async def test_five_observation_sentences_differ_from_enrollment(self):
        heard = set()
        for index in range(9):
            info = await self.request(prompt=index,capture=False)
            self.assertEqual(info["status"], "ready")
            heard.add(info["phrase"])
        self.assertEqual(len(heard),9)
        self.assertEqual(self.device.calls,[])

    async def test_stop_when_speech_ends_even_with_split_frames(self):
        self.device.chunks = [b"AB" * 257] * 400
        self.segmenter.process.side_effect = [True] * 249 + [False]
        result = await self.request()
        self.assertEqual(base64.b64decode(result["pcm"]), b"AB" * 40000)
        self.assertEqual(self.vad.Process10ms.call_count,250)
        self.vad.Process10ms.assert_called_with(b"AB"*160)
        self.segmenter.process.assert_called_with(.01,.9)
        self.clean()

    async def test_unavailable_or_busy(self):
        for key, bad in (("state","listening"),("available",False),("supported_features",1),
                         ("_is_announcing",True),("_ask_question_future",object()),
                         ("_pipeline_task",asyncio.get_running_loop().create_future())):
            with patch.object(self.device,key,bad):
                self.assertNotIn("pcm",await self.request())
        self.assertFalse(self.device.calls)

    async def test_no_wake_or_wrong_stage(self):
        for options in (dict(start_stage="wake_word"),dict(start_stage="stt",wake_word_phrase="hey"),
                        dict(start_stage="stt",wake_word_audio_ms=30)):
            self.device.options = options
            self.assertNotIn("pcm",await self.request())
            self.clean()

    async def test_reject_short_or_odd_pcm(self):
        for chunks in ([],[b"AB"*19199],[b"AB"*28000+b"x"]):
            self.device.chunks = chunks
            self.assertNotIn("pcm",await self.request())
            self.clean()

    async def test_timeout_and_cancel(self):
        for err in (TimeoutError(), RuntimeError("unavailable"), asyncio.CancelledError()):
            self.device.async_internal_ask_question = AsyncMock(side_effect=err)
            if isinstance(err,asyncio.CancelledError):
                with self.assertRaises(asyncio.CancelledError):
                    await self.request()
            else:
                self.assertNotIn("pcm",await self.request())
            self.clean()

    async def test_stale_receiver_cannot_read_a_later_question(self):
        original = self.device.async_internal_ask_question

        async def save_receiver(**kw):
            self.saved = self.device.async_accept_pipeline_from_satellite
            return await original(**kw)

        self.device.async_internal_ask_question = save_receiver
        await self.request()
        future = self.device._ask_question_future = asyncio.get_running_loop().create_future()
        self.device.events.clear()
        async def other():
            raise AssertionError("stale receiver consumed a different turn")
            yield b""
        self.device._run_has_tts = True
        await self.saved(audio_stream=other(), start_stage="stt")
        self.assertFalse(future.done())
        self.assertFalse(self.device.events)
        self.assertTrue(self.device._run_has_tts)
        self.clean()

    async def test_unused_receiver_expires_after_a_cancelled_prompt(self):
        async def remember(**kw):
            self.saved = self.device.async_accept_pipeline_from_satellite
            raise TimeoutError
        self.device.async_internal_ask_question = remember
        self.assertEqual((await self.request())["status"], "retry")
        future = self.device._ask_question_future = asyncio.get_running_loop().create_future()
        await self.saved(audio_stream=None, start_stage="stt")
        self.assertFalse(future.done())
        self.assertTrue(self.device._run_has_tts)
        self.clean()

    async def test_only_one_answer_even_before_teardown(self):
        original = self.device.async_internal_ask_question
        async def duplicate(**kw):
            result = await original(**kw)
            future = self.device._ask_question_future = asyncio.get_running_loop().create_future()
            await self.device.async_accept_pipeline_from_satellite(audio_stream=None, start_stage="stt")
            self.assertFalse(future.done())
            return result
        self.device.async_internal_ask_question = duplicate
        self.assertIn("pcm",await self.request())
        self.clean()

    async def test_no_question_means_no_audio_or_state_change(self):
        async def early(**kw):
            await self.device.async_accept_pipeline_from_satellite(audio_stream=None, start_stage="stt")
        self.device.async_internal_ask_question = early
        self.assertEqual((await self.request())["status"], "retry")
        self.assertEqual(self.device.events, [])
        self.assertTrue(self.device._run_has_tts)
        self.clean()

    async def test_finished_question_cannot_claim_audio(self):
        async def done(**kw):
            future = self.device._ask_question_future = asyncio.get_running_loop().create_future()
            future.set_result(None)
            await self.device.async_accept_pipeline_from_satellite(audio_stream=None, start_stage="stt")
        self.device.async_internal_ask_question = done
        self.assertEqual((await self.request())["status"],"retry")
        self.assertEqual(self.device.events, [])
        self.assertTrue(self.device._run_has_tts)
        self.clean()

    async def test_overlapping_questions(self):
        started, release = asyncio.Event(),asyncio.Event()
        original = self.device.async_internal_ask_question
        async def wait(**kw):
            started.set()
            await release.wait()
            return await original(**kw)
        self.device.async_internal_ask_question = wait
        async with asyncio.timeout(2):
            first = asyncio.create_task(self.request())
            await started.wait()
            self.assertEqual((await self.request())["status"],"busy")
            release.set()
            self.assertIn("pcm", await first)
        self.clean()


if __name__ == "__main__":
    unittest.main()
