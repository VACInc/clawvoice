"""Local GPU and HTTP stand-ins for production request selection and streaming."""
import asyncio
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from registry import Voice


class Runtime(unittest.TestCase):
    def test_streaming_uses_selected_voice(self):
        class Stream:
            def __init__(self, body, **kw):
                self.body = body

        class Jobs:
            @staticmethod
            def status():
                return "ok"

            @staticmethod
            def submit(job):
                job.emit(b'pcm')
                job.emit(None)
                return job

        modules = {key:MagicMock() for key in ("uvicorn","fastapi","fastapi.responses","pronounce")}
        modules["fastapi"].FastAPI.return_value.post.side_effect = lambda *_: lambda func: func
        modules["fastapi.responses"].StreamingResponse = Stream
        modules["pronounce"].fix_pronunciation.side_effect = lambda text: text
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,modules):
            catalog = Path(tmp)/'voices.json'
            catalog.write_text(json.dumps(dict(tars=dict(kind='designed', mode='designed',
                source='test', owner='test', gain_db=0, instruction='quiet voice'))))
            with patch.dict(os.environ,BREEZE_WEIGHTS=tmp,BREEZE_VOICES=str(catalog)):
                server = importlib.import_module('server')
            server.engine=Jobs()
            server.KNOWN["house"] = Voice("house",0,0,"",(),instruction="test")
            async def run():
                with self.assertLogs('breeze',level='INFO') as logs:
                    response=await server._respond("Hello", "tars", "pcm", 24000, 1, True, False)
                self.assertIn("profile=-", logs.output[0])
                self.assertIsInstance(response, Stream)
                self.assertEqual(response._job.voice.name,'tars')
                self.assertEqual([item async for item in response.body],[b'pcm'])
                with patch.object(server, "_respond", new_callable=AsyncMock) as respond:
                    for fields, expected in [
                        ({"predefined_voice_id":"house.wav","reference_audio_filename":"tars.wav"}, "house"),
                        ({"reference_audio_filename":"house.wav"}, "house"),
                        ({}, "tars"),
                    ]:
                        request = MagicMock()
                        request.json = AsyncMock(return_value={"text":"Hello", **fields})
                        await server.tts(request)
                        self.assertEqual(respond.await_args.args[1], expected)
            asyncio.run(run())

    def test_warmup_and_cache(self):
        modules={k:MagicMock() for k in ("torch","transformers5","breeze_infer","breeze_infer.runtime",
                                         "models","models.warmup_profile")}
        modules["breeze_infer.runtime"].load_runtime.return_value = (object(),object(),object())
        modules["torch"].cuda.max_memory_reserved.return_value=0
        with patch.dict(sys.modules,modules), patch("builtins.print"):
            model=importlib.import_module('model')
            with patch.object(model,'replace'), patch.object(model.Breeze,'speak',return_value=[]) as speak:
                voices={k:Voice(k,0,0,"",(),instruction='test') for k in ('tars','eve','house')}
                instance=model.Breeze(Path('.'),voices,Path('.'))
                opts=model.fast_streaming.FastStreamingConfig.call_args.kwargs
                self.assertIs(opts['fast_backbone_decode'],True)
                self.assertIs(opts['fast_depth_decoder'],True)
                self.assertEqual([c.args[1].name for c in speak.call_args_list], ['tars','eve'])
                cache=model.templates.encode_prompt_audio
                self.assertEqual(cache.cache_info().maxsize,32)
                cache('codec','file')
                instance.clear_cache()
                self.assertEqual(cache.cache_info().currsize,0)
