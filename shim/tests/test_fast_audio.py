import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with patch.dict(sys.modules, {"aiohttp": Mock()}):
    from pipeline import BackendConfig, Pipeline


class StopPost(Exception):
    pass


class ShimTest(unittest.IsolatedAsyncioTestCase):
    async def test_nondefault_model(self):
        http = Mock()
        http.post.side_effect = StopPost
        with self.assertRaises(StopPost):
            await Pipeline(http).transcribe(bytes(960), model="other")
        self.assertNotIn("headers", http.post.call_args.kwargs)

    async def test_contract(self):
        http = Mock()
        http.post.side_effect = StopPost
        for cfg, rate, stt, tts in [
            ({}, 24000, True, True), ({"speed": 1.0}, 24000, True, False),
            ({"voice": "alternate.wav"}, 24000, True, False),
            ({}, 16000, False, True),
            ({"stt_url": "https://example.org", "tts_url": "https://example.org"}, 24000, False, False)
        ]:
            pipe = Pipeline(http, BackendConfig(**cfg))
            with self.assertRaises(StopPost):
                await pipe.transcribe(bytes(960), sample_rate=rate)
            self.assertEqual(http.post.call_args.kwargs.get("headers", {}),
                             {"X-Tars-Audio": "pcm24-v1"} if stt else {})
            with self.assertRaises(StopPost):
                await anext(pipe.stream_tts_pcm("A test."))
            self.assertEqual(http.post.call_args.kwargs.get("headers", {}),
                             {"X-Tars-Audio": "atempo-v1"} if tts else {})


if __name__ == '__main__':
    unittest.main()
