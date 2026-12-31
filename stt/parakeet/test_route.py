import struct
import unittest
from unittest.mock import patch

import shim_wav as route


class RouteTest(unittest.TestCase):
    def test_contract(self):
        data = route._header(960, 24000) + bytes(960)
        args = [["pcm24-v1"], "audio.wav", "audio/wav", "whisper-1", data]
        self.assertEqual(route.shim_upload(*args), route._header(640, 16000) + bytes(640))
        for i, bad in enumerate(([], "other.wav", "audio/raw", "other",
                                  route._header(960, 16000) + bytes(960))):
            with self.subTest(i=i):
                self.assertIsNone(route.shim_upload(*args[:i], bad, *args[i+1:]))
        for values in (["pcm24-v1"] * 2, ["other"]):
            self.assertIsNone(route.shim_upload(values, *args[1:]))
        with patch.object(route, 'prepare', side_effect=RuntimeError):
            self.assertIsNone(route.shim_upload(*args))


if __name__ == '__main__':
    unittest.main()
