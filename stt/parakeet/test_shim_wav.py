"""Offline regression tests for the staged TARS-only Parakeet adapter."""
import io
import random
import subprocess
import unittest
import wave
from unittest.mock import patch

import shim_wav


def wav(pcm, rate):
    f = io.BytesIO()
    with wave.open(f, 'wb') as w:
        w.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        w.writeframes(pcm)
    return f.getvalue()


class ShimWavTest(unittest.TestCase):
    def test_exact_pcm(self):
        for size in (320, 481, 24000, 121337, 360000):
            pcm = random.Random(size).randbytes(2 * size)
            for rate in (16000, 24000):
                data = wav(pcm, rate)
                ref = subprocess.check_output([
                    'ffmpeg', '-v', 'error', '-nostdin', '-i', 'pipe:0',
                    '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'
                ], input=data)
                self.assertEqual(shim_wav.prepare(data, shim=True), wav(ref, 16000))

    def test_reject(self):
        good = wav(bytes(960), 24000)
        self.assertIsNone(shim_wav.prepare(good))
        self.assertIsNone(shim_wav.prepare(good, shim='false'))
        for x in [b'', good[:43], good[:-1], good + b'x', wav(b'x' * 951, 24000),
                  wav(bytes(638), 16000), wav(bytes(720002), 24000),
                  wav(bytes(960), 8000), wav(bytes(960), 48000)]:
            self.assertIsNone(shim_wav.prepare(x, shim=True))
        for i in range(44):
            x = bytearray(good)
            x[i] ^= 1
            with self.subTest(byte=i):
                self.assertIsNone(shim_wav.prepare(bytes(x), shim=True))

    def test_abi_binding_cached(self):
        self.assertIs(shim_wav._library(), shim_wav._library())

    def test_delayed_tail_and_error_handling(self):
        data = wav(bytes(960), 24000)
        with patch.object(shim_wav, '_library') as library:
            lib = library.return_value
            def allocate(ctx, out_layout, fmt, output, in_layout, in_fmt, rate, offset, log):
                self.assertEqual((output, rate, fmt, in_fmt), (16000, 24000, 1, 1))
                self.assertEqual((out_layout._obj.mask, in_layout._obj.channels), (4, 1))
                ctx._obj.value = 1
                return 0
            lib.swr_alloc_set_opts2.side_effect = allocate
            lib.swr_init.return_value = 0
            lib.swr_convert.side_effect = [320, 0]
            self.assertEqual(shim_wav.prepare(data, shim=True), wav(bytes(640), 16000))
            lib.swr_free.assert_called_once()
            for result in ([-1], [481], [319, 0], [310, -1]):
                lib.swr_convert.side_effect = result
                self.assertIsNone(shim_wav.prepare(data, shim=True))
            self.assertEqual(lib.swr_free.call_count, 5)
            lib.swr_init.return_value = -1
            self.assertIsNone(shim_wav.prepare(data, shim=True))
            self.assertEqual(lib.swr_free.call_count, 6)

    def test_allocation_fails_cleanly(self):
        with patch.object(shim_wav, '_library') as library:
            lib = library.return_value
            for status in (0, -1):
                lib.swr_alloc_set_opts2.return_value = status
                self.assertIsNone(shim_wav.prepare(wav(bytes(960), 24000), shim=True))
            lib.swr_init.assert_not_called()
            self.assertEqual(lib.swr_free.call_count, 2)

    def test_native_failure_falls_back(self):
        with patch.object(shim_wav, '_convert', side_effect=OSError('unavailable')):
            self.assertIsNone(shim_wav.prepare(wav(bytes(960), 24000), shim=True))
            same = wav(bytes(960), 16000)
            self.assertEqual(shim_wav.prepare(same, shim=True), same)


if __name__ == '__main__':
    unittest.main()
