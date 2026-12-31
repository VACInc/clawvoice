"""Synthetic audio only. No imports from the GPU runtime."""
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import wave

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speech
from registry import load_voices, authorize_reload, request_for, choose_voice


def designed():
    return dict(mode="designed", instruction="Warm neutral voice.", gain_db=0,
                kind="designed", owner="house", source="text direction")


class RegistryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.index = self.folder / "voices.json"

    def load(self, **voices):
        self.index.write_text(json.dumps(dict(tars=designed(), **voices)))
        return load_voices(self.index)

    def clone(self, seconds=5, rate=24000, channels=1, level=8000):
        with wave.open(str(self.folder / 'clip.wav'), 'wb') as out:
            out.setparams((channels, 2, rate, 0, 'NONE', ''))
            block = b''.join(struct.pack('<h', round(level * math.sin(2*math.pi*i/100)))
                             for i in range(100))
            out.writeframes(block * int(seconds * rate * channels / 100))
        return dict(audio='clip.wav', text='Example words.', gain_db=1.5,
                    kind='fictional', source='synthetic test', owner='test')

    def test_intake_and_consent(self):
        for options in (dict(seconds=10.1), dict(seconds=3), dict(channels=2),
                        dict(rate=16000), dict(level=20)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load(sample=self.clone(**options))
        sample = self.clone(seconds=10)
        for change in ({'audio':'../clip.wav'}, {'text':' '}, {'gain_db':float('nan')},
                       {'kind':'consented_human'}, {'owner':''}, {'kind':'designed'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(sample=sample | change)
        sample.update(kind="consented_human", consent_by="test", consent_date="2026-12-29")
        voice = self.load(sample=sample)['sample']
        req = request_for(voice, "Hi")
        self.assertEqual(req['ref_text'], 'Example words.')
        self.assertEqual(Path(req['ref_audio_path']), self.folder/'clip.wav')
        self.assertNotIn('instruction',req)

    def test_designed_and_selection(self):
        voices = self.load(house=designed())
        self.assertEqual(choose_voice(voices, None), 'tars')
        self.assertEqual(choose_voice(voices, 'default'), 'tars')
        self.assertEqual(choose_voice(voices, 'house'), 'house')
        with self.assertRaises(KeyError):
            choose_voice(voices, 'houes')
        req = request_for(voices['house'], 'Hello')
        self.assertEqual(req['instruction'], 'Warm neutral voice.')
        self.assertNotIn('ref_audio_path', req)
        for entry in (dict(instruction=''), dict(audio='clip.wav'), dict(text='clip')):
            with self.assertRaises(ValueError):
                self.load(house=designed() | entry)
        for slug in ('Bad', '1st', 'a'*25, 'aa/', 'x'):
            with self.assertRaises(ValueError):
                self.load(**{slug:designed()})
        with self.assertRaises(ValueError):
            self.load(**{f'n{i}':designed() for i in range(16)})
        self.assertEqual(len(self.load(**{f'n{i}':designed() for i in range(15)})),16)

    def test_pronunciation_and_watchers(self):
        template = designed() | dict(pronunciation=[[r'\bAda\b','Ay dah']],
                                      profiles={'small_speaker':dict(gain_db=6.5, presence_db=3, makeup=18)})
        voices = self.load(house=template)
        self.assertEqual(voices['house'].pronounce('Ada Adam'), 'Ay dah Adam')
        self.assertEqual(voices['tars'].pronounce('Ada'), 'Ada')
        self.assertEqual(voices['house'].gain(None),0)
        self.assertEqual(voices['house'].gain('small_speaker'),6.5)
        self.assertEqual(voices['tars'].filter('small_speaker'), speech.PROFILES['small_speaker'])
        self.assertIsNone(voices['house'].filter(None))
        self.assertIn('makeup=18,',voices['house'].filter('small_speaker'))
        self.assertIn('w=1:g=3,',voices['house'].filter('small_speaker'))
        with self.assertRaises(ValueError):
            self.load(house=designed() | dict(profiles={'small_speaker':{'makeup':'not a gain'}}))

    def test_reload_is_local_and_authenticated(self):
        import secrets
        value=secrets.token_urlsafe()
        header='Bearer '+value
        self.assertTrue(authorize_reload('127.0.0.1',header,value))
        self.assertTrue(authorize_reload('::1',header,value))
        self.assertFalse(authorize_reload('192.0.2.1',header,value))
        self.assertFalse(authorize_reload('127.0.0.1',None,value))
        self.assertFalse(authorize_reload('127.0.0.1',header+'x',value))
        self.assertFalse(authorize_reload('127.0.0.1','Bearer ',''))

    def test_legacy_duration_exception_is_bound_to_original_file(self):
        import hashlib
        sample = self.clone(seconds=12)
        (self.folder/'clip.wav').rename(self.folder/'eve.wav')
        sample.update(audio='eve.wav', kind='legacy')
        with self.assertRaises(ValueError):
            self.load(eve=sample)
        digest = hashlib.sha256((self.folder/'eve.wav').read_bytes()).hexdigest()
        (self.folder/'legacy.json').write_text(json.dumps({'eve.wav':digest}))
        self.assertEqual(self.load(eve=sample)['eve'].gain(None), 1.5)
        (self.folder/'eve.wav').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.load(eve=sample)

    def test_plain_peak_and_original_watcher_level(self):
        import numpy as np
        tone = np.array([0.1, 0.9, -2.0], dtype=np.float32)
        original = speech.finish(tone, 6.5)
        plain = speech.finish(tone, 12, limit_peak=True)
        self.assertLessEqual(max(abs(x) for x in np.frombuffer(plain, '<i2')), round(32767*.89))
        self.assertGreater(max(abs(x) for x in np.frombuffer(original, '<i2')), round(32767*.89))

    def test_calibration_measures_real_pcm(self):
        from unittest.mock import patch
        from io import BytesIO
        import calibrate
        raw = b''.join(struct.pack('<h', round(4000*math.sin(2*math.pi*i/24))) for i in range(24))*2000
        with patch.object(calibrate,'urlopen',return_value=BytesIO(raw)):
            lufs, peak, first = calibrate.measure('http://localhost', 'house', None, 'Synthetic')
        self.assertAlmostEqual(lufs, -21.3, delta=0.6)
        self.assertAlmostEqual(peak, -18.27, delta=0.05)
        self.assertGreaterEqual(first,0)
