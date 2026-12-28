"""The pinned Silero file loads with and without TorchScript in PyTorch."""
from contextlib import nullcontext
import sys
import types

import numpy as np
import pytest

from speaker_embed.audio import DecodedAudio
from speaker_embed.vad import SpeechTrimmer, load_vad


class FakeOnnx:
    def __init__(self, path, force_onnx_cpu=False):
        self.path, self.cpu = path, force_onnx_cpu


def fake_modules(monkeypatch, *, torchscript, spans=()):
    loaded = types.SimpleNamespace(eval=lambda: 'torchscript model')
    calls = []

    def load(path, map_location):
        calls.append((path, map_location))
        return loaded

    torch = types.ModuleType('torch')
    torch.jit = types.SimpleNamespace(**({'load': load} if torchscript else {}))
    torch.from_numpy = lambda samples: samples
    torch.inference_mode = nullcontext
    silero = types.ModuleType('silero_vad')
    silero.get_speech_timestamps = lambda audio, model, sampling_rate: list(spans)
    utils = types.ModuleType('silero_vad.utils_vad')
    utils.OnnxWrapper = FakeOnnx
    for name, module in (('torch', torch), ('silero_vad', silero), ('silero_vad.utils_vad', utils)):
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_torchscript_file_is_used_where_torch_can_load_it(monkeypatch, tmp_path):
    calls = fake_modules(monkeypatch, torchscript=True)
    model = tmp_path / 'silero_vad-v6.2.3.jit'
    model.with_suffix('.onnx').write_bytes(b'x')
    assert load_vad(model) == 'torchscript model'
    assert calls == [(str(model), 'cpu')]


def test_same_release_onnx_is_used_without_torchscript(monkeypatch, tmp_path):
    fake_modules(monkeypatch, torchscript=False)
    model = tmp_path / 'silero_vad-v6.2.3.jit'
    onnx = tmp_path / 'silero_vad-v6.2.3.onnx'
    onnx.write_bytes(b'x')
    loaded = load_vad(model)
    assert (loaded.path, loaded.cpu) == (str(onnx), True)


def test_missing_onnx_names_the_file(monkeypatch, tmp_path):
    fake_modules(monkeypatch, torchscript=False)
    with pytest.raises(FileNotFoundError, match=r'silero_vad-v6\.2\.3\.onnx'):
        load_vad(tmp_path / 'silero_vad-v6.2.3.jit')


def test_trimmer_keeps_only_speech(monkeypatch, tmp_path):
    fake_modules(monkeypatch, torchscript=False,
                 spans=({'start': 0, 'end': 8000}, {'start': 16000, 'end': 24000}))
    model = tmp_path / 'vad.jit'
    model.with_suffix('.onnx').write_bytes(b'x')
    samples = np.arange(32000, dtype=np.float32)
    result = SpeechTrimmer(model).trim(DecodedAudio(samples, 16000))
    np.testing.assert_array_equal(result.samples, np.r_[samples[:8000], samples[16000:24000]])
