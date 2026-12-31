"""Embedding adapter contracts using tiny tensors and fake dependency modules."""
from contextlib import nullcontext
from pathlib import Path
import sys
import types

import numpy as np
import pytest

from speaker_embed.models import ReDimNetBackend, TitaNetBackend
from speaker_embed.store import FlatFileEmbeddingStore
from speaker_embed.config import SpeakerConfig


def test_negative_similarity_threshold_and_port_lower_boundary():
    config = SpeakerConfig.from_env({'LOW_THRESHOLD': '-0.5', 'HIGH_THRESHOLD': '0.5'})
    assert config.low_threshold == -0.5
    with pytest.raises(ValueError, match='SPEAKER_PORT'):
        SpeakerConfig.from_env({'SPEAKER_PORT': '0'})
    with pytest.raises(ValueError, match='MAX_AUDIO_SECONDS'):
        SpeakerConfig.from_env({'MAX_AUDIO_SECONDS': '0'})


def test_centroid_averages_samples_not_embedding_dimensions(tmp_path):
    store = FlatFileEmbeddingStore(tmp_path)
    store.add('model', 'alice', np.array([1.0, 0.0, 0.0]))
    store.add('model', 'alice', np.array([0.0, 1.0, 0.0]))
    np.testing.assert_allclose(store.centroids('model')['alice'],
                               [2**-0.5, 2**-0.5, 0.0], rtol=1e-6)


def test_backend_device_properties_report_loaded_device(tmp_path):
    for backend in (ReDimNetBackend(tmp_path, tmp_path / 'fake', ''),
                    TitaNetBackend(tmp_path / 'fake', '')):
        assert backend.device == 'unloaded'
        backend._device = 'cpu'
        assert backend.device == 'cpu'


def fake_imports(monkeypatch, *, checkpoint):
    torch = types.ModuleType('torch')
    torch.load = lambda *a, **kw: checkpoint
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.setitem(sys.modules, 'torchaudio', types.ModuleType('torchaudio'))


def test_redimnet_rejects_checkpoint_without_required_mapping(tmp_path, monkeypatch):
    (tmp_path / 'redimnet').mkdir()
    (tmp_path / 'redimnet/model.py').write_text('# fixture import is replaced below\n')
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.write_bytes(b'fixture')
    fake_imports(monkeypatch, checkpoint={})
    package = types.ModuleType('redimnet')
    model = types.ModuleType('redimnet.model')
    model.ReDimNetWrap = lambda **kwargs: None
    monkeypatch.setitem(sys.modules, 'redimnet', package)
    monkeypatch.setitem(sys.modules, 'redimnet.model', model)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    backend = ReDimNetBackend(tmp_path, checkpoint, '', verify_hash=False)
    with pytest.raises(RuntimeError, match='missing model_config/state_dict'):
        backend._load()
    assert sys.path[0] == str(tmp_path)
    assert backend.loaded is False


def test_titanet_missing_dependency_has_actionable_error(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.write_bytes(b'fixture')
    fake_imports(monkeypatch, checkpoint={})
    monkeypatch.setitem(sys.modules, 'nemo', None)
    backend = TitaNetBackend(checkpoint, '', verify_hash=False)
    with pytest.raises(RuntimeError, match='requires requirements-titanet.txt'):
        backend._load()
    assert backend.loaded is False


def test_redimnet_tuple_output_uses_final_embedding(tmp_path):
    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values, dtype=np.float32)
        def unsqueeze(self, axis):
            return self
        def to(self, device):
            return self
        def detach(self):
            return self
        def float(self):
            return self
        def reshape(self, *shape):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self.values

    backend = ReDimNetBackend(tmp_path, tmp_path / 'unused', '')
    backend._load = lambda: None
    backend._device = 'cpu'
    backend._torch = types.SimpleNamespace(from_numpy=Tensor, inference_mode=nullcontext)
    backend._model = lambda waveform: (Tensor([1, 0]), Tensor([0, 1]))
    np.testing.assert_array_equal(backend.embed(np.zeros(16), 16000), [0, 1])


def test_cuda_windows_keep_order_bound_batches_and_leave_cpu_serial(tmp_path):
    batches = []
    class Tensor:
        def __init__(self,array): self.values = array
        def to(self,device): return self
        def detach(self): return self
        def float(self): return self
        def cpu(self): return self
        def numpy(self): return self.values
    def predict(tensor):
        batches.append(tensor.values.shape)
        return (None,Tensor(tensor.values[:,:2]))
    backend = ReDimNetBackend(tmp_path,tmp_path / "unused","")
    backend._load = lambda: None
    backend._torch = types.SimpleNamespace(from_numpy=Tensor,inference_mode=nullcontext,
        float16=None,autocast=lambda **kw:nullcontext())
    backend._model = predict
    parts = [np.array([i,1,0],dtype=np.float32) for i in range(17)]
    backend._device = 'cuda:0'
    rows = backend.embed_windows(parts,16000)
    assert batches == [(8,3),(8,3),(1,3)]
    expected = [p[:2]/np.linalg.norm(p[:2]) for p in parts]
    np.testing.assert_allclose(rows,expected,atol=1e-6)
    singles = []
    backend.embed = lambda part, rate: singles.append(rate) or part
    backend._device = 'cpu'
    backend.embed_windows(parts,16000)
    backend._device = 'cuda'
    backend.embed_windows(parts,8000)
    assert singles == [16000]*17+[8000]*17


def test_titanet_rejects_a_mismatched_checkpoint_before_loading(tmp_path):
    checkpoint = tmp_path / "fixture"
    checkpoint.write_bytes(b"fixture")
    backend = TitaNetBackend(checkpoint, "0" * 64, verify_hash=True)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        backend._load()
    assert not backend.loaded
