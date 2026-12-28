"""Pinned, CPU-only Silero speech trimming; no model download at runtime."""
from pathlib import Path
import threading
import numpy as np
from .audio import DecodedAudio


def load_vad(model_path: Path):
    """Load the pinned Silero file on the CPU.

    PyTorch 2.16 dropped TorchScript loading. There the ONNX export of the same
    Silero release is used; it lies beside the .jit file under the same name.
    """
    import torch
    if hasattr(torch.jit, 'load'):
        return torch.jit.load(str(model_path), map_location='cpu').eval()
    onnx_path = Path(model_path).with_suffix('.onnx')
    if not onnx_path.is_file():
        raise FileNotFoundError(f'Silero ONNX model missing at {onnx_path}')
    from silero_vad.utils_vad import OnnxWrapper
    return OnnxWrapper(str(onnx_path), force_onnx_cpu=True)


class SpeechTrimmer:
    def __init__(self, model_path: Path):
        from silero_vad import get_speech_timestamps
        self.model = load_vad(model_path)
        self.timestamps = get_speech_timestamps
        self.lock = threading.Lock()  # Silero owns recurrent state across chunks.

    def _spans(self, samples: np.ndarray, sample_rate: int):
        import torch
        if sample_rate not in {8000, 16000}:
            raise ValueError('speech trimming requires 8000 or 16000 Hz')
        with self.lock, torch.inference_mode():
            return self.timestamps(torch.from_numpy(samples), self.model,
                                   sampling_rate=sample_rate)

    def split(self, audio: DecodedAudio):
        """Each stretch of speech that trim() keeps, and the ms of speech that it drops.

        Quiet speech is dropped, but speech recognition may still write it down.
        """
        rest = audio.samples.copy()
        edge = audio.sample_rate // 10  # The end of a kept word is not a new voice.
        kept = self._spans(audio.samples, audio.sample_rate)
        for span in kept:
            rest[max(0, span['start'] - edge):span['end'] + edge] = 0
        peak = float(np.abs(rest).max(initial=0))
        dropped = []
        if peak > 1e-6:
            rest *= min(.5 / peak, 1000)
            dropped = self._spans(rest, audio.sample_rate)
        dropped_ms = sum(s['end'] - s['start'] for s in dropped) * 1000 / audio.sample_rate
        return [audio.samples[s['start']:s['end']] for s in kept], round(dropped_ms, 3)

    def trim(self, audio: DecodedAudio) -> DecodedAudio:
        spans = self._spans(audio.samples, audio.sample_rate)
        samples = np.concatenate([audio.samples[s['start']:s['end']] for s in spans]) if spans else np.empty(0, dtype=np.float32)
        if samples.size < int(.8 * audio.sample_rate):
            raise ValueError('audio must contain at least 800 ms of speech')
        return DecodedAudio(np.ascontiguousarray(samples, dtype=np.float32), audio.sample_rate)
