"""Breeze TTS 2 behind the Engine's Backend interface. Needs the pinned upstream
checkout on PYTHONPATH (see README.md)."""

from __future__ import annotations

import functools
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import transformers5  # noqa: F401  before upstream, which needs it on transformers 5
from registry import Voice, request_for
from breeze_infer import templates
from breeze_infer.runtime import load_runtime, resolve_device, set_all_seeds, update_generation_config_for_breeze
from models import fast_streaming
from models.warmup_profile import load_warmup_profile

SEED = 42  # A fixed seed keeps the voice from wandering.


class Breeze:
    def __init__(self, weights: Path, voices: dict[str, Voice], profile: Path):
        cap = float(os.environ.get("BREEZE_GPU_FRACTION", "0"))
        if cap:
            torch.cuda.set_per_process_memory_fraction(cap)
        # cuDNN's fast rounding got ten times coarser in the CUDA 13 builds, enough
        # to change how the reference clips encode. Exact costs no speed we can measure.
        torch.backends.cudnn.allow_tf32 = False
        self.tokenizer, self.model, self.codec = load_runtime(
            weights, device=resolve_device(), attn_implementation="eager")
        update_generation_config_for_breeze(self.model)

        # Capture the depth decoder graph without torch.compile. It starts in
        # seconds and had no gaps or odd takes in the 2026-12-22 tests.
        fast_streaming.DepthDecoderGraph = _uncompiled(fast_streaming.DepthDecoderGraph)
        self.runtime = fast_streaming.FastBreezeStreamingRuntime(
            self.model, self.codec,
            fast_streaming.FastStreamingConfig(
                max_new_tokens=1500, max_seq_len=2048, repetition_penalty=1.1,
                fast_backbone_decode=True, fast_depth_decoder=True),
            tokenizer=self.tokenizer)
        self.runtime.warmup_from_profile(
            replace(load_warmup_profile(profile), codec_chunk_frames=self.runtime.codec_chunk_frames))

        templates.encode_prompt_audio = functools.lru_cache(maxsize=32)(templates.encode_prompt_audio)
        for name in ("tars", "eve"):
            if name in voices:
                for _ in self.speak("Warm up.", voices[name]):
                    pass
        print(f"breeze ready, peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)

    def clear_cache(self):
        templates.encode_prompt_audio.cache_clear()

    def speak(self, text: str, voice: Voice) -> Iterator[np.ndarray]:
        request = request_for(voice, text)
        set_all_seeds(SEED)
        inputs = templates.prepare_inputs(
            self.tokenizer, self.codec, self.model, [request],
            templates.get_template(templates.select_template_name(request)),
            guidance_scale=1.0, guidance_scale_ref=None, guidance_scale_ins=None)
        stream = self.runtime.iter_audio_chunks(inputs, request_id="tars", seed=SEED)
        try:
            for chunk in stream:
                yield chunk.audio
        finally:
            stream.close()


def _uncompiled(graph):
    def make(*args, **kwargs):
        return graph(*args, **{**kwargs, "fast": False})
    return make
