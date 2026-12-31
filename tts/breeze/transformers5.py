"""Lets the pinned upstream checkout and qwen-tts 0.1.1, both written for
transformers 4.57, run on transformers 5. Import it before either of them.

Does nothing on transformers 4, so the same service folder runs on both. Delete
it once upstream supports transformers 5 itself."""

from __future__ import annotations

import functools
import os

# 5.x fetches ready-made kernels from Hugging Face by default. Never run code we did not install.
os.environ["USE_HUB_KERNELS"] = "NO"

import torch
import transformers
from transformers import cache_utils, masking_utils, modeling_rope_utils, modeling_utils

ACTIVE = int(transformers.__version__.split(".")[0]) >= 5


def _default_rope(config, device=None, seq_len=None, **_):
    """Plain RoPE, which 5.x moved from the shared table into each model file."""
    rope = getattr(config, "rope_parameters", None) or {}
    base = rope.get("rope_theta") or config.rope_theta
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(dim * (rope.get("partial_rotary_factor") or getattr(config, "partial_rotary_factor", None) or 1.0))
    steps = torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float)
    return 1.0 / (base ** (steps / dim)), 1.0


class _PlacedLayer(cache_utils.StaticLayer):
    """5.x counts the write position itself. The captured CUDA graphs reuse one
    cache at positions they pass in, so write where `cache_position` says."""

    def lazy_initialization(self, key_states, value_states=None):
        super().lazy_initialization(key_states, key_states if value_states is None else value_states)

    def update(self, key_states, value_states, *args, **kwargs):
        # Upstream layers pass the dict by position, 5.x layers pass it as `kwargs`.
        given = args[0] if args else kwargs.get("cache_kwargs") or kwargs.get("kwargs")
        position = (given or {}).get("cache_position")
        if position is None:
            raise ValueError("static cache update without cache_position")
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.keys.index_copy_(2, position, key_states)
        self.values.index_copy_(2, position, value_states)
        return self.keys, self.values


class _PlacedStaticCache(transformers.StaticCache):
    def __init__(self, config, max_cache_len, **kwargs):
        kwargs.pop("batch_size", None)
        super().__init__(config=config, max_cache_len=max_cache_len, **kwargs)
        if any(type(layer) is not cache_utils.StaticLayer for layer in self.layers):
            raise ValueError("only full attention layers are supported")
        self.layers = [_PlacedLayer(max_cache_len=max_cache_len) for _ in self.layers]


def _old_mask_arguments(make):
    """Accept `input_embeds` and `cache_position` again."""
    @functools.wraps(make)
    def wrapped(config, input_embeds=None, attention_mask=None, cache_position=None, past_key_values=None,
                position_ids=None, **kwargs):
        embeds = kwargs.pop("inputs_embeds", None)
        cache = kwargs.pop("cache", None)
        cache = past_key_values if cache is None else cache
        if attention_mask is not None and attention_mask.ndim == 4:
            return attention_mask  # Ready made. Reading a position below would break a graph capture.
        if cache_position is not None and isinstance(cache, _PlacedStaticCache):
            for layer in cache.layers:
                layer.cumulative_length.fill_(int(cache_position[0]))
        return make(config=config, inputs_embeds=input_embeds if embeds is None else embeds,
                    attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
    return wrapped


def _real_buffers(original):
    """5.x builds models without memory, so buffers that are not in the weights
    (codebook offsets, RoPE tables) never get their values. Do as 4.57 did: only
    the weights start empty."""
    @functools.wraps(original)
    def get_init_context(cls, *args, **kwargs):
        from accelerate import init_empty_weights
        from transformers.initialization import no_init_weights
        kept = [c for c in original(cls, *args, **kwargs) if not isinstance(c, torch.device)]
        return [*kept, no_init_weights(), init_empty_weights(include_buffers=False)]
    return classmethod(get_init_context)


def _replacing(register):
    """5.x ships its own model types under names upstream registers. Upstream's win."""
    @functools.wraps(register)
    def wrapped(*args, exist_ok=True, **kwargs):
        return register(*args, exist_ok=True, **kwargs)
    return wrapped


def _kept_buffers(original):
    """After loading, 5.x also replaces those buffers with uninitialized memory
    and refills only the ones it knows. Put the values back and mark them done.
    Without that the text encoder silently gets garbage positions, and its loaded
    word table is overwritten with random numbers."""
    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        before = {name: x for name, x in self.named_non_persistent_buffers() if not x.is_meta}
        result = original(self, *args, **kwargs)
        for name, value in before.items():
            buffer = self.get_buffer(name)
            buffer.copy_(value)
            buffer._is_hf_initialized = True
        return result
    return wrapped


def _codebook_ties(original):
    """Breeze stores one codebook table for two layers and ties them in a hook
    5.x never calls. Without this the backbone's table is random noise."""
    @functools.wraps(original)
    def wrapped(self, all_submodels=False):
        keys = self._tied_weights_keys
        if isinstance(keys, list) and not all_submodels:
            target, source = keys
            return {target: source} if getattr(self.config, "tie_codebooks_embeddings", False) else {}
        return original(self, all_submodels=all_submodels)
    return wrapped


def _droppable(old: property) -> property:
    """qwen-tts drops Mimi's decoder half by setting its parts to None. In 5.x
    they are read-only views of `decoder`, which qwen-tts drops as well."""
    def drop(self, value):
        if value is not None:
            raise AttributeError("can only be dropped, not replaced")
    return old.setter(drop)


def _install() -> None:
    from transformers import conversion_mapping, initialization
    from transformers.models.mimi import modeling_mimi
    from transformers.utils import generic

    modeling_rope_utils.ROPE_INIT_FUNCTIONS.setdefault("default", _default_rope)
    modeling_utils.no_init_weights = initialization.no_init_weights
    modeling_utils.PreTrainedModel.get_init_context = _real_buffers(
        modeling_utils.PreTrainedModel.get_init_context.__func__)
    modeling_utils.PreTrainedModel._move_missing_keys_from_meta_to_device = _kept_buffers(
        modeling_utils.PreTrainedModel._move_missing_keys_from_meta_to_device)
    modeling_utils.PreTrainedModel.get_expanded_tied_weights_keys = _codebook_ties(
        modeling_utils.PreTrainedModel.get_expanded_tied_weights_keys)
    for name in ("upsample", "decoder_transformer"):
        setattr(modeling_mimi.MimiModel, name, _droppable(getattr(modeling_mimi.MimiModel, name)))
    # 4.57 let Mimi look back over the whole clip, 5.x over 10 seconds. Breeze was
    # trained on the former, and the reference clips would encode differently.
    modeling_mimi.create_sliding_window_causal_mask = masking_utils.create_causal_mask
    # 5.x renamed Mimi's weights and only knows how to load them into its own class.
    conversion_mapping.register_checkpoint_conversion_mapping(
        "Qwen3TTSTokenizerV2Encoder", conversion_mapping.get_checkpoint_conversion_mapping("MimiModel"))
    transformers.AutoConfig.register = staticmethod(_replacing(transformers.AutoConfig.register))
    transformers.AutoModel.register = _replacing(transformers.AutoModel.register)
    cache_utils.DynamicCache.__getitem__ = lambda self, i: (self.layers[i].keys, self.layers[i].values)
    transformers.StaticCache = cache_utils.StaticCache = _PlacedStaticCache
    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        setattr(masking_utils, name, _old_mask_arguments(getattr(masking_utils, name)))
    # 4.57 used it as @check_model_inputs(), 5.x as @check_model_inputs.
    generic.check_model_inputs = lambda func=None: (
        generic.merge_with_config_defaults if func is None else generic.merge_with_config_defaults(func))


if ACTIVE:
    _install()
