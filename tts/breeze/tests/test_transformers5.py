"""transformers5.py against small stand-ins, so no torch or GPU is needed.
The real thing is compared old against new on the host: see README."""
import contextlib
import importlib
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Tensor:
    def __init__(self, *data, ndim=2, meta=False):
        self.data, self.ndim, self.is_meta = list(data), ndim, meta

    def __getitem__(self, i):
        return self.data[i]

    def copy_(self, other):
        self.data = list(other.data)

    def fill_(self, value):
        self.data = [value]

    def index_copy_(self, dim, position, other):
        assert dim == 2
        for at, value in zip(position.data, other.data):
            self.data[at] = value


class Device:
    pass


class StaticLayer:
    def __init__(self, max_cache_len):
        self.size, self.is_initialized, self.cumulative_length = max_cache_len, False, Tensor(0)

    def lazy_initialization(self, key_states, value_states):
        self.is_initialized = True
        self.keys, self.values = Tensor(*[0] * self.size), Tensor(*[0] * self.size)


class SlidingLayer(StaticLayer):
    pass


class StaticCache:
    def __init__(self, config, max_cache_len):
        self.layers = [kind(max_cache_len) for kind in config]


class DynamicCache:
    def __init__(self, *layers):
        self.layers = layers


class Pretrained:
    config = types.SimpleNamespace(tie_codebooks_embeddings=True)
    _tied_weights_keys = {"a": "b"}

    def __init__(self, **buffers):
        self.buffers = buffers

    def named_non_persistent_buffers(self):
        return list(self.buffers.items())

    def get_buffer(self, name):
        return self.buffers[name]

    @classmethod
    def get_init_context(cls, *args):
        return ["dtype", Device()]

    def _move_missing_keys_from_meta_to_device(self):
        self.buffers = {name: Tensor("garbage") for name in self.buffers}
        return "moved"

    def get_expanded_tied_weights_keys(self, all_submodels=False):
        return "library", all_submodels


class Mimi:
    decoder_part = "real"
    upsample = property(lambda self: self.decoder_part)
    decoder_transformer = property(lambda self: self.decoder_part)


def library(version):
    """The few names of transformers, torch and accelerate the shim touches."""
    def module(name, **names):
        made = types.ModuleType(name)
        vars(made).update(names)
        return made

    def make_mask(which):
        return lambda **given: (which, given)

    def register(*args, exist_ok=False):
        if not exist_ok:
            raise ValueError("already used")
        return args

    conversions = {"MimiModel": "renames"}
    torch = module("torch", device=Device, int64="int64", float="float", arange=mock.Mock())
    parts = {
        "cache_utils": module("cache_utils", StaticLayer=StaticLayer, StaticCache=StaticCache,
                              DynamicCache=type("DynamicCache", (DynamicCache,), {})),
        "masking_utils": module("masking_utils", create_causal_mask=make_mask("full"),
                                create_sliding_window_causal_mask=make_mask("sliding")),
        "modeling_rope_utils": module("modeling_rope_utils", ROPE_INIT_FUNCTIONS={"llama3": "kept"}),
        "modeling_utils": module("modeling_utils", PreTrainedModel=type("P", (Pretrained,), {})),
        "conversion_mapping": module(
            "conversion_mapping", known=conversions, get_checkpoint_conversion_mapping=conversions.get,
            register_checkpoint_conversion_mapping=conversions.__setitem__),
        "initialization": module("initialization", no_init_weights=lambda: "no init"),
    }
    mimi = module("modeling_mimi", MimiModel=type("MimiModel", (Mimi,), {}),
                  create_sliding_window_causal_mask="sliding")
    generic = module("generic", merge_with_config_defaults=lambda f: ("merged", f), check_model_inputs="new")
    top = module("transformers", __version__=version, __path__=[], StaticCache=StaticCache,
                 AutoConfig=type("C", (), {"register": staticmethod(register)}),
                 AutoModel=type("M", (), {"register": staticmethod(register)}), **parts)
    modules = {"torch": torch, "transformers": top,
               "accelerate": module("accelerate", init_empty_weights=lambda include_buffers: ("empty", include_buffers)),
               "transformers.models": module("models", __path__=[]),
               "transformers.models.mimi": module("mimi", __path__=[], modeling_mimi=mimi),
               "transformers.models.mimi.modeling_mimi": mimi,
               "transformers.utils": module("utils", __path__=[], generic=generic),
               "transformers.utils.generic": generic}
    return {**modules, **{f"transformers.{name}": part for name, part in parts.items()}}, top, mimi, generic


@contextlib.contextmanager
def loaded(version="5.27.1"):
    modules, top, mimi, generic = library(version)
    with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ):
        sys.modules.pop("transformers5", None)
        shim = importlib.import_module("transformers5")
        yield types.SimpleNamespace(shim=shim, top=top, mimi=mimi, generic=generic,
                                    model=top.modeling_utils.PreTrainedModel)
        sys.modules.pop("transformers5", None)


class Transformers5(unittest.TestCase):
    def test_version_4_is_left_alone(self):
        with loaded("4.57.3") as lib:
            self.assertFalse(lib.shim.ACTIVE)
            self.assertIs(lib.top.StaticCache, StaticCache)
            self.assertEqual(lib.generic.check_model_inputs, "new")

    def test_never_downloads_kernels(self):
        with mock.patch.dict(os.environ, USE_HUB_KERNELS="YES"), loaded():
            self.assertEqual(os.environ["USE_HUB_KERNELS"], "NO")

    def test_buffers_survive_loading_and_count_as_loaded(self):
        with loaded() as lib:
            model = lib.model(positions=Tensor(1, 2), unknown=Tensor(9, meta=True))
            self.assertEqual(model._move_missing_keys_from_meta_to_device(), "moved")
            self.assertEqual(model.buffers["positions"].data, [1, 2])
            self.assertTrue(model.buffers["positions"]._is_hf_initialized)
            self.assertEqual(model.buffers["unknown"].data, ["garbage"])

    def test_only_weights_start_empty(self):
        with loaded() as lib:
            self.assertEqual(lib.model.get_init_context(), ["dtype", "no init", ("empty", False)])

    def test_codebook_table_is_tied_only_when_the_model_says_so(self):
        with loaded() as lib:
            model = lib.model()
            self.assertEqual(model.get_expanded_tied_weights_keys(), ("library", False))
            model._tied_weights_keys = ["backbone", "depth"]
            self.assertEqual(model.get_expanded_tied_weights_keys(), {"backbone": "depth"})
            self.assertEqual(model.get_expanded_tied_weights_keys(all_submodels=True), ("library", True))
            model.config = types.SimpleNamespace(tie_codebooks_embeddings=False)
            self.assertEqual(model.get_expanded_tied_weights_keys(), {})

    def test_reference_clips_encode_as_before(self):
        with loaded() as lib:
            self.assertEqual(lib.mimi.create_sliding_window_causal_mask()[0], "full")
            self.assertEqual(lib.top.conversion_mapping.known["Qwen3TTSTokenizerV2Encoder"], "renames")
            encoder = lib.mimi.MimiModel()
            encoder.upsample = encoder.decoder_transformer = None
            self.assertEqual(encoder.upsample, "real")
            with self.assertRaises(AttributeError):
                encoder.upsample = "other"

    def test_static_cache_writes_where_it_is_told(self):
        with loaded() as lib:
            cache = lib.top.StaticCache(config=[StaticLayer, StaticLayer], max_cache_len=4, batch_size=1)
            self.assertIs(lib.top.cache_utils.StaticCache, lib.top.StaticCache)
            layer = cache.layers[0]
            layer.update(Tensor(5), Tensor(6), {"cache_position": Tensor(2)})
            keys, values = layer.update(Tensor(7), Tensor(8), kwargs={"cache_position": Tensor(0)})
            self.assertEqual((keys.data, values.data), ([7, 0, 5, 0], [8, 0, 6, 0]))
            with self.assertRaises(ValueError):
                layer.update(Tensor(1), Tensor(1))
            cache.layers[1].lazy_initialization(Tensor(1))
            self.assertTrue(cache.layers[1].is_initialized)
            with self.assertRaises(ValueError):
                lib.top.StaticCache(config=[SlidingLayer], max_cache_len=4)

    def test_masks_take_the_old_arguments(self):
        with loaded() as lib:
            make = lib.top.masking_utils.create_causal_mask
            ready = Tensor(ndim=4)
            self.assertIs(make(config=1, input_embeds=2, attention_mask=ready, cache_position=None), ready)
            cache = lib.top.StaticCache(config=[StaticLayer], max_cache_len=4)
            _, given = make(config=1, input_embeds=2, attention_mask=Tensor(), cache_position=Tensor(3),
                            past_key_values=cache, position_ids=4)
            self.assertEqual(cache.layers[0].cumulative_length.data, [3])
            self.assertEqual((given["inputs_embeds"], given["position_ids"]), (2, 4))
            self.assertIs(given["cache"], cache)
            _, given = make(config=1, inputs_embeds=5, cache=cache)
            self.assertEqual(given["inputs_embeds"], 5)
            self.assertIs(given["cache"], cache)

    def test_small_renames(self):
        with loaded() as lib:
            self.assertEqual(lib.top.AutoConfig.register("t5", 1), ("t5", 1))
            self.assertEqual(lib.top.AutoModel.register("t5", 1, exist_ok=False), ("t5", 1))
            self.assertEqual(lib.generic.check_model_inputs()("f"), ("merged", "f"))
            self.assertEqual(lib.generic.check_model_inputs("f"), ("merged", "f"))
            self.assertEqual(lib.top.modeling_utils.no_init_weights(), "no init")
            layer = types.SimpleNamespace(keys="k", values="v")
            self.assertEqual(lib.top.cache_utils.DynamicCache(layer)[0], ("k", "v"))
            ropes = lib.top.modeling_rope_utils.ROPE_INIT_FUNCTIONS
            self.assertEqual((ropes["llama3"], ropes["default"]), ("kept", lib.shim._default_rope))

    def test_plain_rope(self):
        class Steps:
            def to(self, **_):
                return self

            def __truediv__(self, dim):
                return dim

        with loaded() as lib, mock.patch.object(lib.shim.torch, "arange", return_value=Steps()) as arange:
            config = types.SimpleNamespace(rope_theta=100.0, hidden_size=8, num_attention_heads=4)
            self.assertEqual(lib.shim._default_rope(config), (1 / 100.0 ** 2, 1.0))
            arange.assert_called_once_with(0, 2, 2, dtype="int64")
            config = types.SimpleNamespace(rope_parameters={"rope_theta": 10.0}, head_dim=3)
            self.assertEqual(lib.shim._default_rope(config)[0], 1 / 10.0 ** 3)


if __name__ == "__main__":
    unittest.main()
