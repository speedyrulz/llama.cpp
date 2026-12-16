"""Test the conversion of ComfyUI int8 (ConvRot) checkpoints with small synthetic weights; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_comfy_int8.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import _int8_to_q8_0, gguf
from conversion.lfm2 import LFM2Model
from conversion.llama import LlamaModel
from conversion.qwen import Qwen2Model, Qwen3Model, Qwen3MoeModel, Qwen3_5TextModel

Q8_0 = gguf.GGMLQuantizationType.Q8_0
F16 = gguf.GGMLQuantizationType.F16
F32 = gguf.GGMLQuantizationType.F32
FileType = gguf.LlamaFileType

Q_PROJ = "model.layers.0.self_attn.q_proj"
O_PROJ = "model.layers.0.self_attn.o_proj"
DOWN = "model.layers.0.mlp.down_proj"
UP = "model.layers.0.mlp.up_proj"
EMBD = "model.embed_tokens"


def hadamard(base, n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.kron(h, torch.tensor(base, dtype=torch.float32))
    return h / n ** 0.5


def regular(n):
    return hadamard([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], n)


def sylvester(n):
    return hadamard([[1, 1], [1, -1]], n)


def rotate(x, h):
    return (x.reshape(-1, h.shape[0]) @ h).reshape(x.shape)


def random_int8(rows, cols, seed=0, peak=127):
    q = torch.randint(-peak, peak + 1, (rows, cols), generator=torch.Generator().manual_seed(seed), dtype=torch.int8)
    q[:, 0] = peak
    return q


def layer(name, q, scale=None, **config):
    if scale is None:
        scale = torch.linspace(1e-4, 9e-3, q.shape[0]).unsqueeze(-1)
    config = {"format": "int8_tensorwise", **config}
    return {
        name + ".weight": q,
        name + ".weight_scale": scale,
        name + ".comfy_quant": torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8),
    }


def convrot(name, q, gs, scale=None):
    return layer(name, q, scale, convrot=True, convrot_groupsize=gs)


def unrotated(tensors, name, gs=None):
    w = tensors[name + ".weight"].float() * tensors[name + ".weight_scale"]
    return (w if gs is None else rotate(w, regular(gs))).numpy()


def q8_0_parts(data):
    blocks = data.reshape(*data.shape[:-1], -1, 34)
    return blocks[..., :2].copy().view(np.float16)[..., 0], blocks[..., 2:].view(np.int8).reshape(*data.shape[:-1], -1)


class Converted:
    def __init__(self, model):
        tensors = {name: info for shard in model.gguf_writer.tensors for name, info in shard.items()}
        self.types = {name: info.dtype for name, info in tensors.items()}
        self.data = {name: np.array(gguf.LazyNumpyTensor.to_eager(info.tensor)) for name, info in tensors.items()}
        self.kv = {key: value.value for shard in model.gguf_writer.kv_data for key, value in shard.items()}
        self.ftype = model.ftype

    def weight(self, name):
        return gguf.quants.dequantize(self.data[name], self.types[name])

    def folded(self):
        return set(self.kv.get("prism.hadamard.weight_names", []))

    # the runtime computes W_f @ (H @ (D @ x)), so the weight it applies is W_f @ H @ D
    def runtime_weight(self, name):
        w = torch.from_numpy(np.array(self.weight(name), dtype=np.float32))
        if name not in self.folded():
            return w.numpy()
        offset = 0
        for width in self.kv["prism.hadamard.sign_widths"]:
            if width == w.shape[-1]:
                signs = torch.tensor(self.kv["prism.hadamard.sign_values"][offset:offset + width], dtype=torch.float32)
                return (rotate(w, sylvester(self.kv["prism.hadamard.block_size"])) * signs).numpy()
            offset += width
        raise AssertionError(f"no signs for {name}")


class TestInt8ToQ8_0(unittest.TestCase):
    def check_rows(self, q, scale, rtol=2 ** -11):
        d, out = q8_0_parts(_int8_to_q8_0(q.astype(np.float32) * scale))
        np.testing.assert_array_equal(out * d.repeat(32, axis=-1) == 0, (q == 0) | (scale == 0))
        np.testing.assert_allclose(out * d.repeat(32, axis=-1).astype(np.float64), q * scale.astype(np.float64), rtol=rtol)
        return d, out

    def test_int8_values_are_kept(self):
        for peak in (127, 126, 100, 1):
            with self.subTest(peak=peak):
                q = random_int8(40, 64, peak=peak).numpy()
                _, out = self.check_rows(q, np.linspace(1e-4, 9e-3, 40, dtype=np.float32)[:, None])
                np.testing.assert_array_equal(out, q)

    def test_row_without_unit_value(self):
        q = np.tile(np.array([[7, -5, 3, 3]], dtype=np.int8), (1, 8))
        _, out = self.check_rows(q, np.full((1, 1), 2e-3, dtype=np.float32))
        np.testing.assert_array_equal(out, q)

    def test_128_is_clipped(self):
        q = random_int8(1, 64).numpy().astype(np.int16)
        q[0, 0], q[0, 1] = -128, 128
        d, out = q8_0_parts(_int8_to_q8_0(q.astype(np.float32) * np.float32(1e-3)))
        np.testing.assert_array_equal(out, np.clip(q, -127, 127))
        np.testing.assert_array_equal(d, np.float16(1e-3))

    def test_zero_and_small_scales(self):
        q = random_int8(4, 32).numpy()
        data = q.astype(np.float32) * np.array([[0.0], [2.5e-14], [1e-6], [1e-5]], dtype=np.float32)
        d, out = q8_0_parts(_int8_to_q8_0(data))
        self.assertTrue(np.isfinite(d).all())
        np.testing.assert_array_equal(d[:2], 0)
        np.testing.assert_array_equal(out[0], 0)
        np.testing.assert_array_equal(out[2:], q[2:])
        # F16 has a fixed step of 2^-24 below 2^-14
        self.assertLessEqual(np.abs(d[2:, 0] - np.array([1e-6, 1e-5])).max(), 2 ** -25)

    def test_float_rows_use_normal_rounding(self):
        rows = np.random.default_rng(0).standard_normal((3, 64), dtype=np.float32)
        rows[1] = random_int8(1, 64).numpy()[0] * np.float32(1e-3)
        out = _int8_to_q8_0(rows)
        normal = gguf.quants.quantize(rows, Q8_0)
        np.testing.assert_array_equal(out[[0, 2]], normal[[0, 2]])
        np.testing.assert_array_equal(q8_0_parts(out)[1][1], random_int8(1, 64).numpy()[0])

    def test_width_must_fit_blocks(self):
        with self.assertRaises(gguf.QuantError):
            _int8_to_q8_0(np.zeros((2, 48), dtype=np.float32))


class TestComfyInt8Conversion(unittest.TestCase):
    def convert(self, model_class, shards, hparams=None, ftype=FileType.GUESSED, eager=False, metadata=True, **kwargs):
        shards = shards if isinstance(shards, list) else [shards]
        with tempfile.TemporaryDirectory() as directory:
            try:
                return self._convert(Path(directory), model_class, shards, hparams or {}, ftype, eager, metadata, **kwargs)
            except Exception as e:
                # traceback locals keep the safetensors mmap open, which blocks cleanup on Windows
                traceback.clear_frames(e.__traceback__)
                raise

    def _convert(self, path, model_class, shards, hparams, ftype, eager, metadata, **kwargs):
        hparams = {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "vocab_size": 8,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            **hparams,
        }
        (path / "config.json").write_text(json.dumps(hparams))
        weight_map = {}
        for i, tensors in enumerate(shards):
            file_name = "model.safetensors" if len(shards) == 1 else f"model-{i + 1:05}-of-{len(shards):05}.safetensors"
            save_file({name: t.contiguous() for name, t in tensors.items()}, str(path / file_name))
            weight_map.update(dict.fromkeys(tensors, file_name))
        if len(shards) > 1:
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        model = model_class(path, ftype, path / "out.gguf", hparams=hparams, eager=eager, **kwargs)
        model.prepare_tensors()
        if metadata:
            model.add_hadamard_metadata()
        result = Converted(model)
        del model
        return result

    def check_folded(self, result, gguf_name, tensors, name, gs):
        self.assertIn(gguf_name, result.folded())
        self.assertEqual(result.types[gguf_name], Q8_0)
        self.assertEqual(result.kv["prism.hadamard.block_size"], gs)
        _, q = q8_0_parts(result.data[gguf_name])
        # a signed permutation in each group keeps the magnitudes
        source = np.abs(tensors[name + ".weight"].numpy().astype(int)).reshape(len(q), -1, gs)
        np.testing.assert_array_equal(np.sort(np.abs(q.astype(int)).reshape(len(q), -1, gs)), np.sort(source))
        expected = unrotated(tensors, name, gs)
        np.testing.assert_allclose(result.runtime_weight(gguf_name), expected, atol=2 ** -10 * np.abs(expected).max())

    def test_fold_matches_rotated_weight(self):
        for gs in (4, 16, 64, 256):
            for eager in (False, True):
                with self.subTest(gs=gs, eager=eager):
                    tensors = {
                        **convrot(DOWN, random_int8(256, 512), gs),
                        **convrot(UP, random_int8(512, 256, seed=1), gs),
                    }
                    result = self.convert(LlamaModel, tensors, eager=eager)
                    self.check_folded(result, "blk.0.ffn_down.weight", tensors, DOWN, gs)
                    self.check_folded(result, "blk.0.ffn_up.weight", tensors, UP, gs)
                    self.assertEqual(result.kv["prism.hadamard.sign_widths"], [256, 512])
                    self.assertFalse([name for name in result.types if "comfy" in name or "scale" in name])

    def test_rows_follow_rope_permutation(self):
        tensors = convrot(Q_PROJ, random_int8(256, 256), 256)
        result = self.convert(LlamaModel, tensors)
        self.assertEqual(result.types["blk.0.attn_q.weight"], Q8_0)
        expected = LlamaModel.permute(torch.from_numpy(unrotated(tensors, Q_PROJ, 256)), 4, 4).numpy()
        np.testing.assert_allclose(result.runtime_weight("blk.0.attn_q.weight"), expected, atol=2 ** -10 * np.abs(expected).max())

    def test_mixed_group_sizes(self):
        tensors = {
            **convrot(DOWN, random_int8(256, 512), 256),
            **convrot(UP, random_int8(512, 256, seed=1), 256),
            **convrot(O_PROJ, random_int8(256, 256, seed=2), 64),
        }
        result = self.convert(LlamaModel, tensors)
        self.assertEqual(result.folded(), {"blk.0.ffn_down.weight", "blk.0.ffn_up.weight"})
        self.check_folded(result, "blk.0.ffn_down.weight", tensors, DOWN, 256)
        self.assertEqual(result.types["blk.0.attn_output.weight"], F16)
        np.testing.assert_allclose(result.weight("blk.0.attn_output.weight"), unrotated(tensors, O_PROJ, 64), atol=1e-3)

    def test_unfoldable_tensor_kind(self):
        tensors = {
            **convrot(EMBD, random_int8(8, 256), 256),
            **convrot(DOWN, random_int8(256, 512), 256),
        }
        result = self.convert(LlamaModel, tensors)
        self.assertEqual(result.folded(), {"blk.0.ffn_down.weight"})
        self.assertEqual(result.types["token_embd.weight"], F16)
        np.testing.assert_allclose(result.weight("token_embd.weight"), unrotated(tensors, EMBD, 256), atol=1e-3)

    def test_unsupported_arch_undoes_rotation(self):
        tensors = convrot(DOWN, random_int8(256, 512), 256)
        for ftype, qtype, atol in ((FileType.GUESSED, F16, 1e-3), (FileType.MOSTLY_Q8_0, Q8_0, 2e-2), (FileType.ALL_F32, F32, 1e-5)):
            with self.subTest(ftype=ftype):
                result = self.convert(Qwen2Model, tensors, ftype=ftype)
                self.assertFalse(result.folded())
                self.assertNotIn("prism.hadamard.version", result.kv)
                self.assertEqual(result.types["blk.0.ffn_down.weight"], qtype)
                np.testing.assert_allclose(result.weight("blk.0.ffn_down.weight"), unrotated(tensors, DOWN, 256), atol=atol)

    def test_plain_int8_is_kept(self):
        q = random_int8(256, 512)
        for scale in (None, torch.tensor(3e-3), torch.tensor([3e-3])):
            with self.subTest(scale=scale):
                tensors = layer(DOWN, q, scale)
                for model_class in (LlamaModel, Qwen2Model):
                    result = self.convert(model_class, tensors)
                    self.assertFalse(result.folded())
                    self.assertEqual(result.types["blk.0.ffn_down.weight"], Q8_0)
                    np.testing.assert_array_equal(q8_0_parts(result.data["blk.0.ffn_down.weight"])[1], q.numpy())

    def test_width_not_multiple_of_32(self):
        tensors = {**convrot(DOWN, random_int8(256, 528), 16), **layer(UP, random_int8(528, 48))}
        for ftype in (FileType.GUESSED, FileType.MOSTLY_Q8_0):
            with self.subTest(ftype=ftype):
                result = self.convert(LlamaModel, tensors, ftype=ftype)
                self.assertEqual(result.types["blk.0.ffn_down.weight"], F16)
                self.assertEqual(result.types["blk.0.ffn_up.weight"], F16)
                np.testing.assert_allclose(result.runtime_weight("blk.0.ffn_down.weight"), unrotated(tensors, DOWN, 16), atol=2e-3)

    def test_output_type_override(self):
        tensors = convrot(DOWN, random_int8(256, 512), 256)
        for ftype, qtype in ((FileType.ALL_F32, F32), (FileType.MOSTLY_F16, F16), (FileType.MOSTLY_Q8_0, Q8_0)):
            with self.subTest(ftype=ftype):
                result = self.convert(LlamaModel, tensors, ftype=ftype)
                self.assertEqual(result.types["blk.0.ffn_down.weight"], qtype)
                expected = unrotated(tensors, DOWN, 256)
                np.testing.assert_allclose(result.runtime_weight("blk.0.ffn_down.weight"), expected, atol=2 ** -10 * np.abs(expected).max())

    def test_scale_in_other_shard(self):
        tensors = convrot(DOWN, random_int8(256, 512), 256)
        shards = [{name: t for name, t in tensors.items() if name.endswith(".weight_scale") == first} for first in (True, False)]
        for eager in (False, True):
            with self.subTest(eager=eager):
                self.check_folded(self.convert(LlamaModel, shards, eager=eager), "blk.0.ffn_down.weight", tensors, DOWN, 256)

    def test_zero_row(self):
        scale = torch.full((256, 1), 1e-3)
        scale[3] = 0
        q = random_int8(256, 512)
        q[5] = 0
        tensors = convrot(DOWN, q, 256, scale)
        result = self.convert(LlamaModel, tensors)
        self.check_rows_zero(result.data["blk.0.ffn_down.weight"], (3, 5))

    def check_rows_zero(self, data, rows):
        d, q = q8_0_parts(data)
        self.assertTrue(np.isfinite(d).all())
        for i in rows:
            np.testing.assert_array_equal(d[i], 0)
            np.testing.assert_array_equal(q[i], 0)

    def test_fuse_qkv(self):
        tensors = {}
        for i, part in enumerate("qkv"):
            tensors.update(convrot(f"model.layers.0.self_attn.{part}_proj", random_int8(256, 256, seed=i), 256))
        result = self.convert(Qwen3_5TextModel, tensors, self.QWEN35, fuse_qkv=True)
        self.assertEqual(result.folded(), {"blk.0.attn_qkv.weight"})
        self.assertEqual(result.types["blk.0.attn_qkv.weight"], Q8_0)
        expected = np.concatenate([unrotated(tensors, f"model.layers.0.self_attn.{part}_proj", 256) for part in "qkv"])
        np.testing.assert_allclose(result.runtime_weight("blk.0.attn_qkv.weight"), expected, atol=2 ** -10 * np.abs(expected).max())

    QWEN35 = {
        "architectures": ["Qwen3_5TextModel"],
        "layer_types": ["linear_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }

    def test_linear_attention(self):
        prefix = "layers.0.linear_attn."
        tensors = {
            **convrot(prefix + "in_proj_qkv", random_int8(512, 256), 256),
            **convrot(prefix + "in_proj_z", random_int8(256, 256, seed=1), 256),
            **convrot(prefix + "out_proj", random_int8(256, 256, seed=2), 256),
        }
        result = self.convert(Qwen3_5TextModel, {"model." + name: t for name, t in tensors.items()}, self.QWEN35)
        self.assertEqual(result.folded(), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight"})
        self.assertTrue(all(result.types[name] == Q8_0 for name in result.folded()))
        # the folded output projection keeps the grouped head order of the checkpoint, and the runtime permutes its input
        self.assertTrue(result.kv["prism.hadamard.gdn_v_grouped"])
        expected = unrotated(tensors, prefix + "out_proj", 256)
        np.testing.assert_allclose(result.runtime_weight("blk.0.ssm_out.weight"), expected, atol=2 ** -10 * np.abs(expected).max())

        # with the head order of the fallback path, plain int8 values also stay
        plain = {"model." + prefix + "out_proj" + name: t for name, t in (
            (n.removeprefix(prefix + "out_proj"), t) for n, t in layer(prefix + "out_proj", random_int8(256, 256)).items())}
        result = self.convert(Qwen3_5TextModel, plain, self.QWEN35)
        order = np.arange(256).reshape(2, 2, 64).transpose(1, 0, 2).reshape(-1)
        np.testing.assert_array_equal(q8_0_parts(result.data["blk.0.ssm_out.weight"])[1], random_int8(256, 256).numpy()[:, order])

    def test_mtp_layer(self):
        tensors = {
            **convrot(DOWN, random_int8(256, 512), 256),
            **convrot("mtp.layers.0.mlp.down_proj", random_int8(256, 512, seed=1), 256),
        }
        hparams = {**self.QWEN35, "architectures": ["Qwen3_5ForCausalLM"], "mtp_num_hidden_layers": 1}
        for mtp_only in (False, True):
            with self.subTest(mtp_only=mtp_only), patch.object(Qwen3_5TextModel, "mtp_only", mtp_only, create=True), \
                    patch.object(Qwen3_5TextModel, "no_mtp", False, create=True):
                result = self.convert(Qwen3_5TextModel, tensors, hparams)
                self.assertEqual(result.folded(), {"blk.1.ffn_down.weight"} if mtp_only else {"blk.0.ffn_down.weight", "blk.1.ffn_down.weight"})
                expected = unrotated(tensors, "mtp.layers.0.mlp.down_proj", 256)
                np.testing.assert_allclose(result.runtime_weight("blk.1.ffn_down.weight"), expected, atol=2 ** -10 * np.abs(expected).max())

    def test_mtp_only_keeps_head_scale(self):
        tensors = {
            **convrot("mtp.layers.0.mlp.down_proj", random_int8(256, 512), 256),
            **convrot("lm_head", random_int8(8, 256, seed=1), 256),
            **convrot(EMBD, random_int8(8, 256, seed=2), 256),
            **convrot(DOWN, random_int8(256, 512, seed=3), 256),
        }
        hparams = {**self.QWEN35, "architectures": ["Qwen3_5ForCausalLM"], "mtp_num_hidden_layers": 1}
        with patch.object(Qwen3_5TextModel, "mtp_only", True, create=True), patch.object(Qwen3_5TextModel, "no_mtp", False, create=True):
            result = self.convert(Qwen3_5TextModel, tensors, hparams)
        self.assertEqual(set(result.types), {"blk.1.ffn_down.weight", "output.weight", "token_embd.weight"})
        self.assertEqual(result.folded(), {"blk.1.ffn_down.weight", "output.weight"})
        for gguf_name, name in (("output.weight", "lm_head"), ("token_embd.weight", EMBD)):
            expected = unrotated(tensors, name, 256)
            np.testing.assert_allclose(result.runtime_weight(gguf_name), expected, atol=2 ** -9 * np.abs(expected).max())

    def test_rerank_head_is_not_folded(self):
        tensors = {**convrot("lm_head", random_int8(8, 256), 256), **convrot(DOWN, random_int8(256, 512), 256)}

        def set_rerank(model):
            model.is_rerank, model.is_tied_embeddings = True, False
            model.token_false_id, model.token_true_id = 3, 5

        with patch.object(Qwen3Model, "_is_qwen3_reranker", return_value=True), \
                patch.object(Qwen3Model, "_find_rerank_config", autospec=True, side_effect=set_rerank):
            result = self.convert(Qwen3Model, tensors, {"architectures": ["Qwen3ForCausalLM"]})
        self.assertEqual(result.folded(), {"blk.0.ffn_down.weight"})
        expected = unrotated(tensors, "lm_head", 256)[[5, 3]]
        np.testing.assert_allclose(result.weight("cls.output.weight"), expected, atol=2 ** -9 * np.abs(expected).max())

    def test_lfm2_is_not_folded(self):
        tensors = convrot("model.layers.0.self_attn.q_proj", random_int8(256, 256), 256)
        result = self.convert(LFM2Model, tensors, {"block_ff_dim": 512})
        self.assertFalse(result.folded())

    def test_stacked_experts_undo_rotation(self):
        tensors = {}
        for i in range(2):
            for j, part in enumerate(("gate_proj", "up_proj", "down_proj")):
                shape = (256, 512) if part == "down_proj" else (512, 256)
                tensors.update(convrot(f"model.layers.0.mlp.experts.{i}.{part}", random_int8(*shape, seed=3 * i + j), 256))
        result = self.convert(Qwen3MoeModel, tensors, {"num_experts": 2, "moe_intermediate_size": 512}, ftype=FileType.ALL_F32)
        self.assertFalse(result.folded())
        expected = np.stack([unrotated(tensors, f"model.layers.0.mlp.experts.{i}.down_proj", 256) for i in range(2)])
        np.testing.assert_allclose(result.weight("blk.0.ffn_down_exps.weight"), expected, atol=1e-5)

    def test_invalid_checkpoints(self):
        q = random_int8(256, 512)
        good = convrot(DOWN, q, 256)
        cases = {
            "not yet supported": layer(DOWN, q, format="asym_w4a8_int8"),
            "no weight_scale": {name: t for name, t in good.items() if not name.endswith("_scale")},
            "power of 4": convrot(DOWN, q, 128),
            "does not fit group size": convrot(DOWN, random_int8(256, 544), 256),
            "scale shape": convrot(DOWN, q, 256, torch.ones(3, 1)),
            "dtype": {**good, DOWN + ".weight": q.float()},
        }
        for message, tensors in cases.items():
            with self.subTest(message), self.assertRaisesRegex((ValueError, NotImplementedError), message):
                self.convert(LlamaModel, tensors)

    def test_config_without_weight(self):
        tensors = convrot(DOWN, random_int8(256, 512), 256)
        tensors[UP + ".comfy_quant"] = tensors[DOWN + ".comfy_quant"].clone()
        self.check_folded(self.convert(LlamaModel, tensors), "blk.0.ffn_down.weight", tensors, DOWN, 256)


if __name__ == "__main__":
    unittest.main()
