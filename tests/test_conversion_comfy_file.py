"""Test the conversion of a single ComfyUI text encoder file with small synthetic weights; no GPU, network or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_comfy_file.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import traceback
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

import convert_hf_to_gguf
from conversion import comfy
from conversion.base import ModelBase, gguf
from conversion.llama import LlamaModel
from conversion.qwen import Qwen3Model

FileType = gguf.LlamaFileType
Q8_0 = gguf.GGMLQuantizationType.Q8_0
F16 = gguf.GGMLQuantizationType.F16
BF16 = gguf.GGMLQuantizationType.BF16
F8 = gguf.GGMLQuantizationType.F8_E4M3
NVFP4 = gguf.GGMLQuantizationType.NVFP4

Q_PROJ = "model.layers.0.self_attn.q_proj"
DOWN = "model.layers.0.mlp.down_proj"
GATE = "model.layers.0.mlp.gate_proj"
NORM = "model.norm.weight"

HPARAMS = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "num_hidden_layers": 1,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 8,
    "max_position_embeddings": 128,
    "rms_norm_eps": 1e-5,
}


def llama_tensors():
    g = torch.Generator().manual_seed(0)

    def w(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    prefix = "model.layers.0."
    return {
        "model.embed_tokens.weight": w(8, 64),
        NORM: w(64),
        prefix + "input_layernorm.weight": w(64),
        prefix + "post_attention_layernorm.weight": w(64),
        **{prefix + f"self_attn.{p}_proj.weight": w(64, 64) for p in "qkvo"},
        prefix + "mlp.gate_proj.weight": w(96, 64),
        prefix + "mlp.up_proj.weight": w(96, 64),
        prefix + "mlp.down_proj.weight": w(64, 96),
    }


def config_tensor(**config):
    return torch.tensor(list(json.dumps(config).encode("utf-8")), dtype=torch.uint8)


def fp8_weight(rows, cols, seed=0):
    x = torch.randn(rows, cols, generator=torch.Generator().manual_seed(seed))
    return x.to(torch.float8_e4m3fn)


def fp8_layer(name, weight, scale: float | list[float]):
    return {
        name + ".weight": weight,
        name + ".weight_scale": torch.tensor(scale),
        name + ".comfy_quant": config_tensor(format="float8_e4m3fn"),
    }


# random nvfp4 values in the layout of ComfyUI, and the weight that they stand for
def nvfp4_layer(name, rows, cols, scale_2=0.25, seed=0):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, (rows, cols), dtype=np.uint8)
    scales = rng.integers(1, 0x7F, (rows, cols // 16), dtype=np.uint8)
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    values = np.concatenate([values, -values])

    padded_rows, padded_cols = -(-rows // 128) * 128, -(-(cols // 16) // 4) * 4
    stored = np.zeros(padded_rows * padded_cols, dtype=np.uint8)
    for r in range(rows):
        for c in range(cols // 16):
            tile = r // 128 * (padded_cols // 4) + c // 4
            stored[tile * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4] = scales[r, c]

    tensors = {
        name + ".weight": torch.from_numpy(codes[:, ::2] << 4 | codes[:, 1::2]),
        name + ".weight_scale": torch.from_numpy(stored.reshape(padded_rows, padded_cols)).view(torch.float8_e4m3fn),
        name + ".weight_scale_2": torch.tensor(scale_2),
        name + ".comfy_quant": config_tensor(format="nvfp4"),
    }
    scales = torch.from_numpy(scales).view(torch.float8_e4m3fn).float().numpy() * scale_2
    return tensors, values[codes] * np.repeat(scales, 16, axis=1)


def write_header(path, shapes):
    header = {name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]} for name, shape in shapes.items()}
    data = json.dumps(header).encode("utf-8")
    path.write_bytes(len(data).to_bytes(8, "little") + data)


def encoder_shapes(layers, hidden, vocab, extra=()):
    shapes = {"model.embed_tokens.weight": [vocab, hidden], "model.norm.weight": [hidden]}
    for i in range(layers):
        for part in ("post_attention_layernorm.weight", "self_attn.q_proj.weight", "self_attn.v_proj.weight", "mlp.down_proj.weight", *extra):
            shapes[f"model.layers.{i}.{part}"] = [hidden]
    return shapes


QK_NORM = ("self_attn.q_norm.weight",)
GEMMA = QK_NORM + ("post_feedforward_layernorm.weight",)


class Converted:
    def __init__(self, model):
        self.model = model
        tensors = {name: info for shard in model.gguf_writer.tensors for name, info in shard.items()}
        self.types = {name: info.dtype for name, info in tensors.items()}
        self.data = {name: np.array(gguf.LazyNumpyTensor.to_eager(info.tensor)) for name, info in tensors.items()}

    def weight(self, name):
        if self.types[name] == F8:
            return torch.from_numpy(self.data[name]).view(torch.float8_e4m3fn).float().numpy()
        return gguf.quants.dequantize(self.data[name], self.types[name])


class TempDirTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.base = self.path / "base"
        self.base.mkdir()
        self.file = self.path / "encoder.safetensors"
        self.write_config(HPARAMS)

    def write_config(self, hparams):
        (self.base / "config.json").write_text(json.dumps(hparams))

    def save(self, tensors, metadata=None):
        if self.file.exists():
            # Windows cannot replace a file that a converted model still maps
            self.file = Path(tempfile.mkdtemp(dir=self.path)) / self.file.name
        save_file({name: t.contiguous() for name, t in tensors.items()}, str(self.file), metadata=metadata)

    def check_error(self, message, func, *args):
        with self.assertRaises((ValueError, NotImplementedError)) as cm:
            func(*args)
        self.assertEqual(str(cm.exception), message)


class TestInspect(TempDirTest):
    def inspect(self, shapes):
        write_header(self.file, shapes)
        return comfy.inspect(self.file)

    def test_other_model_kinds(self):
        diffusion = "encoder.safetensors is a diffusion model, not a text encoder. llama.cpp cannot run diffusion models."
        cases = [
            (["model.diffusion_model.input_blocks.0.weight"], diffusion),
            (["double_blocks.0.img_attn.qkv.weight"], diffusion),
            (["joint_blocks.0.x_block.attn.qkv.weight"], diffusion),
            (["model.diffusion_model.a.weight", "text_encoders.clip_l.a.weight"],
             "encoder.safetensors contains a diffusion model and text encoders; extract or download the separate text encoder file."),
            (["lora_unet_down_blocks_0.lora_down.weight"],
             "encoder.safetensors is a LoRA, not a text encoder. Use a text encoder file, or convert_lora_to_gguf.py for a PEFT adapter."),
            (["decoder.conv_in.weight"], "encoder.safetensors is a VAE, not a text encoder. llama.cpp cannot run a VAE."),
            (["text_model.encoder.layers.0.mlp.fc1.weight"],
             "encoder.safetensors is a CLIP-L or CLIP-G encoder, not a text encoder. llama.cpp cannot run these encoders."),
        ]
        for names, message in cases:
            with self.subTest(names[0]):
                write_header(self.file, {name: [4, 4] for name in names})
                self.check_error(message, comfy.inspect, self.file)

    def test_families(self):
        qwen_vl = {**encoder_shapes(28, 3584, 152064), "model.layers.0.self_attn.k_proj.bias": [512]}
        visual = {"visual.blocks.0.mlp.gate_proj.weight": [1280]}
        cases = {
            "Qwen/Qwen3-0.6B": encoder_shapes(28, 1024, 151936, QK_NORM),
            "Qwen/Qwen3-4B": encoder_shapes(36, 2560, 151936, QK_NORM),
            "Qwen/Qwen3-8B": encoder_shapes(36, 4096, 151936, QK_NORM),
            "Qwen/Qwen2.5-VL-7B-Instruct": {**qwen_vl, **visual},
            "google/gemma-3-4b-it": encoder_shapes(34, 2560, 262208, GEMMA),
            "google/gemma-3-12b-it": encoder_shapes(48, 3840, 262208, GEMMA),
        }
        for repo, shapes in cases.items():
            with self.subTest(repo):
                encoder = self.inspect(shapes)
                self.assertEqual(encoder.repo, repo)
                self.assertEqual(encoder.quant, [])
                self.assertEqual(encoder.has_vision, "VL" in repo)

        gemma4 = encoder_shapes(48, 3840, 262144, GEMMA)
        del gemma4["model.layers.5.self_attn.v_proj.weight"]
        unknown = {
            "Qwen2-VL": {**qwen_vl, "visual.blocks.0.mlp.fc1.weight": [1280]},
            "Qwen3-VL": {**encoder_shapes(36, 2560, 151936, QK_NORM), **visual},
            "Qwen3 14B": encoder_shapes(40, 5120, 151936, QK_NORM),
            "Gemma 3 1B": encoder_shapes(26, 1152, 262144, GEMMA),
            "Gemma 4": gemma4,
            "Llama": encoder_shapes(32, 4096, 128256),
        }
        for name, shapes in unknown.items():
            with self.subTest(name):
                self.assertIsNone(self.inspect(shapes).repo)

    def test_language_model_prefix(self):
        shapes = {name.replace("model.", "language_model.model.", 1): shape for name, shape in encoder_shapes(34, 2560, 262208, GEMMA).items()}
        self.assertEqual(self.inspect(shapes).repo, "google/gemma-3-4b-it")

    def test_unknown_needs_base_model(self):
        write_header(self.file, encoder_shapes(2, 64, 8))
        self.check_error("Could not identify the text encoder encoder.safetensors (layers=2, hidden=64, vocab=8). "
                         "Pass --base-model <HF repo or folder with config.json and tokenizer>.", comfy.prepare, self.file, None, [])

    def test_unsupported_quant_format(self):
        for fmt in ("mxfp8", "float8_e5m2"):
            with self.subTest(fmt):
                self.save({**llama_tensors(), DOWN + ".comfy_quant": config_tensor(format=fmt)})
                self.check_error(f"encoder.safetensors: ComfyUI quant format '{fmt}' (layer '{DOWN}') is not supported yet. "
                                 "Use the bf16 file, or a file which has only fp8, nvfp4 or int8 layers.", comfy.inspect, self.file)

    def test_unsupported_format_of_vision_layer_is_ignored(self):
        self.save({**llama_tensors(), "vision_model.a.comfy_quant": config_tensor(format="mxfp8")})
        self.assertEqual(comfy.inspect(self.file).quant, [])

    def test_base_config_mismatch(self):
        self.save(llama_tensors())
        self.write_config({**HPARAMS, "hidden_size": 128, "num_hidden_layers": 2})
        self.check_error(f"{self.base} expects hidden=128, layers=2; the file has hidden=64, layers=1.",
                         comfy.prepare, self.file, str(self.base), [])
        self.write_config({**HPARAMS, "vocab_size": 9})
        self.check_error(f"{self.base} expects vocab=9; the file has vocab=8.", comfy.prepare, self.file, str(self.base), [])

    def test_base_quantization_config_is_removed(self):
        self.save(llama_tensors())
        self.write_config({**HPARAMS, "quantization_config": {"quant_method": "fp8"}})
        self.assertNotIn("quantization_config", comfy.prepare(self.file, str(self.base), []).hparams)

    def test_repository_from_table(self):
        write_header(self.file, encoder_shapes(36, 2560, 151936, QK_NORM))
        self.write_config({**HPARAMS, "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                           "hidden_size": 2560, "num_hidden_layers": 36, "vocab_size": 151936})
        with patch("huggingface_hub.snapshot_download", return_value=str(self.base)) as download, \
                self.assertLogs("hf-to-gguf", "INFO") as log:
            download.side_effect = lambda **kwargs: self.assertIn("Qwen/Qwen3-4B", log.output[0]) or str(self.base)
            prepared = comfy.prepare(self.file, None, ["*.json"])
        # more than one worker can fail on Windows without symlinks
        download.assert_called_once_with(repo_id="Qwen/Qwen3-4B", allow_patterns=["*.json"], max_workers=1)
        self.assertEqual(prepared.base, "Qwen/Qwen3-4B")
        self.assertEqual(prepared.dir_model, self.base)

    def test_repository_error(self):
        write_header(self.file, encoder_shapes(34, 2560, 262208, GEMMA))
        with patch("huggingface_hub.snapshot_download", side_effect=OSError("401 gated")):
            self.check_error("Could not get config and tokenizer from google/gemma-3-4b-it: 401 gated\n"
                             "Accept the licence and set HF_TOKEN, or pass --base-model <local folder>.", comfy.prepare, self.file, None, [])


class TestConversion(TempDirTest):
    def convert(self, ftype=FileType.GUESSED, model_class: type[ModelBase] = LlamaModel, **kwargs):
        try:
            prepared = comfy.prepare(self.file, str(self.base), [])
            with patch.object(model_class, "weights_file", prepared.weights_file):
                return self.run_model(model_class(prepared.dir_model, ftype, self.path / "out.gguf", hparams=dict(prepared.hparams), **kwargs))
        except Exception as e:
            # traceback locals keep the safetensors mmap open, which blocks cleanup on Windows
            traceback.clear_frames(e.__traceback__)
            raise

    def run_model(self, model):
        model.prepare_tensors()
        return Converted(model)

    def convert_folder(self, tensors):
        folder = self.path / "folder"
        folder.mkdir(exist_ok=True)
        (folder / "config.json").write_text(json.dumps(HPARAMS))
        save_file({name: t.contiguous() for name, t in tensors.items()}, str(folder / "model.safetensors"))
        return self.run_model(LlamaModel(folder, FileType.GUESSED, self.path / "out.gguf"))

    def assert_same(self, a, b):
        self.assertEqual(a.types, b.types)
        for name in a.data:
            np.testing.assert_array_equal(a.data[name], b.data[name], err_msg=name)

    def test_same_as_folder_layout(self):
        tensors = llama_tensors()
        self.save(tensors)
        # the base model has its own weight map, which must not be used
        (self.base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model.a.weight": "model-00001-of-00001.safetensors"}}))
        expected = self.convert_folder(tensors)
        for eager in (False, True):
            with self.subTest(eager=eager):
                self.assert_same(self.convert(eager=eager), expected)

    def test_extra_entries_are_dropped(self):
        tensors = llama_tensors()
        extra = {name: torch.zeros(4, dtype=torch.uint8) for name in ("spiece_model", "tekken_model", "tokenizer_json")}
        self.save({**tensors, **extra, "scaled_fp8": torch.zeros(0).to(torch.float8_e4m3fn)})
        self.assert_same(self.convert(), self.convert_folder(tensors))

    def fp8_tensors(self):
        return {
            **llama_tensors(),
            **fp8_layer(DOWN, fp8_weight(64, 96), 0.25),
            **fp8_layer("model.layers.0.mlp.gate_proj", fp8_weight(96, 64, seed=1), 0.5),
        }

    def check_fp8(self, result):
        tensors = self.fp8_tensors()
        for gguf_name, name, scale in (("blk.0.ffn_down.weight", DOWN, 0.25), ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj", 0.5)):
            self.assertEqual(result.types[gguf_name], F8)
            np.testing.assert_array_equal(result.weight(gguf_name), tensors[name + ".weight"].float().numpy())
            np.testing.assert_array_equal(result.data[gguf_name.replace(".weight", ".scale")], np.array([scale], dtype=np.float32))

    def test_fp8_is_kept(self):
        self.save(self.fp8_tensors())
        self.assertEqual(comfy.inspect(self.file).quant, ["float8_e4m3fn"])
        for eager in (False, True):
            with self.subTest(eager=eager):
                self.check_fp8(self.convert(eager=eager))
        # a model folder with the same tensors also works
        self.check_fp8(self.convert_folder(self.fp8_tensors()))

    def test_fp8_errors(self):
        for message, tensors in (
            ("no weight_scale", {name: t for name, t in self.fp8_tensors().items() if not name.endswith("_scale")}),
            ("scale shape", fp8_layer(DOWN, fp8_weight(64, 96), [1.0, 1.0])),
            ("dtype torch.bfloat16", fp8_layer(DOWN, torch.zeros(64, 96, dtype=torch.bfloat16), 1.0)),
        ):
            with self.subTest(message):
                self.save({**llama_tensors(), **tensors})
                with self.assertRaisesRegex(ValueError, message):
                    self.convert()

    def test_fp8_is_dequantized(self):
        tensors = self.fp8_tensors()
        self.save(tensors)
        expected = tensors[DOWN + ".weight"].float().numpy() * 0.25
        for ftype, fp8_as_q8, qtype, atol in ((FileType.MOSTLY_F16, False, F16, 1e-3), (FileType.GUESSED, True, Q8_0, 2e-2),
                                              (FileType.ALL_F32, False, gguf.GGMLQuantizationType.F32, 0)):
            for eager in (False, True):
                with self.subTest(qtype=qtype, eager=eager):
                    result = self.convert(ftype, eager=eager, fp8_as_q8=fp8_as_q8)
                    self.assertEqual(result.types["blk.0.ffn_down.weight"], qtype)
                    self.assertNotIn("blk.0.ffn_down.scale", result.types)
                    np.testing.assert_allclose(result.weight("blk.0.ffn_down.weight"), expected, atol=atol * np.abs(expected).max())

    def test_fp8_weight_which_cannot_stay_is_scaled(self):
        tensors = {**llama_tensors(), **fp8_layer("model.embed_tokens", fp8_weight(8, 64), 0.25)}
        self.save(tensors)
        result = self.convert()
        self.assertEqual(result.types["token_embd.weight"], BF16)
        expected = (tensors["model.embed_tokens.weight"].float() * 0.25).to(torch.bfloat16).float().numpy()
        np.testing.assert_array_equal(result.weight("token_embd.weight"), expected)

    def test_old_scaled_fp8_layout(self):
        tensors = {
            **llama_tensors(),
            DOWN + ".weight": fp8_weight(64, 96),
            DOWN + ".scale_weight": torch.tensor(0.25),
            DOWN + ".scale_input": torch.tensor(1.0),
            "model.layers.0.mlp.gate_proj.weight": fp8_weight(96, 64, seed=1),
            "model.layers.0.mlp.gate_proj.scale_weight": torch.tensor(0.5),
            "scaled_fp8": torch.zeros(0).to(torch.float8_e4m3fn),
        }
        self.save(tensors)
        self.assertEqual(comfy.inspect(self.file).quant, ["float8_e4m3fn"])
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(eager=eager)
                self.check_fp8(result)
                self.assertNotIn("blk.0.ffn_down.input_scale", result.types)

    def test_plain_fp8_has_scale_1(self):
        self.save({**llama_tensors(), DOWN + ".weight": fp8_weight(64, 96)})
        self.assertEqual(comfy.inspect(self.file).quant, ["float8_e4m3fn"])
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(eager=eager)
                self.assertEqual(result.types["blk.0.ffn_down.weight"], F8)
                np.testing.assert_array_equal(result.weight("blk.0.ffn_down.weight"), fp8_weight(64, 96).float().numpy())
                np.testing.assert_array_equal(result.data["blk.0.ffn_down.scale"], np.array([1.0], dtype=np.float32))

    def test_missing_output_warns_if_not_tied(self):
        self.save(llama_tensors())
        self.write_config({**HPARAMS, "tie_word_embeddings": False})
        with self.assertLogs("hf-to-gguf", "WARNING") as log:
            comfy.prepare(self.file, str(self.base), [])
        self.assertIn("has no lm_head", log.output[0])

    def test_quantization_metadata(self):
        tensors = {name: t for name, t in self.fp8_tensors().items() if not name.endswith(".comfy_quant")}
        layers = {name: {"format": "float8_e4m3fn"} for name in (DOWN, "model.layers.0.mlp.gate_proj")}
        self.save(tensors, metadata={"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": layers})})
        self.assertEqual(comfy.inspect(self.file).quant, ["float8_e4m3fn"])
        self.check_fp8(self.convert())

    def test_int8_is_kept(self):
        q = torch.randint(-127, 128, (64, 64), generator=torch.Generator().manual_seed(0), dtype=torch.int8)
        q[:, 0] = 127
        for convrot in (False, True):
            with self.subTest(convrot=convrot):
                config = {"format": "int8_tensorwise", "convrot": convrot, "convrot_groupsize": 64}
                self.save({**llama_tensors(), Q_PROJ + ".weight": q, Q_PROJ + ".weight_scale": torch.full((64, 1), 1e-3),
                           Q_PROJ + ".comfy_quant": config_tensor(**config)})
                self.assertEqual(comfy.inspect(self.file).quant, ["int8_tensorwise"])
                self.assertEqual(self.convert().types["blk.0.attn_q.weight"], Q8_0)

    def nvfp4_tensors(self):
        q, q_expected = nvfp4_layer(Q_PROJ, 64, 64)
        gate, gate_expected = nvfp4_layer(GATE, 96, 64, scale_2=0.5, seed=1)
        fp8 = fp8_layer("model.layers.0.mlp.up_proj", fp8_weight(96, 64), 0.25)
        return {**llama_tensors(), **q, **gate, **fp8}, {"blk.0.attn_q.weight": q_expected, "blk.0.ffn_gate.weight": gate_expected}

    def check_nvfp4(self, result, expected):
        # llama.cpp has another order of the Q rows
        q = expected["blk.0.attn_q.weight"]
        expected = {**expected, "blk.0.attn_q.weight": q.reshape(4, 2, 8, 64).swapaxes(1, 2).reshape(64, 64)}
        for name, scale in (("blk.0.attn_q", 0.25), ("blk.0.ffn_gate", 0.5)):
            self.assertEqual(result.types[name + ".weight"], NVFP4)
            np.testing.assert_array_equal(result.data[name + ".scale"], np.array([scale], dtype=np.float32))
            np.testing.assert_array_equal(result.weight(name + ".weight") * scale, expected[name + ".weight"])
        self.assertEqual(result.types["blk.0.ffn_up.weight"], F8)
        np.testing.assert_array_equal(result.weight("blk.0.ffn_up.weight"), fp8_weight(96, 64).float().numpy())
        self.assertEqual(result.types["blk.0.attn_k.weight"], BF16)

    def test_nvfp4_is_kept(self):
        tensors, expected = self.nvfp4_tensors()
        self.save(tensors)
        self.assertEqual(comfy.inspect(self.file).quant, ["float8_e4m3fn", "nvfp4"])
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(eager=eager)
                self.check_nvfp4(result, expected)
                # packed at write time, not held in memory
                for info in result.model.gguf_writer.tensors[0].values():
                    if info.dtype == NVFP4:
                        self.assertIsInstance(info.tensor, gguf.LazyNumpyTensor)
        self.check_nvfp4(self.convert_folder(tensors), expected)

        # a model class whose filter keeps only weights
        base_filter = LlamaModel.filter_tensors
        with patch.object(LlamaModel, "filter_tensors", lambda self, item: base_filter(item) if item[0].endswith(".weight") else None):
            self.check_nvfp4(self.convert(), expected)

        # block scales as uint8, and an input scale which ComfyUI does not use for a text encoder
        scale_name = GATE + ".weight_scale"
        self.save({**tensors, scale_name: tensors[scale_name].view(torch.uint8), GATE + ".input_scale": torch.tensor(2.0)})
        result = self.convert()
        self.check_nvfp4(result, expected)
        self.assertNotIn("blk.0.ffn_gate.input_scale", result.types)

        layers = {name.removesuffix(".comfy_quant"): json.loads(bytes(t.tolist())) for name, t in tensors.items() if name.endswith(".comfy_quant")}
        self.save({name: t for name, t in tensors.items() if not name.endswith(".comfy_quant")},
                  metadata={"_quantization_metadata": json.dumps({"layers": layers})})
        self.check_nvfp4(self.convert(), expected)

    def test_nvfp4_is_dequantized(self):
        tensors, expected = self.nvfp4_tensors()
        self.save(tensors)
        gate = expected["blk.0.ffn_gate.weight"]
        for ftype, fp8_as_q8, qtype, rtol in ((FileType.ALL_F32, False, gguf.GGMLQuantizationType.F32, 0), (FileType.MOSTLY_BF16, False, BF16, 0),
                                              (FileType.MOSTLY_F16, False, F16, 0), (FileType.MOSTLY_Q8_0, False, Q8_0, 5e-3), (FileType.GUESSED, True, Q8_0, 5e-3)):
            for eager in (False, True):
                with self.subTest(ftype=ftype, eager=eager):
                    result = self.convert(ftype, eager=eager, fp8_as_q8=fp8_as_q8)
                    self.assertNotIn("blk.0.ffn_gate.scale", result.types)
                    self.assertEqual({result.types[f"blk.0.{name}.weight"] for name in ("attn_q", "ffn_gate", "ffn_up")}, {qtype})
                    # each value has at most 6 bits of mantissa
                    np.testing.assert_allclose(result.weight("blk.0.ffn_gate.weight"), gate, rtol=0, atol=rtol * np.abs(gate).max())

    def test_nvfp4_which_cannot_stay_is_dequantized(self):
        # 6 blocks in a row, and an embedding
        down, down_expected = nvfp4_layer(DOWN, 64, 96)
        embed, embed_expected = nvfp4_layer("model.embed_tokens", 16, 64)
        self.write_config({**HPARAMS, "vocab_size": 16})
        self.save({**llama_tensors(), **down, **embed})
        for eager in (False, True):
            with self.subTest(eager=eager):
                result = self.convert(eager=eager)
                for name, expected in (("blk.0.ffn_down.weight", down_expected), ("token_embd.weight", embed_expected)):
                    self.assertEqual(result.types[name], BF16)
                    np.testing.assert_array_equal(result.weight(name), expected)

    def test_nvfp4_is_dequantized_for_a_class_with_its_own_row_order(self):
        tensors, expected = self.nvfp4_tensors()
        self.save(tensors)
        with patch.object(LlamaModel, "_repack_nvfp4", ModelBase._repack_nvfp4), \
                patch.object(LlamaModel, "_transform_fp8_scale", ModelBase._transform_fp8_scale):
            result = self.convert()
        self.assertEqual(result.types["blk.0.attn_q.weight"], BF16)
        q = expected["blk.0.attn_q.weight"]
        np.testing.assert_array_equal(result.weight("blk.0.attn_q.weight"), q.reshape(4, 2, 8, 64).swapaxes(1, 2).reshape(64, 64))

    def test_nvfp4_scale_tiles(self):
        tensors, expected = nvfp4_layer("a", 272, 192)
        weight = comfy.dequant_nvfp4(tensors["a.weight"], tensors["a.weight_scale"], tensors["a.weight_scale_2"], comfy.nvfp4_values())
        np.testing.assert_array_equal(weight.numpy(), expected)

    @patch.object(LlamaModel, "set_vocab", lambda self: None)
    def test_nvfp4_file_type(self):
        tensors, _ = self.nvfp4_tensors()
        fp8 = {name: t for p in "kvo" for name, t in fp8_layer(f"model.layers.0.self_attn.{p}_proj", fp8_weight(64, 64), 0.25).items()}
        for extra, ftype in (({}, FileType.MOSTLY_NVFP4), (fp8, FileType.MOSTLY_F8_E4M3)):
            with self.subTest(ftype=ftype):
                self.save({**tensors, **extra})
                model = self.convert().model
                model.prepare_metadata(vocab_only=False)
                self.assertEqual(model.ftype, ftype)
                # like ComfyUI, no 4-bit activations
                self.assertEqual(model._prec_a4, {"blk.0.attn_q.weight": False, "blk.0.ffn_gate.weight": False})

    def test_nvfp4_errors(self):
        tensors, _ = self.nvfp4_tensors()
        for message, change in (
            ("has no weight_scale$", {GATE + ".weight_scale": None}),
            ("has no weight_scale_2$", {GATE + ".weight_scale_2": None}),
            (r"block scale dtype torch.float8_e4m3fn, shape \[96, 4\]", {GATE + ".weight_scale": torch.zeros(96, 4).to(torch.float8_e4m3fn)}),
            (r"scale shape \[96\]", {GATE + ".weight_scale_2": torch.ones(96)}),
            (r"block scale dtype torch.float32", {GATE + ".weight_scale": torch.ones(128, 4)}),
            (r"dtype torch.bfloat16, shape \[96, 64\]", {GATE + ".weight": torch.zeros(96, 64, dtype=torch.bfloat16)}),
            (r"shape \[96, 36\]", {GATE + ".weight": torch.zeros(96, 36, dtype=torch.uint8)}),
        ):
            with self.subTest(message):
                self.save({name: t for name, t in {**tensors, **change}.items() if t is not None})
                with self.assertRaisesRegex(ValueError, f"ComfyUI nvfp4 weight '{GATE}.weight' .*{message}"):
                    self.convert()

    def test_qwen3_fp8(self):
        qk = {f"model.layers.0.self_attn.{p}_norm.weight": torch.ones(16, dtype=torch.bfloat16) for p in "qk"}
        self.write_config({**HPARAMS, "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "head_dim": 16})
        self.save({**self.fp8_tensors(), **qk})
        self.assertEqual(self.convert(model_class=Qwen3Model).types["blk.0.ffn_down.weight"], F8)


@patch.object(LlamaModel, "set_vocab", lambda self: None)
class TestCommandLine(TempDirTest):
    def run_main(self, *args):
        with patch.object(sys, "argv", ["convert_hf_to_gguf.py", *map(str, args)]), patch.object(LlamaModel, "weights_file", None):
            convert_hf_to_gguf.main()

    def check_exit(self, message, *args):
        with self.assertLogs("hf-to-gguf", "ERROR") as log, self.assertRaises(SystemExit):
            self.run_main(*args)
        self.assertIn(message, log.output[0])

    def test_convert(self):
        self.save({**llama_tensors(), "visual.a.weight": torch.zeros(4, 4)})
        with self.assertLogs("hf-to-gguf", "INFO") as log:
            self.run_main(self.file, "--base-model", self.base)
        output = "\n".join(log.output)
        self.assertIn(f"family=unknown, quant=none, base={self.base}, outtype=auto", output)
        self.assertIn("The vision tensors of this file are not converted", output)
        reader = gguf.GGUFReader(self.path / "encoder-bf16.gguf")
        name = reader.get_field("general.name")
        assert name is not None
        self.assertEqual(name.contents(), "encoder")
        self.assertIn("blk.0.ffn_down.weight", {t.name for t in reader.tensors})
        del reader
        self.assertEqual(sorted(p.name for p in self.base.iterdir()), ["config.json"])

    def test_errors(self):
        self.save(llama_tensors())
        self.check_exit("cannot be used with --remote", self.file, "--remote")
        self.check_exit("cannot be used with --remote, --mmproj", self.file, "--mmproj")
        self.check_exit("--base-model is only for a single .safetensors file", self.base, "--base-model", self.base)
        self.check_exit("Could not identify the text encoder", self.file)

        self.check_exit("was not found", self.path / "missing.safetensors", "--base-model", self.base)
        bad = self.path / "bad.safetensors"
        entry = {"dtype": "U8", "shape": [1], "data_offsets": [-90, -89]}
        for header in ([], {"a.weight": {"dtype": "BF16"}}, {"a.comfy_quant": entry}):
            with self.subTest(header=header):
                data = json.dumps(header).encode("utf-8")
                bad.write_bytes(len(data).to_bytes(8, "little") + data)
                self.check_exit("invalid safetensors header", bad, "--base-model", self.base)

    def test_braces_in_file_name(self):
        self.save(llama_tensors())
        file = self.file.rename(self.path / "enc{v2}.safetensors")
        self.run_main(file, "--base-model", self.base)
        self.assertTrue((self.path / "enc{v2}-bf16.gguf").is_file())

    def test_class_which_reads_other_files(self):
        self.save(llama_tensors())
        with patch.object(LlamaModel, "index_tensors", lambda self, remote_hf_model_id=None: ModelBase.index_local_tensors(self, "model")):
            self.check_exit("LlamaForCausalLM cannot be converted from a single file", self.file, "--base-model", self.base)


if __name__ == "__main__":
    unittest.main()
