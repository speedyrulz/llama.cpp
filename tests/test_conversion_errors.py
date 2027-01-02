"""Test the errors of the conversion of broken checkpoints with small synthetic weights; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_errors.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import save_file

import convert_hf_to_gguf
from conversion.base import gguf
from conversion.dory2 import Dory2Model
from conversion.llama import LlamaModel

HPARAMS = {
    "model_type": "llama",
    "architectures": ["LlamaForCausalLM"],
    "num_hidden_layers": 1,
    "hidden_size": 4,
    "num_attention_heads": 1,
    "num_key_value_heads": 1,
}
NAMES = ["model.embed_tokens.weight", "model.norm.weight"]


class TestConversionErrors(unittest.TestCase):
    def make(self, path: Path, shards: list[list[str]], index: bool = True) -> LlamaModel:
        (path / "config.json").write_text(json.dumps(HPARAMS))
        weight_map = {}
        for i, names in enumerate(shards):
            file = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
            if names:
                save_file({n: torch.ones(4) for n in names}, str(path / file))
            weight_map.update({n: file for n in names})
        if index:
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        return LlamaModel(path, gguf.LlamaFileType.ALL_F32, path / "out.gguf", hparams=HPARAMS)

    def test_missing_shard_is_reported_by_name(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(HPARAMS))
            save_file({NAMES[0]: torch.ones(4)}, str(path / "model-00001-of-00002.safetensors"))
            weight_map = {NAMES[0]: "model-00001-of-00002.safetensors", NAMES[1]: "model-00002-of-00002.safetensors"}
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
            with self.assertRaises(ValueError) as cm:
                LlamaModel(path, gguf.LlamaFileType.ALL_F32, path / "out.gguf", hparams=HPARAMS)
            traceback.clear_frames(cm.exception.__traceback__)
            self.assertIn("Missing or incomplete model files", str(cm.exception))
            self.assertIn("model-00002-of-00002.safetensors", str(cm.exception))

    def test_vocab_only_without_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(HPARAMS))
            (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {NAMES[0]: "model-00001-of-00002.safetensors"}}))
            with patch("sys.argv", ["convert_hf_to_gguf.py", "--vocab-only", "--outfile", str(path / "out.gguf"), str(path)]), \
                    patch.object(LlamaModel, "weights_optional", False), patch.object(LlamaModel, "set_vocab", autospec=True) as set_vocab:
                convert_hf_to_gguf.main()
            set_vocab.assert_called_once()
            self.assertTrue((path / "out.gguf").is_file())

    def test_quantized_dory2_is_reported(self):
        hparams = {**HPARAMS, "architectures": ["Dory2ForCausalLM"], "per_tensor_quantization": {"version": 1}}
        name = "model.layers.0.mixer.down_proj.weight"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(hparams))
            save_file({name: torch.ones(4, 32).to(torch.float8_e4m3fn), name + "_scale": torch.full((4, 1), 127, dtype=torch.uint8)}, str(path / "model.safetensors"))
            model = Dory2Model(path, gguf.LlamaFileType.GUESSED, path / "out.gguf", hparams=hparams)
            with self.assertRaisesRegex(ValueError, "Dory 2.0 checkpoint is not supported.*-BF16") as cm:
                model.prepare_tensors()
            traceback.clear_frames(cm.exception.__traceback__)
            del model

    def test_all_shards_present(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.make(Path(directory), [[NAMES[0]], [NAMES[1]]])
            self.assertEqual(set(model.model_tensors), set(NAMES))
            del model

    def test_no_weights_is_an_error_when_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text(json.dumps(HPARAMS))
            model = LlamaModel(path, gguf.LlamaFileType.ALL_F32, path / "out.gguf", hparams=HPARAMS)
            self.assertEqual(model.model_tensors, {})
            with self.assertRaisesRegex(ValueError, "no model weights found"):
                model.write()
            self.assertFalse((path / "out.gguf").exists())

    def test_weights_pass_the_check(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.make(Path(directory), [NAMES], index=False)
            model.prepare_tensors()
            self.assertTrue(any(model.gguf_writer.tensors))
            del model


if __name__ == "__main__":
    unittest.main()
