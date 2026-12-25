"""Convert a single ComfyUI text encoder .safetensors file.

The file has no config or tokenizer, so these come from the base Hugging Face model.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from torch import Tensor

    from .base import ModelBase

logger = logging.getLogger("hf-to-gguf")

# entries that are not model weights
NOT_WEIGHTS = ("spiece_model", "tekken_model", "tokenizer_json", "scaled_fp8")
QUANT_FORMATS = ("int8_tensorwise", "float8_e4m3fn")
VISION_PREFIXES = ("visual.", "model.visual.", "vision_model.", "vision_tower.", "multi_modal_projector.")
DIFFUSION_MARKERS = ("model.diffusion_model.", "double_blocks.", "single_blocks.", "joint_blocks.", "transformer_blocks.", "noise_refiner.")
BUNDLED_ENCODER_PREFIXES = ("text_encoders.", "cond_stage_model.", "conditioner.embedders.")


@dataclass
class TextEncoder:
    layers: int
    hidden: int
    vocab: int
    family: str | None
    repo: str | None
    quant: list[str]
    has_vision: bool
    has_output: bool


@dataclass
class Prepared:
    weights_file: Path
    dir_model: Path
    hparams: dict[str, Any]
    encoder: TextEncoder
    base: str


def read_header(path: Path) -> tuple[dict[str, Any], dict[str, str], int]:
    with open(path, "rb") as f:
        length = int.from_bytes(f.read(8), byteorder="little")
        if length <= 0 or length > path.stat().st_size - 8:
            raise ValueError(f"{path.name} is not a complete safetensors file")
        header = json.loads(f.read(length).decode("utf-8"))
    metadata = header.pop("__metadata__", None) or {}
    return header, metadata, 8 + length


def tensor_name(name: str) -> str | None:
    if name in NOT_WEIGHTS:
        return None
    # names of the old ComfyUI scaled FP8 layout
    for old, new in ((".scale_weight", ".weight_scale"), (".scale_input", ".input_scale")):
        if name.endswith(old):
            return name.removesuffix(old) + new
    return name


# FP8 weights without any scale or config
def plain_fp8_layers(header: dict[str, Any]) -> list[str]:
    layers = [name.removesuffix(".weight") for name, info in header.items() if name.endswith(".weight") and info["dtype"] == "F8_E4M3"]
    return [layer for layer in layers if not any(layer + suffix in header for suffix in (".weight_scale", ".scale_weight", ".comfy_quant"))]


# per-layer quant configs which are not stored as ".comfy_quant" tensors
def extra_quant_configs(header: dict[str, Any], metadata: dict[str, str]) -> dict[str, bytes]:
    if "_quantization_metadata" in metadata:
        layers = json.loads(metadata["_quantization_metadata"]).get("layers", {})
    else:
        layers = {name.removesuffix(".scale_weight"): {"format": "float8_e4m3fn"} for name in header if name.endswith(".scale_weight")}
    for name in plain_fp8_layers(header):
        layers.setdefault(name, {"format": "float8_e4m3fn"})
    return {name + ".comfy_quant": json.dumps(config).encode("utf-8") for name, config in layers.items() if name + ".comfy_quant" not in header}


def _quant_formats(path: Path, header: dict[str, Any], metadata: dict[str, str], data_start: int) -> list[str]:
    configs = extra_quant_configs(header, metadata)
    with open(path, "rb") as f:
        for name, info in header.items():
            if name.endswith(".comfy_quant"):
                begin, end = info["data_offsets"]
                f.seek(data_start + begin)
                configs[name] = f.read(end - begin)

    formats: dict[str, str] = {}
    for name, config in configs.items():
        # vision layers are not converted
        if not name.startswith(VISION_PREFIXES):
            formats.setdefault(str(json.loads(config).get("format")), name.removesuffix(".comfy_quant"))
    for fmt, layer in formats.items():
        if fmt not in QUANT_FORMATS:
            raise ValueError(f"{path.name}: ComfyUI quant format {fmt!r} (layer {layer!r}) is not supported yet. "
                             "Use the bf16 file, or a file which has only fp8 or int8 layers.")
    return sorted(formats)


def _reject_other_kinds(file_name: str, names: list[str]):
    def refuse(kind: str, why: str = ""):
        raise ValueError(f"{file_name} is {kind}, not a text encoder.{why}")

    if any(n.startswith(DIFFUSION_MARKERS) for n in names):
        if any(n.startswith(BUNDLED_ENCODER_PREFIXES) for n in names):
            raise ValueError(f"{file_name} contains a diffusion model and text encoders; extract or download the separate text encoder file.")
        refuse("a diffusion model", " llama.cpp cannot run diffusion models.")
    if any("lora_" in n or ".lora." in n for n in names):
        refuse("a LoRA", " Use a text encoder file, or convert_lora_to_gguf.py for a PEFT adapter.")
    if any(n.startswith(("first_stage_model.", "decoder.conv_in.", "decoder.conv1.")) for n in names):
        refuse("a VAE", " llama.cpp cannot run a VAE.")
    if any(n.startswith("text_model.encoder.") for n in names):
        refuse("a CLIP-L or CLIP-G encoder", " llama.cpp cannot run these encoders.")


def _detect_family(shapes: dict[str, list[int]], layers: int, hidden: int) -> tuple[str | None, str | None]:
    first = "model.layers.0."
    has_qk_norm = first + "self_attn.q_norm.weight" in shapes
    has_vision = any(n.startswith(VISION_PREFIXES) for n in shapes)

    if first + "post_feedforward_layernorm.weight" in shapes:
        # Gemma 4 has no v_proj in some layers
        if has_qk_norm and "model.layers.5.self_attn.v_proj.weight" in shapes:
            size = {(34, 2560): "4b", (48, 3840): "12b"}.get((layers, hidden))
            if size:
                return f"Gemma 3 {size.upper()}", f"google/gemma-3-{size}-it"
    elif has_qk_norm:
        size = {1024: "0.6B", 2560: "4B", 4096: "8B"}.get(hidden)
        if size and not has_vision and first + "mlp.down_proj.weight" in shapes:
            return f"Qwen3 {size}", f"Qwen/Qwen3-{size}"
    elif shapes.get(first + "self_attn.k_proj.bias") == [512] and hidden == 3584:
        # Qwen2-VL has the same text shapes, but its vision MLP has no gate_proj
        if "visual.blocks.0.mlp.gate_proj.weight" in shapes:
            return "Qwen2.5-VL 7B", "Qwen/Qwen2.5-VL-7B-Instruct"

    return None, None


def inspect(path: Path) -> TextEncoder:
    header, metadata, data_start = read_header(path)
    _reject_other_kinds(path.name, list(header))

    shapes = {name.replace("language_model.", ""): info["shape"] for name, info in header.items()}
    layers = len({m.group(1) for name in shapes if (m := re.match(r"model\.layers\.(\d+)\.", name))})
    vocab, hidden = shapes.get("model.embed_tokens.weight", (0, 0))
    family, repo = _detect_family(shapes, layers, hidden)

    return TextEncoder(layers=layers, hidden=hidden, vocab=vocab, family=family, repo=repo,
                       quant=_quant_formats(path, header, metadata, data_start),
                       has_vision=any(n.startswith(VISION_PREFIXES) for n in shapes),
                       has_output=any(n.endswith("lm_head.weight") for n in shapes))


def _fetch(base: str, allow_patterns: list[str]) -> Path:
    if Path(base).is_dir():
        logger.info(f"Using config and tokenizer from the local folder {base}")
        return Path(base)

    logger.info(f"Using config and tokenizer from the Hugging Face repository {base} (weight files are not downloaded)")
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id=base, allow_patterns=allow_patterns))
    except Exception as e:
        raise ValueError(f"Could not get config and tokenizer from {base}: {e}\n"
                         "Accept the licence and set HF_TOKEN, or pass --base-model <local folder>.") from e


def check_config(encoder: TextEncoder, hparams: dict[str, Any], base: str):
    config = {**hparams, **(hparams.get("text_config") or {})}
    pairs = [("hidden", "hidden_size", encoder.hidden), ("layers", "num_hidden_layers", encoder.layers), ("vocab", "vocab_size", encoder.vocab)]
    wrong = [(label, config[key], value) for label, key, value in pairs if key in config and config[key] != value]
    if wrong:
        expected = ", ".join(f"{label}={want}" for label, want, _ in wrong)
        found = ", ".join(f"{label}={got}" for label, _, got in wrong)
        raise ValueError(f"{base} expects {expected}; the file has {found}.")


def prepare(path: Path, base_model: str | None, allow_patterns: list[str]) -> Prepared:
    from .base import ModelBase

    try:
        encoder = inspect(path)
    except (KeyError, TypeError, AttributeError, IndexError, OSError) as e:
        raise ValueError(f"{path.name} has an invalid safetensors header: {e!r}") from e
    base = base_model or encoder.repo
    if base is None:
        raise ValueError(f"Could not identify the text encoder {path.name} (layers={encoder.layers}, hidden={encoder.hidden}, vocab={encoder.vocab}). "
                         "Pass --base-model <HF repo or folder with config.json and tokenizer>.")

    dir_model = _fetch(base, allow_patterns)
    try:
        hparams = ModelBase.load_hparams(dir_model, is_mistral_format=False)
    except OSError as e:
        raise ValueError(f"Could not read config.json of {base}: {e}") from e

    # the weights come from the ComfyUI file, so the quantization of the base model does not apply
    hparams.pop("quantization_config", None)
    if isinstance(hparams.get("text_config"), dict):
        hparams["text_config"].pop("quantization_config", None)
    check_config(encoder, hparams, base)

    tied = {**hparams, **(hparams.get("text_config") or {})}.get("tie_word_embeddings", True)
    if not encoder.has_output and not tied:
        logger.warning(f"{path.name} has no lm_head: the GGUF is only good for embeddings, not for text generation")

    return Prepared(weights_file=path.absolute(), dir_model=dir_model, hparams=hparams, encoder=encoder, base=base)


def index_weights(model: ModelBase) -> dict[str, Callable[[], Tensor]]:
    import torch

    from .base import LazyTorchTensor, gguf

    path = model.weights_file
    assert path is not None
    model.weights_file_indexed = True
    header, metadata, _ = read_header(path)
    sources: dict[str, Callable[[], Tensor]] = {}

    logger.info(f"gguf: indexing model file '{path.name}'")
    with gguf.utility.SafetensorsLocal(path) as part:
        for name, data in part.items():
            new_name = tensor_name(name)
            if new_name is None:
                continue
            if model.lazy:
                sources[new_name] = lambda data=data: LazyTorchTensor.from_local_tensor(data)
            else:
                dtype = LazyTorchTensor._dtype_str_map[data.dtype]
                sources[new_name] = lambda data=data, dtype=dtype: torch.from_numpy(data.mmap_bytes()).view(dtype).reshape(data.shape)

    extra = {name: torch.tensor(list(config), dtype=torch.uint8) for name, config in extra_quant_configs(header, metadata).items()}
    extra.update({name + ".weight_scale": torch.tensor(1.0) for name in plain_fp8_layers(header)})
    for name, tensor in extra.items():
        sources[name] = lambda t=tensor: LazyTorchTensor.from_eager(t) if model.lazy else t

    tensors: dict[str, Callable[[], Tensor]] = {}
    for name, data_gen in sources.items():
        titem = model._filter_source_tensor(name, data_gen)
        model._source_tensor_names[name] = titem[0] if titem else None
        if titem:
            tensors[titem[0]] = titem[1]
    return tensors
