# Obtaining and quantizing models

The [Hugging Face](https://huggingface.co) platform hosts [thousands of models](https://huggingface.co/models?library=gguf&sort=trending) compatible with `llama.cpp`:

- [Trending](https://huggingface.co/models?library=gguf&sort=trending)

You can use any `llama.cpp`-compatible model from [Hugging Face](https://huggingface.co/) using this CLI argument: `-hf <user>/<model>[:quant]`. For example:

```sh
llama cli -hf ggml-org/gemma-3-1b-it-GGUF
```

For NVIDIA-Nemotron-Labs-Dory2.0-4B, use `-hf nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`.

You can use the same CLI invocation to download from other sites, by pointing the `MODEL_ENDPOINT` environment variable to an endpoint compatible with the Hugging Face API.
`llama.cpp` can also run models you have downloaded locally to your filesystem.

After downloading a model, use the CLI tools to run it locally - see below.

`llama.cpp` requires the model to be stored in the [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) file format. Models in other data formats can be converted to GGUF using the `convert_*.py` Python scripts in this repo.
To learn more about model quantization, [read this documentation](../tools/quantize/README.md)

The Hugging Face platform provides a variety of online tools for converting, quantizing and hosting models with `llama.cpp`:

- Use the [GGUF-my-repo space](https://huggingface.co/spaces/ggml-org/gguf-my-repo) to convert to GGUF format and quantize model weights to smaller sizes
- Use the [GGUF-my-LoRA space](https://huggingface.co/spaces/ggml-org/gguf-my-lora) to convert LoRA adapters to GGUF format (more info: https://github.com/ggml-org/llama.cpp/discussions/10123)
- Use the [GGUF-editor space](https://huggingface.co/spaces/CISCai/gguf-editor) to edit GGUF meta data in the browser (more info: https://github.com/ggml-org/llama.cpp/discussions/9268)
- Use the [Inference Endpoints](https://ui.endpoints.huggingface.co/) to directly host `llama.cpp` in the cloud (more info: https://github.com/ggml-org/llama.cpp/discussions/9669)

## Exporting per-layer embeddings separately

For models with a per-layer embedding (PLE) table, export the backbone and table from the same checkpoint:

```sh
python3 convert_hf_to_gguf.py /path/to/model --no-ple --outfile model-no-ple.gguf
python3 convert_hf_to_gguf.py /path/to/model --ple-only --outfile model-ple.gguf
llama-cli -m model-no-ple.gguf --shard model-ple.gguf
```

`--no-ple` excludes only `per_layer_token_embd.weight` and keeps the PLE metadata and projection weights. `--ple-only` exports only that table, without a tokenizer. Each export supports `--outtype`, so the table and backbone can use different precisions. Default output names start with `no-ple-` and `ple-` respectively.

These modes are mutually exclusive and require a model with a PLE table, such as Qwen3.8 Flash Next or Gemma 4. They cannot be combined with vocabulary, multimodal projector, MTP-only, or DSpark-only export. `--no-ple` can be combined with `--no-mtp`.

`--ple` is an alias for `--shard`. Extra shards can be comma separated or supplied with repeated options, for example `-m backbone.gguf --shard /fast/ple.gguf,/other/token-embd.gguf`. Paths may be on different drives. Tensor names must be unique across all files, except for the PLE case below.

A numbered backbone is auto-discovered and checked as usual; explicitly supplied paths outside that numbered set are appended as extra shards. Their split numbering is ignored, and the loader uses the actual combined tensor count. Paths already in the discovered set are loaded once. If the main filename does not follow the numbered naming scheme, an explicit backbone list must still match its declared split count and order.

If an extra shard holds only `per_layer_token_embd.weight`, it replaces the PLE table of the model. If the model already has the table, the extra shard overrides it. A backbone split that holds only that tensor is skipped, and it can be absent from disk. This lets one PLE file be shared across quants and releases, for example `-m model-Q4_K_M-00001-of-00003.gguf --shard /fast/ple-Q8_0.gguf`.

## Converting ComfyUI INT8 and FP8 checkpoints

`convert_hf_to_gguf.py` reads safetensors checkpoints whose weights are quantized by FP8, or by the INT8 or NVFP4 format of ComfyUI. The default `--outtype auto` keeps the quantized values where it can. Install the packages first:

```sh
python3 -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
python3 convert_hf_to_gguf.py /path/to/model --outfile model.gguf
```

### Single ComfyUI text encoder file

A ComfyUI text encoder is one `.safetensors` file without config or tokenizer. Give the file in place of a model folder:

```sh
python3 convert_hf_to_gguf.py qwen_3_4b.safetensors
```

The converter identifies the text encoder from its tensor names and shapes. Then it downloads the config and tokenizer files (not the weights) of the base model from Hugging Face, and checks them against the file. The log shows the repository before the download. The output is `<file name>-{ftype}.gguf` next to the input file, and the default model name is the file name.

| Text encoder | Base repository |
| --- | --- |
| Qwen3 0.6B, 4B, 8B | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` |
| Qwen2.5-VL 7B | `Qwen/Qwen2.5-VL-7B-Instruct` |
| Gemma 3 4B, 12B | `google/gemma-3-4b-it`, `google/gemma-3-12b-it` (gated: accept the licence and set `HF_TOKEN`) |

Use `--base-model <folder or repository>` to work offline, to use the config and tokenizer of another model, or for a text encoder that is not in the table. Such a model must use the usual Hugging Face tensor names. A finetune with the same shapes as a model in the table gets the tokenizer of that model, so give its own with `--base-model` if it is different.

The file can have BF16, F16, FP8 E4M3, ComfyUI NVFP4 or ComfyUI INT8 weights, also mixed in one file (`fp8_mixed`, `fpmixed`). This includes FP8 weights without a scale and the older `scaled_fp8` layout. Only the text model is converted: vision tensors are skipped, and an embedded tokenizer (`spiece_model` and similar) is ignored.

Not supported:

- Diffusion models, VAE, LoRA, CLIP-L, CLIP-G, and checkpoints that contain a diffusion model and text encoders.
- Other quantization formats of ComfyUI, such as `mxfp8`, `float8_e5m2`, `convrot_w4a4` and `asym_w4a8_int8`. The conversion stops with an error before any download. Use the BF16 file in that case.
- Pruned text encoders, such as the Mistral 3 Small encoder of FLUX.2.
- Models in more than one file, and `--mmproj`.

### Quantized weights

With `--outtype auto`, INT8 weights become Q8_0, FP8 weights `F8_E4M3` and NVFP4 weights `NVFP4`, with the same values where the layout allows it. Other weights are dequantized, or rounded again.

<details>
<summary>How INT8, FP8 and NVFP4 weights are stored</summary>

ComfyUI INT8 (`int8_tensorwise`):

- Each quantized layer has an int8 `.weight`, a `.weight_scale` (one scale per tensor or per row) and a `.comfy_quant` tensor with a JSON config. Other formats of `.comfy_quant` stop the conversion with an error.
- With `--outtype auto` or `--outtype q8_0`, the weights are stored as Q8_0 without a second rounding (the int8 values are kept), if the row size is a multiple of 32. With another `--outtype`, they are dequantized to that type.
- ConvRot checkpoints (`"convrot": true` in the config) store `W @ H`, where `H` is a block-diagonal Hadamard matrix with a block size that is a power of 4 (default 256). The converter keeps the int8 values of the weights that share one block size (the one with the most weights) and writes them as a Hadamard fold in the `prism.hadamard` metadata, which `llama.cpp` applies when it loads the model. This works for the Llama, Qwen3, Qwen3 MoE, Qwen3.5, Qwen3.5 MoE, Qwen3-Next and LFM3 architectures, and `-sm tensor` is not supported for such a model. The converter logs how many weights keep the rotation. All other ConvRot weights lose the rotation and are rounded again.

FP8:

- ComfyUI FP8 E4M3 layers (a `.comfy_quant` config, the `_quantization_metadata` header entry of a single file, or the older `.scale_weight` of a single file) follow the same rules.
- With `--outtype auto`, FP8 E4M3 weights with a per-tensor or per-output-channel scale are stored as `F8_E4M3` with their scales.
- `--fp8-as-q8` dequantizes the FP8 weights and stores them as Q8_0 instead of BF16 or F16. Block and group scale layouts stop the conversion with an error that suggests `--fp8-as-q8`.
- With another `--outtype`, the weights are dequantized to that type.

ComfyUI NVFP4 (`nvfp4`):

- Each quantized layer has a packed 4-bit `.weight`, a `.weight_scale` (one FP8 scale per 16 values), a `.weight_scale_2` (one scale per tensor) and a `.comfy_quant` config.
- With `--outtype auto`, attention and feed-forward weights are stored as `NVFP4` with the same values, if the row size is a multiple of 64. They are marked to use 8-bit activations, because ComfyUI does not use 4-bit activations for text encoders. Other weights are dequantized to BF16 or F16.
- With another `--outtype`, the weights are dequantized to that type. With `--fp8-as-q8`, they are dequantized and stored as Q8_0.

</details>

<details>
<summary>Tests</summary>

The tests use small synthetic weights:

```sh
python3 -m unittest discover -s tests -p 'test_conversion_comfy_int8.py' -v
python3 -m unittest discover -s tests -p 'test_conversion_fp8.py' -v
python3 -m unittest discover -s tests -p 'test_conversion_comfy_file.py' -v
```

</details>
