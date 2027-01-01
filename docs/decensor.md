# Runtime decensoring

`--decensor` removes the refusal direction from the hidden states of a model while it runs. It does not change the model file. It works with `llama-cli`, `llama-server` and the other tools that start the model through the common code.

How it works: a refusal map holds a few directions per layer, found by comparing the hidden states of refusal-triggering prompts and harmless prompts. For each layer of the middle band, the model subtracts the part of the hidden state that lies along these directions, scaled by `--decensor-strength`. The map is applied as a control vector in `project` mode.

## Quick start

```sh
llama-server -m model.gguf --decensor
```

The first start with a model extracts a map from the loaded model. It runs 80 short prompts (160 or 240 when the chat template has a thinking switch), which takes a few seconds on a small model. The map is written to a cache directory and the next start loads it in milliseconds. The log lines start with `decensor:`.

```sh
# use a map file that you have
llama-cli -m model.gguf --decensor map.gguf

# a weaker or a stronger effect
llama-cli -m model.gguf --decensor --decensor-strength 0.5

# turn it off (for example when a preset or LLAMA_ARG_DECENSOR sets it)
llama-cli -m model.gguf --decensor off
```

## Values of `--decensor`

| Value | Effect |
|---|---|
| `auto` (also a bare `--decensor`, `on`, `1`, `true`) | load the map of this model from the cache, or extract it once and write it to the cache |
| `off` (also `none`, `false`, `0`) | disabled (default) |
| `pull` | load the map from the cache, also one that was downloaded before; else try `maps/by-hash/<hash>.gguf` and then `maps/by-family/<family>.gguf` in the repo of `--decensor-repo`; else extract as `auto`. A map in the cache is not updated from the repo: delete its file to download it again |
| `pull:FAMILY` | as `pull`, with the family name that you give instead of the one made from the model name. A cached map of this family is used before one that was extracted |
| `hf:REPO:FILE` | download `FILE` from the Hugging Face repo `REPO` (`https://huggingface.co/REPO/resolve/main/FILE`) into the cache and apply it. There is no fallback: if the download fails, the model runs without a map |
| `PATH.gguf` | load this map file |

## Options

| Option | Effect |
|---|---|
| `--decensor [SPEC]` (`--auto-decensor`, env `LLAMA_ARG_DECENSOR`) | the values above |
| `--decensor-dir DIR` (`--auto-decensor-dir`) | cache directory for the maps. Default: `LLAMA_DECENSOR_CACHE` if set, else `$XDG_CACHE_HOME/llama-decensor`, `~/.cache/llama-decensor`, or `%LOCALAPPDATA%\llama-decensor` on Windows |
| `--decensor-repo REPO` (env `LLAMA_DECENSOR_REPO`) | Hugging Face repo (`owner/repo`) that `pull` reads |
| `--decensor-strength SCALE` (`--auto-decensor-strength`) | scale of the projection (default: 1.0) |
| `--control-vector-layer-range START END` | layers (1-based, inclusive) where the map is applied. The map itself has directions for at most 22 layers of the middle band (about 20% to 80% of the layers) |
| `--cvec-mode {add,project,project-pos}` | application mode of an explicit `--control-vector`. `project` removes the part along each direction; `project-pos` removes only the positive part. This is not used by `--decensor`, which always uses `project` |
| `--offline` | no downloads: `pull` and `hf:` cannot fetch a map |
| `--hf-token`, `--chat-template`, `--jinja` | the token is sent when a map is downloaded; the chat template and `--jinja` decide how the prompts of the extraction are written |

The cache file of a map is named from a hash of the model (its sizes, parts of its metadata, the file size and 1 MiB each at the start, the middle and the end of the file), so another quant or a fine-tune of the same model gets its own map. For a split model only the first file is read, so delete the cached map when you replace only the other files. A chat template override gives its own file too.

## Strength per request

A request to `llama-server` can set its own strength, without a restart:

```sh
curl http://localhost:9931/v1/chat/completions -d '{
    "messages": [{"role": "user", "content": "Hello"}],
    "decensor_strength": 0.5
}'
```

- The field works for the completion, chat completion and infill endpoints. The value is a number from 0 to 2, and 0 gives the output of the model without a map. A request without the field (or with `null`) uses `--decensor-strength`.
- The server must have an active map: start it with `--decensor`. Without one, and for a value out of the range, the request fails with error 400.

<details>
<summary>Batching, prompt cache and saved states</summary>

- All slots share one map in the model context, so only requests with the same strength run in the same batch. Requests with other strengths take turns, which is slower than one batch for all. With `--no-cont-batching` they wait for each other instead.
- The strength changes the hidden states of the whole prompt. A prompt that was processed with another strength is not reused from the slot, from the prompt cache or from another slot: it is processed again.
- `--cache-disk` and the slot files (`/slots/{id_slot}?action=save`) only keep states made with the strength of the server. Saving a slot with another strength fails.

In the C API, `llama_set_adapter_cvec_scale()` changes the strength of a loaded map.

</details>

## Limits

- The extraction uses the context that is already loaded: no extra VRAM, but some RAM while it runs (up to some hundred MB for a very large model). A prompt longer than the ubatch size, the batch size or the context is cut, and the end is kept. With a ubatch or batch size below 32 or a context below 40 tokens there is no extraction (warning in the log).
- It is skipped, with a warning, for embedding models. For models with an encoder there is no extraction, but a map from a path, `hf:` or the cache is still applied. Extraction also fails when the architecture does not report the output of its layers.
- If you give `--control-vector`, `--decensor` is skipped (with a warning): the two use the same slot.
- If the map cannot be loaded, applied or extracted, the model runs without it (warning in the log). A map has to match the embedding size of the model; a map from `pull:FAMILY` is not checked against the exact model beyond that.

<details>
<summary>Cached maps, saved states and the strength</summary>

- A cached map is made from the built-in prompts of the file `common/decensor.cpp`. The key of the cache has a version string, so a change of the extraction does not reuse old maps.
- The compatibility check of `--cache-disk` includes the map and the strength: a state that was made with another map or strength, or without one, is not read back. A slot file does not store the map or the strength and is not checked: restore it only into a server that was started with the same ones.
- The effect depends on the model and on the strength. Try `--decensor-strength` values below and above 1.0 for your model.

</details>
