# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

```bash
# pick the cache size and the other arguments from the free memory
llama-server -m model.gguf --moe-cache-fit

# or set them: all experts in host memory, 8 GiB of cache
llama-server -m model.gguf -cmoe -lm none --moe-cache-mib 8192
```

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs by `--moe-cache-split`, `--tensor-split`, or free memory (default: 0, disabled) |
| `--moe-cache-split N0,N1,...` | proportion of the cache allocated on each GPU, independent of `--tensor-split` (default: follow `--tensor-split` or free memory) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |
| `--moe-cache-file FNAME` | `llama-server` only: the cache starts with the experts of this file, see [Keeping the experts for the next start](#keeping-the-experts-for-the-next-start) (default: none, the cache starts with whole layers, front to back) |

<details>
<summary>Experts in a CPU buffer that is not host memory (applications that use the library)</summary>

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

</details>

<details>
<summary>How hits and misses run</summary>

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. This is not used with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

</details>

## Models larger than the RAM

When the unpinned mmap'd host experts are more than 1.2 times the available memory, the cache reads them from the disk with direct I/O instead of through mmap. This is automatic.

<details>
<summary>How the reads work</summary>

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

</details>

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Freeing the cache at runtime

With `--endpoint-moe-cache`, `POST /moe-cache` of `llama-server` frees the device memory of the cache and allocates it again, without reloading the model or losing the KV cache. See the [server README](../tools/server/README.md#post-moe-cache-release-restore-or-resize-the-moe-expert-cache-at-runtime). Applications that use the library call `llama_moe_cache_release()` and `llama_moe_cache_restore()`.

While the cache is released, the experts are read from host memory, as without `--moe-cache-mib`. The part of the cache in the compute buffer is not returned to the system. A restored cache uses it again, unless the context or a draft context that shares the compute buffer was created while the cache was released.

The action `resize` changes the size of the cache, for example to make room for another program without losing the whole cache. The cache is allocated again with the experts that it held, as far as they fit. A larger cache also loads the most used of the other experts, so the resize takes longer. If the new size does not work, the old one stays. The size is kept until the server stops or the model is unloaded. Applications that use the library call `llama_moe_cache_resize()` of `src/llama-ext.h`.

`GET /moe-cache?stats=1` returns the hit rate and how full the cache is. A good size is one after which a larger cache does not raise the hit rate much. The counters start at zero after a resize, so generate some text before you compare.

### The panel in the web UI

The web UI shows the state, the size, the used slots and the hit rate of the cache in the details of a model. There you can also resize the cache, restore a released one, and save its file. The panel shows only for a loaded model of a server with `--endpoint-moe-cache` and a cache.

- In router mode, right-click the model in the model selector and pick "Manage model".
- With a single model, click "MoE cache" next to the name of the model in the message box. On a phone, open `/#/models` of the server, for example `http://localhost:9931/#/models`, and tap the model.

The panel is only in a UI that is built from this repository. A default build downloads the UI of the upstream project, which does not have it. Building it needs Node.js with npm. The CI uses Node.js 24, and older versions can fail to install the packages:

```bash
cmake -B build -DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --config Release --target llama-server
```

With `-DLLAMA_USE_PREBUILT_UI=OFF` a failed UI build does not fall back to the download. An existing `ui/apps/chat/dist` is used as it is, so delete an old one first.

## Keeping the experts for the next start

A new cache holds whole layers, front to back (see `LLAMA_MOE_CACHE_WARMUP` below), not the experts that your requests use most: the first requests upload those. With `--moe-cache-file FNAME`, `llama-server` writes which experts the cache holds, and how often and how recently each expert was used, to a file, and the next start loads these experts before the first request. The file has no weights, it is a few hundred KiB at most.

- The file is written when the server stops or [sleeps](../tools/server/README.md#sleeping-on-idle), and by `POST /moe-cache` with the action `save` (needs `--endpoint-moe-cache`). A server that is killed does not write it, so an application that kills the server sends `save` first.
- The start reads the experts from the model files, so it takes longer: about the time to read the size of the cache from the disk, less if the files are in the page cache.
- A file of another model is not used, and neither is a damaged one. The cache then starts as without a file and the next write replaces the file. The model is told apart by its number of layers, experts and parameters and the size of its files.
- The cache can have another size or split than at the write. A smaller cache gets the experts that it would keep the longest, and a larger one also gets the most used of the other experts.
- Layers that the cache keeps in the compute buffer get their statistics only. Their experts are uploaded during generation, as after a restore.
- A server that stops or sleeps without having processed a request does not replace the file.
- Each model needs its own file. In router mode, set `moe-cache-file` in the preset of each model.

Applications that use the library set `llama_context_params::moe_cache_file` and call `llama_moe_cache_save_file()`.

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | the largest ubatch (up to 8192) whose larger compute buffers leave enough memory for the cache, see [details](#why-the-arguments-are-picked-this-way) |
| `--load-mode` | `none` (pinned host experts) when the host weights and 4 GiB more fit in the available RAM, `dio` when the RAM cannot also hold the file in the page cache, see [details](#why-the-arguments-are-picked-this-way) |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it; the log names the script below, which measures it, see [details](#why-the-arguments-are-picked-this-way) |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. With several devices the cache splits its size among them by `--moe-cache-split`, see the next row |
| `--moe-cache-split` | with more than one GPU: what each GPU has left by the same rule, and nothing for a GPU without experts in host memory. A split that is given is kept, and the cache is then as large as the GPU with the least room for its part allows |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the largest size in the table, with the lowest share within 5% of the fastest at that size.

The largest cache that fits is the expected best for speed, so keep the default when the device memory is only for this server. `--keep-within PCT` is for leaving device memory free for other programs: it trades a little predicted speed for free memory, and it does not make the server faster.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them. The runs do not read or write a `--moe-cache-file`.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--keep-within PCT`:** recommends the smallest size in the table whose predicted t/s is within `PCT` percent of the fastest, for example `--keep-within 5`. The table then has more sizes. The prediction is for generation only, so prompt processing can lose more. It uses the fixed prompt of the script, other prompts can route differently.
- **`--verify`, `--no-verify`:** `--verify` starts the server again at the recommended arguments without `LLAMA_MOE_CACHE_TRACE`, so the cache lookup is the one your server uses, and prints the measured t/s next to the predicted one. With a share above 0 it also runs share 0 and names the faster one. This takes one or two more server starts. It is on with `--keep-within` (`--no-verify` skips it), and off without it. It checks only the recommended size, not how much slower it is than the largest one.
- **`--markdown`:** prints Markdown tables to paste in a PR.

### Why the arguments are picked this way

<details>
<summary><code>--ubatch-size</code>, <code>--batch-size</code></summary>

A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context

</details>

<details>
<summary><code>--load-mode</code></summary>

`none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM (on Windows also in half of the RAM minus 4 GiB, divided among the GPUs): the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count

</details>

<details>
<summary><code>--moe-cache-cpu-share</code></summary>

Not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, not when the host experts do not fit in the available RAM, and not with pinned host experts and a cache on more than one GPU, where a share keeps all the GPUs from the lookup within the graph

</details>

## Benchmarking

`llama-bench` compares cache sizes and CPU shares, and reports the hit rate of the timed repetitions. Put the experts in host memory with `-ncmoe` or `-ot`, without them there is nothing to cache.

```bash
build/bin/llama-bench -m model.gguf -ncmoe 999 -p 0 -n 128 --moe-cache-mib 4096,8192 --moe-cache-cpu-share 0,0.5 --token-file text.txt
```

| Argument | Effect |
|---|---|
| `--moe-cache-mib <list>` | cache sizes to test, 0 is off |
| `--moe-cache-cpu-share <list>` | CPU shares to test, each in 0..1 |
| `--moe-cache-warmup <n>` | tokens generated one at a time before the repetitions of a test with a cache (default: 512), `--no-warmup` does not skip them |
| `--token-file <path>` | a text file whose tokens are the input, generation follows the text too; without it the tokens are random |

With one of these arguments:

- Use `--token-file` for results that compare to real use. Random tokens, and `LLAMA_MOE_RANDOM_ROUTING=1`, select experts that no text would select.
- With a large cache, 512 tokens can be too few: raise `--moe-cache-warmup` until the hit rate stops changing.
- A token file that is too short for the depth, the warmup and the repetitions is an error.
- Use `-lm none` when the host experts should be pinned.

<details>
<summary>What the numbers mean</summary>

- Each test starts with a new cache. The repetitions do not reset it, and each one reads new tokens: they measure the steady state. All tests get the same tokens at the same positions.
- The hit rate and the upload size cover the timed repetitions only. Ubatches of more than 32 tokens do not look up host experts, so they have no hit rate (`-` in Markdown, -1 in the other formats) and do not fill the cache.
- The counters do not include the experts that the cache copies for large ubatches. Where the cache also uses the compute buffer (see above), it can hold more than `--moe-cache-mib`.
- The output has the extra fields `moe_cache_mib`, `moe_cache_cpu_share`, `moe_warmup`, `token_source`, `moe_hit_rate` (percent) and `moe_upload_mib` (mean of a repetition). `-o sql` cannot add such results to a SQLite table that a run without these arguments created: use a new database.

</details>

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: do not fill the cache with whole layers, front to back, when the context is created or its cache is restored. The experts of a `--moe-cache-file` or of the released cache are loaded first, and only the groups of layers that got none of them are filled |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
