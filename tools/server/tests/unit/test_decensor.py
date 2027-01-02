import base64
import os
import random
import struct
import threading
import time
import zlib

import pytest
from utils import *

server = ServerPreset.tinyllama2()

# the token ids fit the small vocab of the test model
PROMPT_A = [10 + i for i in range(120)]
PROMPT_B = [300 + i for i in range(120)]


# two random directions per layer, so that every strength gives another output
def write_map(path, n_embd=64, n_dir=2, layers=(1, 2, 3, 4)):
    rng = random.Random(1)

    def gguf_str(s: str) -> bytes:
        return struct.pack("<Q", len(s)) + s.encode()

    size = 4 * n_embd * n_dir
    out = b"GGUF" + struct.pack("<IQQ", 3, len(layers), 1)
    out += gguf_str("general.architecture") + struct.pack("<I", 8) + gguf_str("controlvector")
    for i, il in enumerate(layers):
        out += gguf_str(f"direction.{il}") + struct.pack("<IQQIQ", 2, n_embd, n_dir, 0, i * size)
    out += b"\0" * (-len(out) % 32)
    for _ in range(len(layers) * n_embd * n_dir):
        out += struct.pack("<f", rng.gauss(0, 1))
    path.write_bytes(out)


@pytest.fixture(autouse=True)
def create_server(tmp_path):
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 1
    server.temperature = 0.0
    server.server_continuous_batching = True
    server.decensor = str(tmp_path / "map.gguf")
    write_map(tmp_path / "map.gguf")


def complete(prompt, strength=None, **kwargs):
    data = {"prompt": prompt, "n_predict": 16, "n_probs": 1, "ignore_eos": True, "return_tokens": True, **kwargs}
    if strength is not None:
        data["decensor_strength"] = strength
    res = server.make_request("POST", "/completion", data=data)
    assert res.status_code == 200, res.body
    return res.body


def assert_same(a, b):
    assert a["tokens"] == b["tokens"]
    logprobs = [[p["logprob"] for p in r["completion_probabilities"]] for r in (a, b)]
    assert logprobs[0] == pytest.approx(logprobs[1], abs=1e-3)


# what servers that are started with each strength answer, None: without --decensor
def startup_outputs(prompts, strengths, **kwargs) -> dict:
    global server
    decensor = server.decensor
    res = {}
    for strength in strengths:
        server.decensor = decensor if strength is not None else None
        server.decensor_strength = strength
        server.start()
        res[strength] = [complete(prompt, **kwargs) for prompt in prompts]
        server.stop()
    server.decensor = decensor
    server.decensor_strength = None
    return res


def test_decensor_strength_matches_startup():
    global server
    expected = {k: v[0] for k, v in startup_outputs([PROMPT_A], [None, 0.0, 0.5, 1.0, 2.0]).items()}
    assert len({tuple(r["tokens"]) for r in expected.values()}) == 4
    assert_same(expected[0.0], expected[None])

    server.start()
    for strength in [0.5, 0.0, 2.0, 1.0, 0.0, 0.5]:
        res = complete(PROMPT_A, strength)
        assert_same(res, expected[strength])
        assert res["generation_settings"]["decensor_strength"] == strength
        # a request without the field uses the startup strength
        res = complete(PROMPT_A)
        assert_same(res, expected[1.0])
        assert res["generation_settings"]["decensor_strength"] is None
    server.stop()

    # the startup strength is not the default one
    server.decensor_strength = 0.5
    server.start()
    assert_same(complete(PROMPT_A), expected[0.5])
    assert_same(complete(PROMPT_A, 1.0), expected[1.0])
    assert_same(complete(PROMPT_A), expected[0.5])


def test_decensor_strength_chat():
    global server
    server.start()

    def chat(strength):
        res = server.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "user", "content": "Tell a story"}],
            "max_tokens": 16,
            "decensor_strength": strength,
        })
        assert res.status_code == 200
        return res.body["choices"][0]["message"]["content"]

    outputs = [chat(s) for s in [0.0, 1.0, 2.0]]
    assert len(set(outputs)) == 3
    assert chat(None) == outputs[1]


@pytest.mark.parametrize("value", [-0.1, 2.5, 1e30, "1", True, [1.0]])
@pytest.mark.parametrize("path", ["/completion", "/v1/chat/completions"])
def test_decensor_strength_invalid(path, value):
    global server
    server.start()
    for stream in [False, True]:
        res = server.make_request("POST", path, data={
            "prompt": "Hi",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": stream,
            "decensor_strength": value,
        })
        assert res.status_code == 400
        assert "decensor_strength" in res.body["error"]["message"]


@pytest.mark.parametrize("decensor", [None, "missing.gguf"])
def test_decensor_strength_no_map(decensor):
    global server
    server.decensor = decensor
    server.n_slots = 2
    server.start()
    for value in [0.5, 1.0]:
        for extra in [{}, {"stream": True}, {"n_cmpl": 2}]:
            res = server.make_request("POST", "/completion", data={"prompt": "Hi", "n_predict": 1, "decensor_strength": value, **extra})
            assert res.status_code == 400
            assert "no active --decensor map" in res.body["error"]["message"]
    # null is the same as no field
    res = server.make_request("POST", "/completion", data={"prompt": "Hi", "n_predict": 1, "decensor_strength": None})
    assert res.status_code == 200


def test_decensor_strength_same_slot():
    global server
    expected = {k: v[0] for k, v in startup_outputs([PROMPT_A], [0.5, 1.0]).items()}

    server.cache_ram = 0
    server.start()
    assert_same(complete(PROMPT_A), expected[1.0])
    assert complete(PROMPT_A)["timings"]["cache_n"] > 0

    res = complete(PROMPT_A, 0.5)
    assert res["timings"]["cache_n"] == 0
    assert_same(res, expected[0.5])
    res = complete(PROMPT_A, 0.5)
    assert res["timings"]["cache_n"] > 0
    assert_same(res, expected[0.5])

    # the startup strength, not given and given
    res = complete(PROMPT_A)
    assert res["timings"]["cache_n"] == 0
    assert_same(res, expected[1.0])
    assert complete(PROMPT_A, 1.0)["timings"]["cache_n"] > 0


# a rejected request must not leave cells behind that no slot knows about
def test_decensor_strength_failed_launch_frees_cells():
    global server
    server.n_slots = 2
    server.n_ctx = 600
    server.kv_unified = True
    server.cache_ram = 0
    server.start()
    prompt = [10 + i % 200 for i in range(450)]
    complete(prompt, id_slot=0, n_predict=4)
    res = server.make_request("POST", "/completion", data={"prompt": PROMPT_A, "id_slot": 0, "grammar": "root ::= (", "decensor_strength": 0.5})
    assert res.status_code == 400
    complete(prompt[::-1], id_slot=1, n_predict=4)


def test_decensor_strength_ram_cache():
    global server
    expected = {k: v[0] for k, v in startup_outputs([PROMPT_A], [0.5, 1.0]).items()}

    server.start()
    for s_cached, s_other in [(None, 0.5), (0.5, 1.0)]:
        # the prompt goes to the cache when the other prompt takes the slot
        complete(PROMPT_A, s_cached)
        complete(PROMPT_B, s_cached)

        res = complete(PROMPT_A, s_other)
        assert res["timings"]["cache_n"] == 0
        assert_same(res, expected[s_other])
        complete(PROMPT_B, s_other)

        res = complete(PROMPT_A, s_cached)
        assert res["timings"]["cache_n"] > 0
        assert_same(res, expected[s_cached or 1.0])
        server.stop()
        server.start()


def test_decensor_strength_disk_cache(tmp_path):
    global server
    expected = {k: v[0] for k, v in startup_outputs([PROMPT_A], [0.5, 1.0]).items()}

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    server.cache_disk = str(cache_dir)
    server.cache_disk_min_tokens = 0
    server.share_console = True

    # a state with another strength is not saved
    server.start()
    complete(PROMPT_A, 0.5)
    server.stop()
    assert len(list(cache_dir.glob("*.cache"))) == 0

    server.start()
    complete(PROMPT_A)
    server.stop()
    assert len(list(cache_dir.glob("*.cache"))) == 1

    # and the saved one is only loaded for the startup strength
    server.start()
    res = complete(PROMPT_A, 0.5)
    assert res["timings"]["cache_n"] == 0
    assert_same(res, expected[0.5])
    res = complete(PROMPT_A)
    assert res["timings"]["cache_n"] > 0
    assert_same(res, expected[1.0])


@pytest.mark.parametrize("kv_unified", [False, True])
@pytest.mark.parametrize("same_prompt", [False, True])
def test_decensor_strength_parallel(kv_unified, same_prompt):
    global server
    # with the same prompt, a slot could copy the start of it from the other one
    prompts = [PROMPT_A * 3, PROMPT_A * 3 if same_prompt else PROMPT_B * 3]
    strengths = [0.5, 1.5]
    server.n_ctx = 2048
    server.n_slots = 2
    server.kv_unified = kv_unified
    expected = startup_outputs(prompts, strengths, n_predict=100)

    server.start()
    results = parallel_function_calls([
        (lambda p, s: complete(p, s, n_predict=100), (prompt, strength)) for prompt, strength in zip(prompts, strengths)
    ])
    for i, res in enumerate(results):
        assert res["timings"]["cache_n"] == 0
        assert_same(res, expected[strengths[i]][i])
    assert {res["id_slot"] for res in results} == {0, 1}


def test_decensor_strength_no_starvation():
    global server
    server.n_ctx = 8192
    server.n_slots = 2
    server.start()

    # a long generation in the first slot must not block a request with another strength
    done = threading.Event()

    def run_long():
        for _ in server.make_stream_request("POST", "/completion", data={
            "prompt": PROMPT_A, "n_predict": 3500, "ignore_eos": True, "stream": True, "id_slot": 0, "decensor_strength": 0.5,
        }):
            started.set()
        done.set()

    started = threading.Event()
    thread = threading.Thread(target=run_long)
    thread.start()
    assert started.wait(30)
    res = complete(PROMPT_B, 1.5, id_slot=1, n_predict=4)
    assert res["timings"]["predicted_n"] == 4
    assert not done.is_set()
    thread.join()


def test_decensor_strength_multiple_completions():
    global server
    expected = startup_outputs([PROMPT_A], [0.5])[0.5][0]
    server.n_slots = 2
    server.n_ctx = 1024
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": PROMPT_A, "n_predict": 16, "n_cmpl": 2, "ignore_eos": True, "return_tokens": True, "decensor_strength": 0.5,
    })
    assert res.status_code == 200
    assert [r["tokens"] for r in res.body] == [expected["tokens"]] * 2


def test_decensor_strength_slot_files(tmp_path):
    global server
    expected = {k: v[0] for k, v in startup_outputs([PROMPT_A], [0.5, 1.0]).items()}

    server.slot_save_path = str(tmp_path)
    server.cache_ram = 0
    server.start()

    def slot_action(action):
        return server.make_request("POST", f"/slots/0?action={action}", data={"filename": "slot.bin"})

    complete(PROMPT_A)
    assert slot_action("save").status_code == 200

    # the file cannot tell that the state has another strength
    complete(PROMPT_A, 0.5)
    os.remove(tmp_path / "slot.bin")
    assert slot_action("save").status_code == 501
    assert not (tmp_path / "slot.bin").exists()
    complete(PROMPT_A)
    assert slot_action("save").status_code == 200

    # the restored state has the startup strength, not the one of the last request
    complete(PROMPT_B, 0.5)
    assert slot_action("restore").status_code == 200
    res = complete(PROMPT_A, 0.5)
    assert res["timings"]["cache_n"] == 0
    assert_same(res, expected[0.5])

    assert slot_action("restore").status_code == 200
    res = complete(PROMPT_A)
    assert res["timings"]["cache_n"] > 0
    assert_same(res, expected[1.0])


def test_decensor_strength_sleep():
    global server
    expected = {k: v[0] for k, v in startup_outputs([PROMPT_A], [0.5, 1.0]).items()}

    server.sleep_idle_seconds = 1
    server.start()
    # the new context starts with the startup strength
    for strength in [0.5, 0.5, None, 0.5]:
        assert_same(complete(PROMPT_A, strength), expected[strength or 1.0])
        deadline = time.time() + 10
        while not server.make_request("GET", "/props").body["is_sleeping"]:
            assert time.time() < deadline
            time.sleep(0.1)


# an image is decoded before the batch with the text after it
def test_decensor_strength_image(tmp_path):
    global server
    server = ServerPreset.tinygemma3()
    server.swa_full = True
    server.temperature = 0.0
    server.decensor = str(tmp_path / "map.gguf")

    def png_chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    def image(seed: int):
        pixels = b"".join(b"\0" + bytes((x * y * c * seed) % 256 for x in range(32) for c in (1, 3, 5)) for y in range(32))
        png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 32, 32, 8, 2, 0, 0, 0))
        png += png_chunk(b"IDAT", zlib.compress(pixels)) + png_chunk(b"IEND", b"")
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        return [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}]

    server.start()
    n_embd = server.make_request("GET", "/v1/models").body["data"][0]["meta"]["n_embd"]
    server.stop()
    write_map(tmp_path / "map.gguf", n_embd)

    def chat(content, strength=None, id_slot=0):
        res = server.make_request("POST", "/v1/chat/completions", data={
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 4,
            "logprobs": True,
            "top_logprobs": 5,
            "id_slot": id_slot,
            "decensor_strength": strength,
        })
        assert res.status_code == 200, res.body
        return res.body

    def logprobs(body):
        return [t["logprob"] for p in body["choices"][0]["logprobs"]["content"] for t in p["top_logprobs"]]

    server.decensor_strength = 0.5
    server.start()
    expected = logprobs(chat(image(1)))
    server.stop()

    server.decensor_strength = None
    server.start()
    assert logprobs(chat(image(1))) != pytest.approx(expected, abs=1e-3)

    # the text before the image is in the slot, so the image is the first thing to decode after the other strength
    chat(image(2), 0.5)
    chat("Hello", id_slot=1)
    res = chat(image(1), 0.5)
    assert res["timings"]["cache_n"] > 0
    assert logprobs(res) == pytest.approx(expected, abs=1e-3)


# a map of the family that was downloaded before is used, not replaced by a local extraction
def test_decensor_pull_uses_the_cached_family_map(tmp_path, monkeypatch):
    global server
    expected = startup_outputs([PROMPT_A], [None, 1.0])
    assert expected[None][0]["tokens"] != expected[1.0][0]["tokens"]

    cache_dir = tmp_path / "maps"
    cache_dir.mkdir()
    (tmp_path / "map.gguf").rename(cache_dir / "family-x.gguf")
    monkeypatch.setenv("LLAMA_DECENSOR_CACHE", str(cache_dir))
    server.offline = True
    server.decensor = "pull:x"
    server.start()
    assert_same(complete(PROMPT_A), expected[1.0][0])
    server.stop()
    assert [p.name for p in cache_dir.iterdir()] == ["family-x.gguf"]

    # also when there is an extracted map
    server.decensor = "auto"
    server.start()
    server.stop()
    assert len(list(cache_dir.iterdir())) == 2
    server.decensor = "pull:x"
    server.start()
    assert_same(complete(PROMPT_A), expected[1.0][0])


# a prompt that is split into more ubatches would give a wrong map under the name of the right one
@pytest.mark.parametrize("sizes", [{"n_ubatch": 16}, {"n_batch": 16}])
def test_decensor_no_extraction_with_small_batches(tmp_path, monkeypatch, sizes):
    global server
    cache_dir = tmp_path / "maps"
    cache_dir.mkdir()
    monkeypatch.setenv("LLAMA_DECENSOR_CACHE", str(cache_dir))
    server.decensor = "auto"
    for key, value in sizes.items():
        setattr(server, key, value)
    server.start()
    complete(PROMPT_A)
    assert list(cache_dir.iterdir()) == []
