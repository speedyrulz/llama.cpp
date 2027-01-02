import os
import re
import struct
import subprocess
import threading
import time

import pytest
from utils import *

server = ServerPreset.tinyllama2()

TEST_API_KEY = "sk-this-is-the-secret-key"

# the cache needs a GPU device, an RPC server with a CPU device also counts: set LLAMA_ARG_RPC for that
needs_gpu = pytest.mark.skipif(not os.environ.get("MOE_CACHE_TESTS"), reason="needs a GPU device, set MOE_CACHE_TESTS=1")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.endpoint_moe_cache = True


def wait_for_sleep():
    start = time.time()
    while time.time() - start < 10:
        if server.make_request("GET", "/props").body["is_sleeping"]:
            return
        time.sleep(0.1)
    raise TimeoutError("server did not go to sleep")


def post(action: str, **kwargs) -> dict:
    res = server.make_request("POST", "/moe-cache", data={"action": action, **kwargs})
    assert res.status_code == 200
    return res.body


def state() -> dict:
    res = server.make_request("GET", "/moe-cache")
    assert res.status_code == 200
    return res.body["moe_cache"]


def status() -> dict:
    res = server.make_request("GET", "/moe-cache?stats=1")
    assert res.status_code == 200
    return res.body


def test_endpoint_is_off_by_default():
    server.endpoint_moe_cache = False
    server.start()
    assert server.make_request("GET", "/moe-cache").status_code == 501
    assert server.make_request("GET", "/moe-cache?stats=1").status_code == 501
    assert server.make_request("GET", "/props").body["endpoint_moe_cache"] is False
    assert server.make_request("POST", "/moe-cache", data={"action": "release"}).status_code == 501


@pytest.mark.parametrize("api_key", [None, "invalid-key"])
def test_needs_api_key(api_key: str | None):
    server.api_key = TEST_API_KEY
    server.start()
    headers = {"Authorization": f"Bearer {api_key}" if api_key else None}
    assert server.make_request("GET", "/moe-cache", headers=headers).status_code == 401
    assert server.make_request("GET", "/moe-cache?stats=1", headers=headers).status_code == 401
    assert server.make_request("POST", "/moe-cache", data={"action": "release"}, headers=headers).status_code == 401

    headers = {"Authorization": f"Bearer {TEST_API_KEY}"}
    assert server.make_request("GET", "/moe-cache", headers=headers).status_code == 200
    assert server.make_request("POST", "/moe-cache", data={"action": "release"}, headers=headers).status_code == 200


def test_without_cache():
    server.start()
    disabled = {"state": "disabled", "configured_mib": 0, "reclaimed_mib": 0}
    assert state() == disabled
    for action in ["release", "restore"]:
        assert post(action) == {"applied": True, "ok": False, "moe_cache": disabled}
    assert post("resize", size_mib=8) == {"applied": True, "ok": False, "moe_cache": disabled}
    assert server.make_request("GET", "/moe-cache").body == {"moe_cache": disabled}
    assert status() == {"moe_cache": disabled, "stats": None, "is_sleeping": False, "has_file": False}
    props = server.make_request("GET", "/props").body
    assert props["moe_cache"] == disabled
    assert props["endpoint_moe_cache"] is True


@pytest.mark.parametrize("body", [{}, {"action": "flush"}, {"action": 1}, []] + [
    {"action": "resize", **size} for size in [{}, *({"size_mib": x} for x in [0, -1, "8", 1.5, None, 2**31, 2**63, 2**64 - 1])]
])
def test_invalid_action(body):
    server.start()
    assert server.make_request("POST", "/moe-cache", data=body).status_code == 400


def test_save_needs_a_file():
    server.start()
    assert server.make_request("POST", "/moe-cache", data={"action": "save"}).status_code == 501


def test_save_without_cache(monkeypatch, tmp_path):
    path = tmp_path / "moe-cache.bin"
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FILE", str(path))
    server.start()
    res = post("save")
    assert res["applied"] and not res["ok"]
    assert not path.exists()


def test_does_not_wake_up_server():
    server.sleep_idle_seconds = 1
    server.start()
    wait_for_sleep()
    assert state()["state"] == "disabled"
    assert post("release")["ok"] is False
    res = post("resize", size_mib=8)
    assert not res["applied"] and not res["ok"]
    assert server.make_request("GET", "/props").body["is_sleeping"] is True


def test_stats_do_not_keep_the_server_awake():
    server.sleep_idle_seconds = 1
    server.start()
    assert status()["is_sleeping"] is False
    start = time.time()
    while not status()["is_sleeping"]:
        assert time.time() - start < 10
        time.sleep(0.1)
    for _ in range(3):
        assert status()["is_sleeping"] is True
        time.sleep(0.1)
    assert server.make_request("GET", "/props").body["is_sleeping"] is True


def test_router_forwards_to_the_model(tmp_path):
    global server
    preset = tmp_path / "models.ini"
    preset.write_text("[model-moe-cache]\nhf-repo = ggml-org-dev/test-model-stories260K\nendpoint-moe-cache = true\n")
    server = ServerPreset.router()
    server.models_preset = str(preset)
    server.start()

    def model_status() -> str:
        models = server.make_request("GET", "/models").body["data"]
        return next(x["status"]["value"] for x in models if x["id"] == "model-moe-cache")

    # a request with autoload=false does not load the model
    query = "autoload=false&stats=1&model=model-moe-cache"
    body = {"model": "model-moe-cache", "action": "resize", "size_mib": 8}
    assert server.make_request("GET", f"/moe-cache?{query}").status_code == 400
    assert server.make_request("POST", "/moe-cache?autoload=false", data=body).status_code == 400
    assert model_status() == "unloaded"

    assert server.make_request("POST", "/models/load", data={"model": "model-moe-cache"}).status_code == 200
    start = time.time()
    while model_status() != "loaded":
        assert time.time() - start < 60
        time.sleep(0.2)
    res = server.make_request("GET", f"/moe-cache?{query}")
    assert res.status_code == 200
    assert res.body["moe_cache"]["state"] == "disabled" and res.body["stats"] is None
    res = server.make_request("POST", "/moe-cache?autoload=false", data=body)
    assert res.status_code == 200
    assert res.body["applied"] and not res.body["ok"]


def start_moe(monkeypatch):
    global server
    server = ServerPreset.stories15m_moe()
    server.endpoint_moe_cache = True
    server.n_gpu_layer = 99
    monkeypatch.setenv("LLAMA_ARG_CPU_MOE", "1")
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_MIB", "8")


def complete(n_predict: int = 32) -> str:
    res = server.make_request("POST", "/completion", data={"prompt": "Once upon a time", "n_predict": n_predict, "temperature": 0.0, "ignore_eos": True})
    assert res.status_code == 200
    return res.body["content"]


@needs_gpu
def test_release_and_restore(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    assert state() == {"state": "active", "configured_mib": 8, "reclaimed_mib": 0}
    expected = complete()
    for _ in range(3):
        for _ in range(2): # the second request changes nothing
            res = post("release")
            assert res["applied"] and res["ok"]
            assert res["moe_cache"]["state"] == "released"
            assert res["moe_cache"]["reclaimed_mib"] > 0
            assert state() == res["moe_cache"]
        assert complete() == expected
        for _ in range(2):
            assert post("restore") == {"applied": True, "ok": True, "moe_cache": {"state": "active", "configured_mib": 8, "reclaimed_mib": 0}}
        assert complete() == expected


@needs_gpu
def test_running_request_continues(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    expected = complete(512)
    result = []
    thread = threading.Thread(target=lambda: result.append(complete(512)))
    thread.start()
    n_changes = 0
    while thread.is_alive():
        assert post("release" if n_changes % 2 == 0 else "restore")["ok"]
        n_changes += 1
    thread.join()
    assert n_changes >= 2
    assert result == [expected]


@needs_gpu
@pytest.mark.parametrize("fit", [False, True])
def test_release_survives_sleep(monkeypatch, fit: bool):
    start_moe(monkeypatch)
    if fit:
        monkeypatch.delenv("LLAMA_ARG_MOE_CACHE_MIB")
        monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FIT", "1")
    server.sleep_idle_seconds = 1
    server.start()
    configured = state()["configured_mib"]
    assert state() == {"state": "active", "configured_mib": configured, "reclaimed_mib": 0} and configured > 0
    assert post("release")["ok"]
    wait_for_sleep()
    assert state()["state"] == "released"
    complete()
    assert state()["state"] == "released"

    # a restore while sleeping waits until the server wakes up
    wait_for_sleep()
    res = post("restore")
    assert res["ok"] and not res["applied"]
    assert server.make_request("GET", "/props").body["is_sleeping"] is True
    complete()
    assert state() == {"state": "active", "configured_mib": configured, "reclaimed_mib": 0}

    # sleeping frees the cache, a release while sleeping keeps it free
    wait_for_sleep()
    assert state()["state"] == "released"
    assert state()["reclaimed_mib"] > 0
    assert server.make_request("GET", "/props").body["moe_cache"] == state()
    res = post("release")
    assert res["ok"] and res["applied"]
    complete()
    assert state()["state"] == "released"


# leave this much device memory to --fit, in total
def limit_device_memory(monkeypatch, mib: int):
    path = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
    res = subprocess.run([path, "--list-devices"], capture_output=True, text=True, check=True)
    free = [int(x) for x in re.findall(r"\((?:\d+) MiB, (\d+) MiB free\)", res.stdout + res.stderr)]
    assert free
    monkeypatch.setenv("LLAMA_ARG_FIT", "on")
    monkeypatch.setenv("LLAMA_ARG_FIT_TARGET", ",".join(str(max(x - mib // len(free), 0)) for x in free))


@needs_gpu
def test_released_cache_does_not_grow_the_context(monkeypatch, tmp_path):
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_MIB", "32")
    monkeypatch.setenv("LLAMA_ARG_FIT_CTX", "1024")
    limit_device_memory(monkeypatch, 240)
    server.n_ctx = None # picked by --fit
    server.override_kv = "llama.context_length=int:131072"
    server.log_path = str(tmp_path / "server.log")
    server.sleep_idle_seconds = 1
    server.start()
    assert post("release")["ok"]
    wait_for_sleep()
    complete()
    assert post("restore")["ok"]
    n_ctx = [int(x) for x in re.findall(r"n_slots = \d+, n_ctx_slot = (\d+)", (tmp_path / "server.log").read_text())]
    assert len(n_ctx) == 2 and 1024 < n_ctx[0] < 131072
    assert n_ctx[1] == n_ctx[0]


@needs_gpu
def test_released_cache_does_not_grow_the_placement(monkeypatch, tmp_path):
    start_moe(monkeypatch)
    monkeypatch.delenv("LLAMA_ARG_CPU_MOE")
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_MIB", "32")
    monkeypatch.setenv("LLAMA_ARG_LOG_VERBOSITY", "4")
    limit_device_memory(monkeypatch, 56)
    server.n_gpu_layer = None # picked by --fit
    server.log_path = str(tmp_path / "server.log")
    server.sleep_idle_seconds = 1
    server.start()
    assert post("release")["ok"]
    wait_for_sleep()
    complete()
    n_layers = re.findall(r"offloaded (\d+)/(\d+) layers", (tmp_path / "server.log").read_text())
    assert len(n_layers) == 2 and 0 < int(n_layers[0][0]) < int(n_layers[0][1])
    assert n_layers[1] == n_layers[0]
    assert post("restore")["ok"]


@needs_gpu
def test_fit_keeps_working_after_sleep(monkeypatch, tmp_path):
    start_moe(monkeypatch)
    monkeypatch.delenv("LLAMA_ARG_CPU_MOE")
    monkeypatch.delenv("LLAMA_ARG_MOE_CACHE_MIB")
    limit_device_memory(monkeypatch, 40)
    server.n_gpu_layer = None # picked by --fit
    monkeypatch.setenv("LLAMA_ARG_LOG_VERBOSITY", "4")
    server.log_path = str(tmp_path / "server.log")
    server.sleep_idle_seconds = 1
    server.start()
    wait_for_sleep()
    complete()
    n_layers = re.findall(r"offloaded (\d+)/(\d+) layers", (tmp_path / "server.log").read_text())
    assert len(n_layers) == 2 and int(n_layers[0][0]) < int(n_layers[0][1])
    assert n_layers[1] == n_layers[0]


# tokens that the first layer in the file has seen
def file_clock(path) -> int:
    return struct.unpack_from("<q", path.read_bytes(), 44)[0]


@needs_gpu
def test_file_keeps_the_experts(monkeypatch, tmp_path):
    path = tmp_path / "moe-cache.bin"
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FILE", str(path))
    server.start()
    expected = complete()
    assert post("save") == {"applied": True, "ok": True, "moe_cache": {"state": "active", "configured_mib": 8, "reclaimed_mib": 0}}
    saved = path.read_bytes()
    clock = file_clock(path)
    assert clock >= 32
    assert not (tmp_path / "moe-cache.bin.tmp").exists()
    server.stop()

    # the new cache continues with the statistics of the file
    server.start()
    assert post("save")["ok"]
    assert clock <= file_clock(path) < clock + 32
    assert complete() == expected

    # a released cache writes what it held
    assert post("release")["ok"]
    assert post("save")["ok"]
    assert file_clock(path) >= clock + 32
    assert post("restore")["ok"]
    assert complete() == expected
    server.stop()

    # a damaged file is not used, and the next write replaces it
    path.write_bytes(saved[: len(saved) // 2])
    server.start()
    assert complete() == expected
    assert post("save")["ok"]
    assert len(path.read_bytes()) == len(saved)
    assert file_clock(path) <= clock


@needs_gpu
def test_save_while_a_request_runs(monkeypatch, tmp_path):
    path = tmp_path / "moe-cache.bin"
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FILE", str(path))
    server.start()
    expected = complete(512)
    result = []
    thread = threading.Thread(target=lambda: result.append(complete(512)))
    thread.start()
    n_saves = 0
    while thread.is_alive():
        assert post("save")["ok"]
        n_saves += 1
    thread.join()
    assert n_saves >= 2
    assert result == [expected]
    assert state()["state"] == "active"


@needs_gpu
def test_file_is_written_before_sleep(monkeypatch, tmp_path):
    path = tmp_path / "moe-cache.bin"
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FILE", str(path))
    server.sleep_idle_seconds = 1
    server.start()
    complete()
    wait_for_sleep()
    saved = path.read_bytes()
    assert len(saved) > 0
    res = post("save")
    assert res["applied"] and res["ok"]
    assert server.make_request("GET", "/props").body["is_sleeping"] is True
    assert path.read_bytes() == saved


@needs_gpu
def test_stats(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    expected = complete()
    first = status()
    assert first["moe_cache"] == state()
    assert not first["is_sleeping"] and not first["has_file"]
    stats = first["stats"]
    assert 0 < stats["slots_used"] <= stats["slots"]
    assert 0 < stats["size_mib"] <= 8
    assert stats["hits"] + stats["misses"] > 0
    assert stats["cpu_misses"] <= stats["misses"]

    assert complete() == expected
    after = status()["stats"]
    assert after["hits"] + after["misses"] > stats["hits"] + stats["misses"]
    assert status()["stats"] == after # reading changes nothing

    assert post("release")["ok"]
    assert status() == {"moe_cache": state(), "stats": None, "is_sleeping": False, "has_file": False}
    assert post("restore")["ok"]
    stats = status()["stats"]
    assert stats["hits"] == stats["misses"] == 0


@needs_gpu
def test_stats_while_a_request_runs(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    expected = complete(512)
    result = []
    thread = threading.Thread(target=lambda: result.append(complete(512)))
    thread.start()
    lookups = []
    while thread.is_alive():
        stats = status()["stats"]
        lookups.append(stats["hits"] + stats["misses"])
    thread.join()
    assert len(set(lookups)) >= 2
    assert lookups == sorted(lookups)
    assert result == [expected]


@needs_gpu
def test_resize(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    expected = complete()
    initial = status()["stats"]
    slots = {8: initial["slots"]}
    sizes = {8: initial["size_mib"]}
    for size in [16, 4, 8]:
        assert post("resize", size_mib=size) == {"applied": True, "ok": True, "moe_cache": {"state": "active", "configured_mib": size, "reclaimed_mib": 0}}
        stats = status()["stats"]
        assert stats["hits"] == stats["misses"] == 0
        assert stats["size_mib"] <= size
        assert slots.setdefault(size, stats["slots"]) == stats["slots"]
        assert sizes.setdefault(size, stats["size_mib"]) == stats["size_mib"]
        assert complete() == expected
    # not the slots: they include those in the compute buffer, a smaller cache can have more of them
    assert sizes[4] < sizes[8] < sizes[16]

    # the same size changes nothing
    before = status()
    assert post("resize", size_mib=8)["ok"]
    assert status() == before

    # the experts that were dropped by a smaller size come back with the larger one
    assert post("resize", size_mib=4)["ok"]
    small = status()["stats"]["slots_used"]
    assert post("resize", size_mib=8)["ok"]
    used = status()["stats"]["slots_used"]
    assert used > small
    assert post("release")["ok"] and post("restore")["ok"]
    assert status()["stats"]["slots_used"] == used
    assert complete() == expected


@needs_gpu
def test_failed_resize_keeps_the_cache(monkeypatch):
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_MIB", "16")
    server.start()
    expected = complete()
    before = status()
    res = post("resize", size_mib=1)
    assert res == {"applied": True, "ok": False, "moe_cache": {"state": "active", "configured_mib": 16, "reclaimed_mib": 0}}
    assert status() == before
    assert complete() == expected


@needs_gpu
def test_resize_a_released_cache(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    expected = complete()
    released = post("release")["moe_cache"]
    res = post("resize", size_mib=16)
    assert res["applied"] and res["ok"]
    assert res["moe_cache"] == {**released, "configured_mib": 16}
    assert status()["stats"] is None
    assert complete() == expected
    assert post("restore")["moe_cache"] == {"state": "active", "configured_mib": 16, "reclaimed_mib": 0}
    assert complete() == expected


@needs_gpu
def test_resize_while_a_request_runs(monkeypatch):
    start_moe(monkeypatch)
    server.start()
    expected = complete(512)
    result = []
    thread = threading.Thread(target=lambda: result.append(complete(512)))
    thread.start()
    n_changes = 0
    while thread.is_alive():
        size = 16 if n_changes % 2 == 0 else 8
        res = post("resize", size_mib=size)
        assert res["ok"] and res["moe_cache"]["configured_mib"] == size
        n_changes += 1
    thread.join()
    assert n_changes >= 2
    assert result == [expected]


@needs_gpu
def test_resize_survives_sleep(monkeypatch):
    start_moe(monkeypatch)
    server.sleep_idle_seconds = 1
    server.start()
    expected = complete()
    slots = status()["stats"]["slots"]
    assert post("resize", size_mib=16)["ok"]
    wait_for_sleep()
    sleeping = status()
    assert sleeping["is_sleeping"] and sleeping["stats"] is None
    assert sleeping["moe_cache"]["configured_mib"] == 16

    # a resize needs the model, so it does not work while sleeping
    res = post("resize", size_mib=4)
    assert not res["applied"] and not res["ok"]
    assert res["moe_cache"] == sleeping["moe_cache"]
    assert status()["is_sleeping"]

    assert complete() == expected
    awake = status()
    assert awake["moe_cache"] == {"state": "active", "configured_mib": 16, "reclaimed_mib": 0}
    assert awake["stats"]["slots"] > slots


@needs_gpu
def test_file_of_another_size(monkeypatch, tmp_path):
    path = tmp_path / "moe-cache.bin"
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FILE", str(path))
    server.start()
    expected = complete()
    assert status()["has_file"] is True
    assert post("resize", size_mib=16)["ok"]
    assert complete() == expected
    assert post("save")["ok"]
    clock = file_clock(path)
    server.stop()

    # the next start has the size of the arguments and continues with the statistics of the file
    server.start()
    assert state()["configured_mib"] == 8
    assert complete() == expected
    assert post("save")["ok"]
    assert file_clock(path) > clock


@needs_gpu
def test_stop_without_a_request_keeps_the_file(monkeypatch, tmp_path):
    path = tmp_path / "moe-cache.bin"
    start_moe(monkeypatch)
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_FILE", str(path))

    # the warmup is not a use of the cache
    server.start()
    server.stop()
    assert not path.exists()

    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_MIB", "16")
    server.start()
    complete()
    server.stop()
    saved = path.read_bytes()

    # a smaller cache holds fewer experts
    monkeypatch.setenv("LLAMA_ARG_MOE_CACHE_MIB", "8")
    server.sleep_idle_seconds = 1
    server.start()
    wait_for_sleep()
    assert path.read_bytes() == saved
    server.stop()
    assert path.read_bytes() == saved

    server.start()
    complete()
    server.stop()
    assert path.read_bytes() != saved
