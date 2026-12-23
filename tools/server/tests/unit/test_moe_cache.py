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


def post(action: str) -> dict:
    res = server.make_request("POST", "/moe-cache", data={"action": action})
    assert res.status_code == 200
    return res.body


def state() -> dict:
    res = server.make_request("GET", "/moe-cache")
    assert res.status_code == 200
    return res.body["moe_cache"]


def test_endpoint_is_off_by_default():
    server.endpoint_moe_cache = False
    server.start()
    assert server.make_request("GET", "/moe-cache").status_code == 501
    assert server.make_request("POST", "/moe-cache", data={"action": "release"}).status_code == 501


@pytest.mark.parametrize("api_key", [None, "invalid-key"])
def test_needs_api_key(api_key: str | None):
    server.api_key = TEST_API_KEY
    server.start()
    headers = {"Authorization": f"Bearer {api_key}" if api_key else None}
    assert server.make_request("GET", "/moe-cache", headers=headers).status_code == 401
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
    assert server.make_request("GET", "/props").body["moe_cache"] == disabled


@pytest.mark.parametrize("body", [{}, {"action": "flush"}, {"action": 1}, []])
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
    assert server.make_request("GET", "/props").body["is_sleeping"] is True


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
