import pytest
from utils import *

pytestmark = pytest.mark.reuse_server

server = ServerPreset.tinyllama_infill()

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama_infill()


def test_infill_without_input_extra():
    global server
    server.start()
    res = server.make_request("POST", "/infill", data={
        "input_prefix": "#include <cstdio>\n#include \"llama.h\"\n\nint main() {\n",
        "prompt": "    int n_threads = llama_",
        "input_suffix": "}\n",
    })
    assert res.status_code == 200
    assert match_regex("(Ann|small|shiny|Daddy|Jimmy)+", res.body["content"])


def test_infill_with_input_extra():
    global server
    server.start()
    res = server.make_request("POST", "/infill", data={
        "input_extra": [{
            "filename": "llama.h",
            "text": "LLAMA_API int32_t llama_n_threads();\n"
        }],
        "input_prefix": "#include <cstdio>\n#include \"llama.h\"\n\nint main() {\n",
        "prompt": "    int n_threads = llama_",
        "input_suffix": "}\n",
    })
    assert res.status_code == 200
    assert match_regex("(Dad|excited|park|Jimmy)+", res.body["content"])


@pytest.mark.parametrize("input_extra", [
    {},
    {"filename": "ok"},
    {"filename": 123},
    {"filename": 123, "text": "abc"},
    {"filename": 123, "text": 456},
])
def test_invalid_input_extra_req(input_extra):
    global server
    server.start()
    res = server.make_request("POST", "/infill", data={
        "input_extra": [input_extra],
        "input_prefix": "#include <cstdio>\n#include \"llama.h\"\n\nint main() {\n",
        "prompt": "    int n_threads = llama_",
        "input_suffix": "}\n",
    })
    assert res.status_code == 400
    assert "error" in res.body


@pytest.mark.parametrize("fields,message", [
    ({"prompt": 123}, '"prompt" must be a string'),
    ({"input_prefix": None}, '"input_prefix" is required'),
    ({"input_suffix": None}, '"input_suffix" is required'),
])
def test_invalid_fields_req(fields, message):
    global server
    server.start()
    data = {"input_prefix": "a", "input_suffix": "b", "prompt": "c", "n_predict": 2, **fields}
    res = server.make_request("POST", "/infill", data={k: v for k, v in data.items() if v is not None})
    assert res.status_code == 400
    assert message in res.body["error"]["message"]


def test_null_prompt_req():
    global server
    server.start()
    res = server.make_request("POST", "/infill", data={"input_prefix": "a", "input_suffix": "b", "prompt": None, "n_predict": 2})
    assert res.status_code == 200


@pytest.mark.skipif(not is_slow_test_allowed(), reason="skipping slow test")
def test_with_qwen_model():
    global server
    server.model_file = None
    server.model_hf_repo = "ggml-org/Qwen2.5-Coder-1.5B-IQ3_XXS-GGUF"
    server.model_hf_file = "qwen2.5-coder-1.5b-iq3_xxs-imat.gguf"
    server.start(timeout_seconds=600)
    res = server.make_request("POST", "/infill", data={
        "input_extra": [{
            "filename": "llama.h",
            "text": "LLAMA_API int32_t llama_n_threads();\n"
        }],
        "input_prefix": "#include <cstdio>\n#include \"llama.h\"\n\nint main() {\n",
        "prompt": "    int n_threads = llama_",
        "input_suffix": "}\n",
    })
    assert res.status_code == 200
    assert res.body["content"] == "n_threads();\n    printf(\"Number of threads: %d\\n\", n_threads);\n    return 0;\n"


@pytest.mark.parametrize("n_batch,n_extra", [(64, 0), (64, 1), (512, 0), (512, 1)])
def test_infill_fits_in_context(n_batch, n_extra):
    global server
    server.n_batch = n_batch
    server.n_slots = 1
    server.n_predict = -1
    server.start()
    text = "Once upon a time there was a little girl named Lily. " * 200
    res = server.make_request("POST", "/infill", data={
        "input_extra": [{"filename": "a.txt", "text": text}] * n_extra,
        "input_prefix": text,
        "input_suffix": text,
        "n_predict": 4,
    })
    assert res.status_code == 200
    assert res.body["tokens_predicted"] == 4


def test_infill_long_prompt_field_fits_in_context():
    global server
    server.n_batch = 512
    server.n_slots = 1
    server.start()
    text = "Once upon a time there was a little girl named Lily. "
    n_ctx = server.make_request("GET", "/props").body["default_generation_settings"]["n_ctx"]
    n_text = len(server.make_request("POST", "/tokenize", data={"content": text * 10}).body["tokens"]) // 10
    # the prompt field takes about half of the context, the prefix is cut to the rest
    res = server.make_request("POST", "/infill", data={
        "input_prefix": text * 200,
        "input_suffix": "end",
        "prompt": text * round(n_ctx / 2 / n_text),
        "n_predict": 4,
    })
    assert res.status_code == 200
    assert res.body["tokens_predicted"] == 4
    assert res.body["tokens_evaluated"] > n_ctx // 2


def test_infill_keeps_input_extra_with_large_batch():
    global server
    server.n_batch = 512
    server.n_slots = 1
    server.start()
    res = server.make_request("POST", "/infill", data={
        "input_extra": [{"filename": "a.txt", "text": "Once upon a time there was a little girl named Lily. " * 200}],
        "input_prefix": "Once upon",
        "input_suffix": "end",
        "n_predict": 4,
    })
    assert res.status_code == 200
    assert "named Lily" in res.body["prompt"]


def test_infill_large_n_predict_keeps_input_extra():
    global server
    server.n_batch = 32
    server.n_slots = 1
    server.start()
    n_prompt = []
    for n_predict in [1, 4096]:
        res = server.make_request("POST", "/infill", data={
            "input_extra": [{"filename": "a.txt", "text": "Once upon a time there was a little girl named Lily. " * 200}],
            "input_prefix": "Once upon",
            "input_suffix": "end",
            "n_predict": n_predict,
        })
        assert res.status_code == 200
        n_prompt.append(res.body["tokens_evaluated"])
    # the output reserve is limited, so the extra context must stay in the prompt
    assert n_prompt[0] > 32
    assert n_prompt[1] >= n_prompt[0] // 2
