import json
import os
import re
import shutil
import subprocess
import sys
import time

import pytest
import requests
from utils import *

pytestmark = pytest.mark.reuse_server

server: ServerProcess

# project root, used as the search directory for grep_search/file_glob_search
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

# marker for the grep_search test to find in this file
GREP_MARKER = "llama_cpp_test_tools_builtin_marker_grep_search"

# image the container runtime tests run their shell in
CONTAINER_IMAGE = "busybox"

COMMAND_LEAVING_A_PROCESS = "start /b ping -n 30 127.0.0.1 & echo started" if os.name == "nt" else "sleep 30 & echo started"
COMMAND_OUTLIVING_THE_TIMEOUT = "ping -n 30 127.0.0.1 & echo done" if os.name == "nt" else "sleep 30; echo done"
COMMAND_RUNNING_UNTIL_STOPPED = "ping -n 30 127.0.0.1 > nul" if os.name == "nt" else "sleep 30"
COMMAND_ENDING_AFTER_3_SECONDS = "echo hello & ping -n 4 127.0.0.1 > nul & echo bye" if os.name == "nt" else "echo hello; sleep 3; echo bye"

BACKGROUND_CONV_ID = "conv-background"


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()
    server.server_tools = "all"


def call_tool(name: str, params: dict, headers: dict | None = None) -> dict:
    res = server.make_request("POST", "/tools", data={"tool": name, "params": params}, headers=headers)
    assert res.status_code == 200, res.body
    assert "error" not in res.body, res.body
    return res.body


def call_tool_expect_error(name: str, params: dict) -> str:
    res = server.make_request("POST", "/tools", data={"tool": name, "params": params})
    assert res.status_code == 200, res.body
    assert "error" in res.body, res.body
    return res.body["error"]


def test_tools_builtin_grep_search():
    global server
    server.start()

    res = call_tool("grep_search", {
        "path": PROJECT_ROOT,
        "pattern": GREP_MARKER,
        "include": "test_tools_builtin.py",  # bare pattern -> matches basename at any depth
    })
    text = res["plain_text_response"]
    assert "test_tools_builtin.py" in text
    assert GREP_MARKER in text
    assert "Total matches: 1" in text


def test_tools_builtin_grep_search_long_line(tmp_path):
    global server
    server.start()

    path = tmp_path / "min.js"
    path.write_text("var a=1;" * 4000 + "needle_end\nshort line\n")

    # std::regex recurses for each char, a long line must not overflow the stack
    text = call_tool("grep_search", {"path": str(path), "pattern": "var.*zzz"})["plain_text_response"]
    assert "Total matches: 0" in text
    for pattern in ["(a|1)=.*needle_end$", "^var a"]:
        text = call_tool("grep_search", {"path": str(path), "pattern": pattern})["plain_text_response"]
        assert "Total matches: 1" in text
    text = call_tool("grep_search", {"path": str(path), "pattern": "^needle"})["plain_text_response"]
    assert "Total matches: 0" in text

    res = server.make_request("POST", "/tools", data={"tool": "grep_search", "params": {"path": str(path), "pattern": "a" * 100000}})
    assert "too long" in str(res.body)
    assert server.make_request("GET", "/health").status_code == 200


def test_tools_builtin_grep_search_output_size(tmp_path):
    global server
    server.start()

    path = tmp_path / "min.js"
    path.write_text("a" * 1000000 + "needle" + "b" * 1000000 + "\nneedle short\n")
    params = {"path": str(path), "pattern": "needle"}
    text = call_tool("grep_search", params)["plain_text_response"]
    assert len(text) < 2000
    assert "aaaneedlebbb" in text
    assert "[line truncated]" in text
    assert "needle short\n" in text
    assert "Total matches: 2" in text

    # a cut in the middle of a character moves to the next one
    for n in range(1000, 1003):
        path.write_text("x" * n + "\u20ac" * 1000 + "needle" + "\u20ac" * 1000, encoding="utf-8")
        text = call_tool("grep_search", params)["plain_text_response"]
        assert "\u20acneedle\u20ac" in text
        assert "\ufffd" not in text

    # paging continues where the size limit stopped
    path.write_text("".join(f"needle-{i:03d} {'x' * 400}\n" for i in range(100)))
    found = []
    offset = 0
    while True:
        text = call_tool("grep_search", {**params, "offset": offset})["plain_text_response"]
        assert len(text) < 20000
        page = re.findall(r"needle-(\d+)", text)
        assert page
        found += page
        continuation = re.search(r"Continue with offset=(\d+)", text)
        if continuation is None:
            break
        offset = int(continuation.group(1))
    assert found == [f"{i:03d}" for i in range(100)]

    text = call_tool("grep_search", {"path": str(path), "pattern": "needle-050", "context_lines": 1000000})["plain_text_response"]
    assert len(text) < 20000
    for identity in ["needle-049", "needle-050", "needle-051", "[context truncated]"]:
        assert identity in text

    # the line prefixes count too
    path.write_text("needle\n" + "\n" * 20000)
    text = call_tool("grep_search", {"path": str(tmp_path), "pattern": "needle", "context_lines": 1000000})["plain_text_response"]
    assert len(text) < 20000


@pytest.mark.skipif(sys.platform != "linux", reason="needs the regex matcher of libstdc++")
def test_tools_builtin_grep_search_slow_pattern(tmp_path):
    global server
    server.start()

    (tmp_path / "a.txt").write_text("a" * 40 + "!\nabab\n" + "a" * 1000 + "\n")
    for pattern, total in [("(a+)+$", 1), ("(a|a)*b$", 1), ("a?" * 40 + "b$", 1), (r".*a.*a.*a.*a.*\?", 0), (r"(ab)\1", 1)]:
        res = server.make_request("POST", "/tools", data={
            "tool": "grep_search", "params": {"path": str(tmp_path), "pattern": pattern},
        }, timeout=60)
        assert f"Total matches: {total}" in res.body["plain_text_response"]


@pytest.mark.skipif(sys.platform != "linux", reason="needs the regex matcher of libstdc++")
def test_tools_builtin_grep_search_stops_when_the_client_leaves(tmp_path):
    global server
    server.start()

    (tmp_path / "a.txt").write_text(("a" * 4000 + "!\n") * 200)
    with pytest.raises(requests.exceptions.ReadTimeout):
        server.make_request("POST", "/tools", data={
            "tool": "grep_search", "params": {"path": str(tmp_path), "pattern": "(a+)+$"},
        }, timeout=1)
    # the server only ends once the search did
    assert server.process is not None
    server.process.terminate()
    server.process.wait(timeout=20)
    server.stop()


def test_tools_builtin_grep_search_crlf(tmp_path):
    global server
    server.start()

    (tmp_path / "a.txt").write_bytes(b"foo\r\nbar\r\n")
    text = call_tool("grep_search", {"path": str(tmp_path), "pattern": "foo$"})["plain_text_response"]
    assert "a.txt:foo\n" in text
    assert "Total matches: 1" in text


def _grep_matches(text: str) -> list[tuple[str, int, str]]:
    matches = []
    for line in text.splitlines():
        match = re.match(r"^(.*):(\d+):(match-\d+)$", line)
        if match:
            path, line_number, identity = match.groups()
            matches.append((path, int(line_number), identity))
    return matches


def test_tools_builtin_grep_search_pagination(tmp_path):
    global server
    server.start()

    path = tmp_path / "matches.txt"
    expected = [f"match-{i:03d}" for i in range(231)]
    path.write_text("\n".join(expected) + "\n")
    params = {"path": str(path), "pattern": "match-", "return_line_numbers": True}

    pages = []
    next_offset = 0
    for page_index, expected_size in enumerate([100, 100, 31]):
        page_params = params if not pages else {**params, "offset": next_offset}
        text = call_tool("grep_search", page_params)["plain_text_response"]
        matches = _grep_matches(text)
        pages.append(matches)
        assert len(matches) == expected_size
        assert f"\n---\nTotal matches: {expected_size}\n" in text

        continuation = re.search(r"Continue with offset=(\d+) and the same search arguments\.", text)
        if page_index < 2:
            assert continuation is not None
            next_offset = int(continuation.group(1))
            assert next_offset == (page_index + 1) * 100
        else:
            assert continuation is None

    assert [identity for page in pages for _, _, identity in page] == expected


def test_tools_builtin_grep_search_exact_page_has_no_continuation(tmp_path):
    global server
    server.start()

    path = tmp_path / "matches.txt"
    path.write_text("".join(f"match-{i:03d}\n" for i in range(100)) + "unrelated\n")
    res = call_tool("grep_search", {"path": str(path), "pattern": "match-", "return_line_numbers": True})
    text = res["plain_text_response"]

    assert len(_grep_matches(text)) == 100
    assert "Total matches: 100" in text
    assert "Continue with offset=" not in text
    assert "matches limit reached" not in text


def test_tools_builtin_grep_search_page_order_with_context(tmp_path):
    global server
    server.start()

    (tmp_path / "z.txt").write_text("".join(f"match-{i:03d}\n" for i in range(50)))
    (tmp_path / "a.txt").write_text("".join(f"match-{i:03d}\n" for i in range(50, 120)))
    params = {"path": str(tmp_path), "pattern": "match-", "context_lines": 1}

    first = call_tool("grep_search", {**params, "offset": 0})["plain_text_response"]
    second = call_tool("grep_search", {**params, "offset": 100})["plain_text_response"]
    past_end = [call_tool("grep_search", {**params, "offset": offset})["plain_text_response"] for offset in (121, 1 << 32)]

    expected = [("a.txt", line, f"match-{line + 49:03d}") for line in range(1, 71)]
    expected += [("z.txt", line, f"match-{line - 1:03d}") for line in range(1, 51)]
    assert _grep_matches(first) == expected[:100]
    assert _grep_matches(second) == expected[100:]
    assert "Continue with offset=100 and the same search arguments." in first
    assert "Continue with offset=" not in second
    for text in past_end:
        assert _grep_matches(text) == []
        assert "Total matches: 0" in text
        assert "Continue with offset=" not in text


def test_tools_builtin_read_file(tmp_path):
    global server
    server.start()

    # a file of its own keeps the test below the read limit, unlike this file which grows with every test
    path = str(tmp_path / "read.txt")
    with open(path, "w", newline="\n") as f:
        f.write("line1\nline2\nline3\n")
    res = call_tool("read_file", {"path": path})
    assert res["plain_text_response"] == "line1\nline2\nline3\n"


def test_tools_builtin_write_then_edit_file(tmp_path):
    global server
    server.start()

    log_path = str(tmp_path / "test.log")
    try:
        write_res = call_tool("write_file", {"path": log_path, "content": "line1\nline2\nline3\n"})
        assert write_res["result"] == "file written successfully"

        read_before = call_tool("read_file", {"path": log_path})
        assert read_before["plain_text_response"] == "line1\nline2\nline3\n"

        edit_res = call_tool("edit_file", {
            "path": log_path,
            "edits": [
                {"old_text": "line2", "new_text": "line2-edited"},
                {"old_text": "line3\n", "new_text": "line3\nline4\n"},
            ],
        })
        assert edit_res["result"] == "file edited successfully"
        assert edit_res["edits_applied"] == 2

        read_after = call_tool("read_file", {"path": log_path})
        assert read_after["plain_text_response"] == "line1\nline2-edited\nline3\nline4\n"
    finally:
        if os.path.exists(log_path):
            os.remove(log_path)


def test_tools_builtin_edit_file_rejects_non_unique_old_text(tmp_path):
    global server
    server.start()

    log_path = str(tmp_path / "test.log")
    try:
        call_tool("write_file", {"path": log_path, "content": "dup\ndup\n"})
        err = call_tool_expect_error("edit_file", {
            "path": log_path,
            "edits": [{"old_text": "dup", "new_text": "changed"}],
        })
        assert "unique" in err
    finally:
        if os.path.exists(log_path):
            os.remove(log_path)


@pytest.mark.parametrize("content,edits,error", [
    ("", [("\t\t", "X")], "could not find"),
    ("hello\nworld\n", [("\t\t", "X")], "could not find"),
    ("hello\nworld", [("\t\t\n", "X")], "could not find"),
    ("a\n\t\tb\n\t\tc\n", [("\t\t", "X")], "unique"),
    ("a\n\t\tb\n\u201cc\u201d\n", [("\t\t", "X"), ('"c"', "C")], "only whitespace"),
])
def test_tools_builtin_edit_file_rejects_ambiguous_whitespace(tmp_path, content, edits, error):
    global server
    server.start()

    path = str(tmp_path / "test.txt")
    call_tool("write_file", {"path": path, "content": content})
    err = call_tool_expect_error("edit_file", {
        "path": path,
        "edits": [{"old_text": o, "new_text": n} for o, n in edits],
    })
    assert error in err
    assert (tmp_path / "test.txt").read_bytes() == content.encode()


def test_tools_builtin_edit_file_exact_whitespace(tmp_path):
    global server
    server.start()

    path = str(tmp_path / "test.txt")
    call_tool("write_file", {"path": path, "content": "a\n\t\tb\t\n"})
    call_tool("edit_file", {"path": path, "edits": [{"old_text": "\t\t", "new_text": "    "}]})
    assert call_tool("read_file", {"path": path})["plain_text_response"] == "a\n    b\t\n"
    call_tool("edit_file", {"path": path, "edits": [{"old_text": "\t\n", "new_text": "\n"}]})
    assert call_tool("read_file", {"path": path})["plain_text_response"] == "a\n    b\n"


@pytest.mark.parametrize("content,edits", [
    ("x = 10;\ny = 2;\n", [("x = 1 ", "x = 5 ")]),
    ("k = 1 0;\n\u201cc\u201d\n", [("k = 1 ", "k = 5 "), ('"c"', "C")]),
])
def test_tools_builtin_edit_file_rejects_trailing_space_inside_a_line(tmp_path, content, edits):
    global server
    server.start()

    path = tmp_path / "test.txt"
    path.write_bytes(content.encode())
    err = call_tool_expect_error("edit_file", {
        "path": str(path),
        "edits": [{"old_text": o, "new_text": n} for o, n in edits],
    })
    assert "could not find edits[0].old_text" in err
    assert path.read_bytes() == content.encode()

    path.write_text("x = 10;\ny = 2;")
    call_tool("edit_file", {"path": str(path), "edits": [
        {"old_text": "x = 10; ", "new_text": "x = 5;"},
        {"old_text": "y = 2; ", "new_text": "y = 3;"},
    ]})
    assert path.read_text() == "x = 5;\ny = 3;"


@pytest.mark.parametrize("content,old,new,expected", [
    (b"a\r\nb\r\nc\r\n", "a\nb\n",   "a\nX\n",   b"a\r\nX\r\nc\r\n"),
    (b"a\r\nb\r\nc\r\n", "a\nb",     "a\nX",     b"a\r\nX\r\nc\r\n"),
    (b"a\r\nb\r\nc\r\n", "b",        "b1\nb2",   b"a\r\nb1\r\nb2\r\nc\r\n"),
    (b"a\r\nb\r\nc\r\n", "b",        "b1\r\nb2", b"a\r\nb1\r\nb2\r\nc\r\n"),
    (b"a\r\nb\nc\r\n",   "b",        "b1\nb2",   b"a\r\nb1\nb2\nc\r\n"), # mixed: as the model wrote it
])
def test_tools_builtin_edit_file_keeps_crlf(tmp_path, content, old, new, expected):
    global server
    server.start()

    path = tmp_path / "test.txt"
    path.write_bytes(content)
    call_tool("edit_file", {"path": str(path), "edits": [{"old_text": old, "new_text": new}]})
    assert path.read_bytes() == expected


def test_tools_builtin_exec_shell_command_asks_for_a_description():
    global server
    server.start()

    res = server.make_request("GET", "/tools")
    assert res.status_code == 200, res.body
    tool = next(t for t in res.body if t["tool"] == "exec_shell_command")
    params = tool["definition"]["function"]["parameters"]
    # first, so a client can show it while the command still streams
    assert list(params["properties"])[0] == "description"
    assert "description" in params["required"]

    # the tool runs without it, as before
    res = call_tool("exec_shell_command", {"command": "echo hi"})
    assert "hi" in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_stream():
    global server
    server.start()

    events = list(server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": "echo hello"},
        "stream": True,
    }))

    assert len(events) >= 2
    assert events[-1]["done"] is True
    assert not events[-1].get("error")
    chunks = "".join(e["chunk"] for e in events[:-1])
    assert "hello" in chunks
    assert "[exit code: 0]" in chunks


@pytest.mark.skipif(os.name == "nt", reason="uses the printf and sleep of a POSIX shell")
def test_tools_builtin_exec_shell_command_stream_split_utf8():
    global server
    server.start()

    # a character written in two parts arrives whole, an incomplete one at the end is not lost
    events = list(server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": "printf 'a\\303'; sleep 0.5; printf '\\251b\\303'"},
        "stream": True,
    }))
    chunks = "".join(e.get("chunk", "") for e in events[:-1])
    assert chunks.startswith("a\u00e9b\ufffd\n[exit code: 0]")


def test_tools_builtin_exec_shell_command_double_quotes():
    global server
    server.start()

    res = call_tool("exec_shell_command", {"command": f"\"{sys.executable}\" -c \"print('quoted arg')\""})
    assert "quoted arg" in res["plain_text_response"]
    assert "[exit code: 0]" in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_returns_when_the_shell_exits():
    global server
    server.start()

    start = time.monotonic()
    res = call_tool("exec_shell_command", {"command": COMMAND_LEAVING_A_PROCESS, "timeout": 20})
    assert time.monotonic() - start < 10
    assert "started" in res["plain_text_response"]
    assert "[exit code: 0]" in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_timeout_ends_the_command():
    global server
    server.start()

    start = time.monotonic()
    res = call_tool("exec_shell_command", {"command": COMMAND_OUTLIVING_THE_TIMEOUT, "timeout": 2})
    assert time.monotonic() - start < 10
    assert "[exit due to timed out]" in res["plain_text_response"]
    assert "done" not in res["plain_text_response"]


def test_tools_builtin_exec_shell_command_always_has_a_timeout():
    global server
    server.start()

    res = call_tool("exec_shell_command", {"command": COMMAND_OUTLIVING_THE_TIMEOUT, "timeout": 0})
    assert "[exit due to timed out]" in res["plain_text_response"]


def call_tool_in_conversation(name: str, params: dict) -> dict:
    return call_tool(name, params, headers={"X-Conversation-Id": f"{BACKGROUND_CONV_ID}::some/model"})


def wait_task_exited(events) -> list:
    seen = []
    for line in events.iter_lines():
        if line.startswith(b"data: "):
            seen.append(json.loads(line[6:])["event"])
            if seen[-1] == "task_exited":
                break
    events.close()
    return seen


def test_tools_builtin_background_task_needs_a_conversation():
    global server
    server.start()

    err = call_tool_expect_error("exec_shell_command", {"command": "echo hello", "background": True})
    assert "X-Conversation-Id" in err


@pytest.mark.fresh_server
def test_tools_builtin_background_task_output_and_events():
    global server
    server.start()

    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    res = call_tool_in_conversation("exec_shell_command", {"command": COMMAND_ENDING_AFTER_3_SECONDS, "background": True})
    assert "hello" in res["plain_text_response"]
    assert "moved to the background" in res["plain_text_response"]
    task_id = res["task_id"]

    seen = wait_task_exited(events)
    assert seen[0] == "snapshot"
    assert "task_started" in seen

    assert f"{task_id}: exited" in call_tool_in_conversation("background_task", {"action": "list"})["plain_text_response"]
    other = server.make_request("POST", "/tools", data={"tool": "background_task", "params": {"action": "output", "task_id": task_id}},
                                headers={"X-Conversation-Id": "conv-other"})
    assert "error" in other.body
    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={task_id}&from=0")
    assert "hello" in output.body["output"]
    assert "bye" in output.body["output"]


@pytest.mark.skipif(os.name == "nt", reason="uses the printf and sleep of a POSIX shell")
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.fresh_server
def test_tools_builtin_background_task_split_utf8(stream: bool):
    global server
    server.start()

    # each read ends inside a character while the command runs, the next one gets it whole
    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    params = {
        "command": "printf 'a\\303'; sleep 3; printf '\\251b\\303'; sleep 3; printf '\\251c\\303'",
        "background": True,
    }
    if stream:
        chunks = list(server.make_stream_request("POST", "/tools", data={
            "tool": "exec_shell_command", "params": params, "stream": True,
        }, headers={"X-Conversation-Id": BACKGROUND_CONV_ID}))
        task_id = chunks[0]["exec_id"]
        text = "".join(e.get("chunk", "") for e in chunks)
    else:
        res = call_tool_in_conversation("exec_shell_command", params)
        task_id = res["task_id"]
        text = res["plain_text_response"]
    assert text.startswith("a\n[moved to the background")

    def read_for_model() -> str:
        return call_tool_in_conversation("background_task", {"action": "output", "task_id": task_id})["plain_text_response"]

    def read_route(offset: int) -> dict:
        return server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={task_id}&from={offset}").body

    assert read_for_model().startswith("[background task")
    first = read_route(0)
    assert (first["output"], first["next"]) == ("a", 1)

    time.sleep(3)
    assert read_for_model().startswith("\u00e9b\n[background task")
    second = read_route(first["next"])
    assert (second["output"], second["next"]) == ("\u00e9b", 4)

    # nothing is held back once the command ended
    wait_task_exited(events)
    assert read_for_model().startswith("\u00e9c\ufffd\n[background task")
    assert read_route(second["next"])["output"] == "\u00e9c\ufffd"


@pytest.mark.skipif(os.name == "nt", reason="uses the printf and sleep of a POSIX shell")
@pytest.mark.fresh_server
def test_tools_builtin_background_task_not_utf8():
    global server
    server.start()

    # Latin-1 output: the last character looks like the start of an UTF-8 one, but the newline ends it
    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    res = call_tool_in_conversation("exec_shell_command", {"command": "printf 'caf\\351\\n'; sleep 3", "background": True})
    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={res['task_id']}&from=0")
    assert output.body["status"] == "running"
    assert (output.body["output"], output.body["next"]) == ("caf\ufffd\n", 5)
    wait_task_exited(events)


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell")
@pytest.mark.parametrize("count", [9000, 90000]) # more than one read, more than the buffer of the task
@pytest.mark.fresh_server
def test_tools_builtin_background_task_cut_starts_with_a_whole_character(count: int):
    global server
    server.start()

    # offsets of 0 to 2 bytes, so the cut is inside a character at least once
    for prefix in ["", "x", "xx"]:
        command = f"'{sys.executable}' -c \"import sys; sys.stdout.buffer.write(('{prefix}' + chr(0x20ac) * {count}).encode())\"; sleep 30"
        res = call_tool_in_conversation("exec_shell_command", {"command": command, "background": True, "background_after_seconds": 0})
        for _ in range(100):
            output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={res['task_id']}&from=0").body
            if output["next"] == len(prefix) + 3 * count:
                break
            time.sleep(0.2)
        assert output["skipped"] + len(output["output"].encode()) == output["next"] == len(prefix) + 3 * count
        assert "\ufffd" not in output["output"]

        text = call_tool_in_conversation("background_task", {"action": "output", "task_id": res["task_id"]})["plain_text_response"]
        match = re.match(r"\[\d+ bytes skipped\]\n(\u20ac+)\n\[background task", text)
        assert match is not None, text[:200]
        assert len(match.group(1)) == 16 * 1024 // 3
        call_tool_in_conversation("background_task", {"action": "stop", "task_id": res["task_id"]})


def test_tools_builtin_background_task_ending_early_returns_like_any_command():
    global server
    server.start()

    res = call_tool_in_conversation("exec_shell_command", {"command": "echo quick", "background": True})
    assert "quick" in res["plain_text_response"]
    assert "exit code: 0" in res["plain_text_response"]
    assert "task_id" not in res


@pytest.mark.fresh_server
def test_tools_builtin_background_task_has_no_timeout():
    global server
    server.start()

    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    res = call_tool_in_conversation("exec_shell_command", {
        "command": COMMAND_ENDING_AFTER_3_SECONDS, "background": True, "background_after_seconds": 0, "timeout": 1,
    })
    task_id = res["task_id"]
    wait_task_exited(events)

    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={task_id}&from=0")
    assert "bye" in output.body["output"]
    assert output.body["exit_code"] == 0
    assert "timed_out" not in output.body


def test_tools_builtin_background_task_stop():
    global server
    server.start()

    res = call_tool_in_conversation("exec_shell_command", {"command": COMMAND_RUNNING_UNTIL_STOPPED, "background": True})
    assert "moved to the background" in res["plain_text_response"]

    start = time.monotonic()
    stopped = server.make_request("DELETE", f"/tools/tasks?conv_id={BACKGROUND_CONV_ID}&id={res['task_id']}")
    assert time.monotonic() - start < 10
    assert stopped.body["status"] == "stopped"


def test_tools_builtin_exec_moved_to_the_background_while_running():
    global server
    server.start()

    events = server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": COMMAND_RUNNING_UNTIL_STOPPED, "timeout": 20},
        "stream": True,
    }, headers={"X-Conversation-Id": BACKGROUND_CONV_ID})
    exec_id = next(events)["exec_id"]

    res = server.make_request("POST", "/tools/tasks", data={"conv_id": BACKGROUND_CONV_ID, "from_exec_id": exec_id})
    assert res.status_code == 200, res.body
    assert "moved to the background" in "".join(e.get("chunk", "") for e in events)

    stopped = server.make_request("DELETE", f"/tools/tasks?conv_id={BACKGROUND_CONV_ID}&id={exec_id}")
    assert stopped.body["status"] == "stopped"


@pytest.mark.fresh_server
def test_tools_builtin_exec_moved_to_the_background_loses_its_timeout():
    global server
    server.start()

    events = requests.get(server.make_url(f"/tools/tasks/events?conv_ids={BACKGROUND_CONV_ID}"), stream=True, timeout=30)
    call = server.make_stream_request("POST", "/tools", data={
        "tool": "exec_shell_command",
        "params": {"command": COMMAND_ENDING_AFTER_3_SECONDS, "timeout": 2},
        "stream": True,
    }, headers={"X-Conversation-Id": BACKGROUND_CONV_ID})
    exec_id = next(call)["exec_id"]

    res = server.make_request("POST", "/tools/tasks", data={"conv_id": BACKGROUND_CONV_ID, "from_exec_id": exec_id})
    assert res.status_code == 200, res.body
    wait_task_exited(events)

    output = server.make_request("GET", f"/tools/tasks/output?conv_id={BACKGROUND_CONV_ID}&id={exec_id}&from=0")
    assert "bye" in output.body["output"]
    assert "timed_out" not in output.body


def test_tools_builtin_cwd_header(tmp_path):
    global server
    server.start()

    headers = {"x-tool-cwd": str(tmp_path)}

    (tmp_path / "cwd.txt").write_text("cwd-content")
    res = call_tool("read_file", {"path": "cwd.txt"}, headers=headers)
    assert "cwd-content" in res["plain_text_response"]

    # exec_shell_command should also run with that directory as its working directory:
    # writing to a relative filename must land inside it
    marker_name = "llama_cpp_test_tools_builtin_cwd_marker.txt"
    call_tool("exec_shell_command", {"command": f"echo hello > {marker_name}"}, headers=headers)
    assert (tmp_path / marker_name).exists()


def _container_engine_unavailable_reason(engine: str) -> str | None:
    """None if `engine` can run the image these tests use, otherwise the reason it can't."""
    engine_bin = shutil.which(engine)
    if engine_bin is None:
        return f"{engine} is not installed"
    try:
        # a daemon that answers `info` still cannot run a linux image when it serves windows
        # containers, so probe the image itself, which also pulls it before the tests
        subprocess.run([engine_bin, "run", "--rm", CONTAINER_IMAGE, "true"], capture_output=True, timeout=60, check=True)
    except Exception as e:
        return f"{engine} cannot run {CONTAINER_IMAGE}: {e}"
    return None


@pytest.fixture(params=["docker", "podman"])
def container_engine(request):
    engine = request.param
    reason = _container_engine_unavailable_reason(engine)
    if reason is not None:
        pytest.skip(reason)  # ty: ignore[too-many-positional-arguments, invalid-argument-type]
    return engine


@pytest.fixture
def container_id(container_engine: str):
    proc = subprocess.run(
        [container_engine, "run", "-d", "--rm", CONTAINER_IMAGE, "sleep", "300"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.skip(f"failed to start {container_engine} container: {proc.stderr.strip()}")  # ty: ignore[too-many-positional-arguments, invalid-argument-type]

    cid = proc.stdout.strip()
    try:
        yield cid
    finally:
        subprocess.run([container_engine, "rm", "-f", cid], capture_output=True)


def test_tools_builtin_runtime_header(container_engine: str, container_id: str):
    global server
    server.start()

    headers = {"x-tool-runtime": f"{container_engine}-container:{container_id}", "x-tool-cwd": "/tmp"}

    write_res = call_tool("write_file", {"path": "test.log", "content": "hello container\n"}, headers=headers)
    assert write_res["result"] == "file written successfully"

    read_res = call_tool("read_file", {"path": "test.log"}, headers=headers)
    assert read_res["plain_text_response"] == "hello container\n"

    exec_res = call_tool("exec_shell_command", {"command": "cat test.log"}, headers=headers)
    assert "hello container" in exec_res["plain_text_response"]


@pytest.mark.fresh_server
def test_tools_builtin_runtime_header_refused_with_configured_runtime(container_engine: str, container_id: str):
    global server
    server.server_tools_runtime = f"{container_engine}-container:{container_id}"
    server.start()

    res = call_tool("exec_shell_command", {"command": "echo sandboxed"})
    assert "sandboxed" in res["plain_text_response"]

    for runtime in ["ssh:user@internal-host", f"{container_engine}-container:other", server.server_tools_runtime]:
        res = server.make_request("POST", "/tools",
                                  data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                                  headers={"x-tool-runtime": runtime})
        assert res.status_code == 403, res.body


def test_tools_builtin_runtime_header_unknown_scheme():
    global server
    server.start()

    # an unknown runtime must fail, never silently fall back to running on the host
    res = server.make_request("POST", "/tools",
                              data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                              headers={"x-tool-runtime": "fake:does-not-exist"})
    assert res.status_code == 500, res.body
    assert "unknown tool runtime" in str(res.body)


def test_tools_builtin_runtime_header_rejects_ssh_option_injection():
    global server
    server.start()

    # ssh reads options from its argv, so a target starting with '-' must be rejected
    res = server.make_request("POST", "/tools",
                              data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                              headers={"x-tool-runtime": "ssh:-oProxyCommand=touch /tmp/pwned"})
    assert res.status_code == 500, res.body
    assert "invalid ssh target" in str(res.body)


@pytest.mark.parametrize("engine", ["docker", "podman"])
def test_tools_builtin_runtime_header_rejects_container_option_injection(engine: str):
    global server
    server.start()

    # the container id lands on the `<engine> exec` command line, so an id that looks
    # like an option must be rejected
    res = server.make_request("POST", "/tools",
                              data={"tool": "exec_shell_command", "params": {"command": "echo hi"}},
                              headers={"x-tool-runtime": f"{engine}-container:--privileged"})
    assert res.status_code == 500, res.body
    assert "invalid container id" in str(res.body)


@pytest.mark.fresh_server
def test_tools_builtin_docker_runtime_cleans_up_spawned_container():
    # docker-only: this reads the container hostname to get the spawned id, which only docker
    # sets to the short id. podman is covered by the attach path above
    reason = _container_engine_unavailable_reason("docker")
    if reason is not None:
        pytest.skip(reason)  # ty: ignore[too-many-positional-arguments, invalid-argument-type]

    global server
    server.server_tools_runtime = f"docker:{CONTAINER_IMAGE}"
    server.start()

    # exec_shell_command runs inside the container spawned for --tools-runtime; docker sets
    # the container's hostname to its own short id, so this also tells us which one to check
    res = call_tool("exec_shell_command", {"command": "hostname"})
    container_id = res["plain_text_response"].splitlines()[0].strip()
    assert len(container_id) >= 8, res

    running = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", container_id],
        capture_output=True, text=True,
    )
    assert running.returncode == 0 and running.stdout.strip() == "true", running.stderr

    server.stop()

    # a clean server shutdown must stop and remove the container it spawned (it runs with --rm),
    # not leave it behind as an abandoned child
    leftover = subprocess.run(["docker", "inspect", container_id], capture_output=True, text=True)
    assert leftover.returncode != 0, f"container {container_id} was not cleaned up after server exit"


def test_tools_builtin_edit_file_rejects_overlapping_edits(tmp_path):
    global server
    server.start()

    log_path = str(tmp_path / "test.log")
    try:
        call_tool("write_file", {"path": log_path, "content": "line1\nline2\n"})
        err = call_tool_expect_error("edit_file", {
            "path": log_path,
            "edits": [
                {"old_text": "line1\nline2", "new_text": "a"},
                {"old_text": "line2", "new_text": "b"},
            ],
        })
        assert "overlap" in err
    finally:
        if os.path.exists(log_path):
            os.remove(log_path)


def test_tools_builtin_file_glob_search_type_dir(tmp_path):
    global server
    server.start()

    (tmp_path / "project-alpha" / "src").mkdir(parents=True)
    (tmp_path / "project-alpha" / "README.md").write_text("alpha")
    (tmp_path / "project-alpha" / "src" / "main.cpp").write_text("int main() {}")
    (tmp_path / "project-beta").mkdir()
    (tmp_path / "project-beta" / "notes.txt").write_text("beta")

    res = call_tool("file_glob_search", {"path": str(tmp_path), "type": "dir"})
    text = res["plain_text_response"]
    assert "project-alpha/" in text
    assert "project-beta/" in text
    assert "project-alpha/src/" in text
    assert "README.md" not in text
    types = {e["path"]: e["type"] for e in res["entries"]}
    assert types["project-alpha"] == "dir"
    assert types["project-alpha/src"] == "dir"

    res_all = call_tool("file_glob_search", {"path": str(tmp_path), "type": "all", "include": "*proj*"})
    paths = [e["path"] for e in res_all["entries"]]
    assert "project-alpha" in paths
    assert "project-beta" in paths


def test_tools_builtin_search_non_ascii_names_in_git(tmp_path):
    global server
    server.start()

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name in ("caf\u00e9.txt", "plain.txt"):
        (tmp_path / name).write_text("match\n")

    res = call_tool("file_glob_search", {"path": str(tmp_path), "include": "**"})
    assert "caf\u00e9.txt" in res["plain_text_response"]
    assert "Total matches: 2" in res["plain_text_response"]
    res = call_tool("grep_search", {"path": str(tmp_path), "pattern": "match"})
    assert "caf\u00e9.txt" in res["plain_text_response"]


def test_tools_builtin_search_merge_conflict(tmp_path):
    global server
    server.start()

    def git(*args, check=True):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=test", "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false", *args], check=check)

    path = tmp_path / "f.txt"
    git("init", "-q")
    for branch, content in [("base", "base\n"), ("ours", "ours needle\n"), ("theirs", "theirs needle\n")]:
        git("checkout", "-q", "-b", branch, *(["base"] if branch == "theirs" else []))
        path.write_text(content)
        git("add", "f.txt")
        git("commit", "-q", "-m", branch)
    git("merge", "-q", "ours", check=False)
    assert "<<<<<<<" in path.read_text()

    res = call_tool("file_glob_search", {"path": str(tmp_path)})
    assert [e["path"] for e in res["entries"]] == ["f.txt"]
    res = call_tool("grep_search", {"path": str(tmp_path), "pattern": "needle"})
    assert "Total matches: 2" in res["plain_text_response"]


def test_tools_builtin_file_glob_search_max_depth_and_limit(tmp_path):
    global server
    server.start()

    (tmp_path / "a" / "b" / "c").mkdir(parents=True)
    (tmp_path / "top.txt").write_text("top")
    (tmp_path / "a" / "mid.txt").write_text("mid")
    (tmp_path / "a" / "b" / "deep.txt").write_text("deep")

    res = call_tool("file_glob_search", {"path": str(tmp_path), "max_depth": 1})
    assert "top.txt" in res["plain_text_response"]
    assert "mid.txt" not in res["plain_text_response"]

    res = call_tool("file_glob_search", {"path": str(tmp_path), "max_depth": 2})
    assert "mid.txt" in res["plain_text_response"]
    assert "deep.txt" not in res["plain_text_response"]

    res = call_tool("file_glob_search", {"path": str(tmp_path), "limit": 1})
    assert len(res["entries"]) == 1
    assert "Total matches: 3" in res["plain_text_response"]


def test_tools_builtin_file_glob_search_junk_dirs(tmp_path):
    global server
    server.start()

    (tmp_path / "build" / "nested").mkdir(parents=True)
    (tmp_path / "build" / "artifact.txt").write_text("built")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.cpp").write_text("int main() {}")

    # a junk directory stays selectable as a working directory
    res = call_tool("file_glob_search", {"path": str(tmp_path), "type": "dir", "max_depth": 1})
    assert "build" in [e["path"] for e in res["entries"]]

    # but it is never walked, so nothing inside it shows up
    res = call_tool("file_glob_search", {"path": str(tmp_path), "type": "all"})
    paths = [e["path"] for e in res["entries"]]
    assert "src/main.cpp" in paths
    assert "build/artifact.txt" not in paths
    assert "build/nested" not in paths


def test_tools_builtin_file_glob_search_rejects_invalid_type(tmp_path):
    global server
    server.start()

    err = call_tool_expect_error("file_glob_search", {"path": str(tmp_path), "type": "bogus"})
    assert "invalid type" in err


def test_tools_builtin_cwd_header_overrides_model_param(tmp_path):
    global server
    server.start()

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "marker.txt").write_text("marker")

    # a model-provided "cwd" in the params is overridden by the x-tool-cwd header
    res = call_tool("read_file", {"path": "marker.txt", "cwd": "/definitely/not/a/real/path"},
                    headers={"x-tool-cwd": str(workdir)})
    assert "marker" in res["plain_text_response"]


def test_tools_builtin_cwd_relative_paths(tmp_path):
    global server
    server.start()

    workdir = tmp_path / "workdir"
    workdir.mkdir()
    (workdir / "rel.txt").write_text("relative-content")

    headers = {"x-tool-cwd": str(workdir)}

    # relative paths in file tools resolve against the header cwd
    res = call_tool("read_file", {"path": "rel.txt"}, headers=headers)
    assert "relative-content" in res["plain_text_response"]

    res = call_tool("write_file", {"path": "sub/out.txt", "content": "written"}, headers=headers)
    assert (workdir / "sub" / "out.txt").read_text() == "written"

    res = call_tool("file_glob_search", {"path": ".", "include": "*.txt"}, headers=headers)
    assert "rel.txt" in res["plain_text_response"]

    # absolute paths are unaffected by the cwd
    other = tmp_path / "other"
    other.mkdir()
    (other / "abs.txt").write_text("absolute-content")
    res = call_tool("read_file", {"path": str(other / "abs.txt")}, headers=headers)
    assert "absolute-content" in res["plain_text_response"]
