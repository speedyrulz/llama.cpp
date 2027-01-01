"""Test that the tools return 0 only on success and print the reason of an error.

The ctest target sets the variables. To run it by hand:
    LLAMA_BIN_DIR=build/bin LLAMA_TEST_MODEL=model.gguf python -m unittest discover -s tests -p 'test_tool_exit_codes.py' -v
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import tempfile
import unittest

BIN_DIR = Path(os.environ.get("LLAMA_BIN_DIR", "build/bin")).resolve()
MODEL   = os.environ.get("LLAMA_TEST_MODEL", "")
TEXT    = "Once upon a time there was a little girl who liked to play in the park. " * 30


@unittest.skipUnless(os.path.isfile(MODEL), "LLAMA_TEST_MODEL is not set")
class TestExitCodes(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.text = self.tmp / "text.txt"
        self.text.write_text(TEXT)
        self.short = self.tmp / "short.txt"
        self.short.write_text("one line\n")

    def run_tool(self, tool, *args, stdin=""):
        exe = BIN_DIR / (tool + (".exe" if os.name == "nt" else ""))
        if not exe.is_file():
            self.skipTest(f"{tool} is not built")
        res = subprocess.run([str(exe), *map(str, args)], input=stdin.encode(), timeout=300,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return res.returncode, res.stdout.decode("utf-8", errors="replace")

    def check(self, code, text, tool, *args, stdin=""):
        res, out = self.run_tool(tool, *args, stdin=stdin)
        self.assertEqual(res, code, out)
        self.assertIn(text, out)
        return out

    def run_cli(self, *args, stdin=""):
        return self.run_tool("llama-cli", "-m", MODEL, "-c", 128, "-n", 4, "--log-colors", "off", *args, stdin=stdin)

    @unittest.skipIf(os.name == "nt", "the log is not flushed at exit on Windows")
    def test_error_is_printed(self):
        for _ in range(20):
            self.check(1, "missing.gguf", "llama-tokenize", "-m", self.tmp / "missing.gguf", "-p", "hi")

    def test_cli_read_bad_path(self):
        # a directory and a name that is too long
        code, out = self.run_cli(stdin=f"/read {self.tmp}\n/read {'a' * 5000}\nhello\n/exit\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("cannot be opened"), 2, out)
        self.assertEqual(out.count("Generation:"), 1, out)

    def test_cli_failed_request(self):
        code, out = self.run_cli(stdin=f"{TEXT}\nhello\n/exit\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("Error: request ("), 1, out)
        self.assertEqual(out.count("Generation:"), 1, out)

        # the failed message is gone, so /regen repeats the answer before it
        code, out = self.run_cli(stdin=f"hello\n{TEXT}\n/regen\n/exit\n")
        self.assertEqual(code, 0, out)
        self.assertEqual(out.count("Error: request ("), 1, out)
        self.assertEqual(out.count("Generation:"), 2, out)

        code, out = self.run_cli("-st", "-f", self.text)
        self.assertEqual(code, 1, out)
        self.assertIn("exceeds the available context size", out)

    def test_cli_missing_image(self):
        code, out = self.run_cli("-st", "-p", "hi", "--image", self.tmp / "nofile.png")
        self.assertEqual(code, 1, out)
        self.assertIn("cannot be opened", out)
        self.assertNotIn("Generation:", out)

    def test_bad_grammar(self):
        for tool in ("llama-completion", "llama-cli"):
            self.check(1, "failed to parse grammar", tool, "-m", MODEL, "-st", "-p", "hi", "-n", 4, "--grammar", "root ::= (")

    def test_imatrix(self):
        im = self.tmp / "im.gguf"
        self.check(0, "", "llama-imatrix", "-m", MODEL, "-f", self.text, "-c", 128, "-o", im)
        self.check(0, "", "llama-imatrix", "-m", MODEL, "--in-file", im, "-o", self.tmp / "im2.gguf")
        for fmt in ("gguf", "dat"):
            self.check(1, "failed to write", "llama-imatrix", "-m", MODEL, "--in-file", im, "-o", self.tmp / "nodir" / "im", "--output-format", fmt)
        self.check(1, "failed to write", "llama-imatrix", "-m", MODEL, "-f", self.text, "-c", 128, "-o", self.tmp / "nodir" / "im.gguf")
        self.check(1, "missing imatrix metadata", "llama-imatrix", "-m", MODEL, "--in-file", MODEL, "-o", self.tmp / "im3.gguf")
        self.assertFalse((self.tmp / "im3.gguf").exists())

    def test_perplexity(self):
        logits = self.tmp / "logits.bin"
        args = ("llama-perplexity", "-m", MODEL, "-c", 128)
        self.check(0, "Final estimate", *args, "-f", self.text)
        self.check(0, "Final estimate", *args, "-f", self.text, "--save-all-logits", logits)
        self.check(0, "Same top p", *args, "-f", self.text, "--kl-divergence", "--kl-divergence-base", logits)

        cut = self.tmp / "cut.bin"
        cut.write_bytes(logits.read_bytes()[:-100])
        self.check(1, "failed reading log-probs", *args, "-f", self.text, "--kl-divergence", "--kl-divergence-base", cut)
        self.check(1, "failed to open", *args, "-f", self.text, "--kl-divergence", "--kl-divergence-base", self.tmp / "nofile")
        self.check(1, "failed to open", *args, "-f", self.text, "--save-all-logits", self.tmp / "nodir" / "x")
        self.check(1, "you need at least", *args, "-f", self.short)
        for task in ("hellaswag", "winogrande", "multiple-choice"):
            self.check(1, "", *args, "-f", self.short, "--" + task)
        if os.path.exists("/dev/full"):
            self.check(1, "failed to write", *args, "-f", self.text, "--save-all-logits", "/dev/full")

    def test_perplexity_few_tasks(self):
        # fewer tasks than the statistics need is not an error
        tasks = self.tmp / "winogrande.csv"
        tasks.write_text("0,Tom was taller than Bob so _ hit the door.,Tom,Bob,1\n" * 2)
        self.check(0, "", "llama-perplexity", "-m", MODEL, "-c", 128, "-f", tasks, "--winogrande")

    def test_results(self):
        args = ("llama-results", "-m", MODEL, "-p", "hi")
        self.check(0, "", *args, "-o", self.tmp / "r.gguf")
        self.check(0, "OK", *args, "-o", self.tmp / "r.gguf", "--check")
        self.check(1, "failed to load results", *args, "-o", self.tmp / "nofile", "--check")
        self.check(1, "failed to load results", *args, "-o", MODEL, "--check")
        self.check(1, "failed to write results", *args, "-o", self.tmp / "nodir" / "r.gguf")

    def test_lookup(self):
        cache = self.tmp / "cache.bin"
        args = ("llama-lookup-create", "-m", MODEL, "-p", TEXT[:200])
        self.check(1, "-lcs", *args)
        self.check(1, "failed to write", *args, "-lcs", self.tmp / "nodir" / "x")
        self.check(0, "", *args, "-lcs", cache)
        self.check(0, "", "llama-lookup-merge", cache, cache, self.tmp / "merged.bin")
        self.assertEqual((self.tmp / "merged.bin").stat().st_size, cache.stat().st_size)
        self.check(1, "failed to write", "llama-lookup-merge", cache, cache, self.tmp / "nodir" / "x")

        # the text is already there, so a dynamic cache that is not written is only reported
        args = ("llama-lookup", "-m", MODEL, "-p", TEXT[:200], "-n", 8, "-c", 128)
        self.check(0, "failed to write dynamic lookup cache", *args, "-lcd", self.tmp / "nodir" / "x")
        self.assertNotIn("failed to write", self.check(0, "", *args))

    def test_bench_token_file(self):
        for path in (self.tmp, "a" * 5000):
            self.check(1, "failed to read token file", "llama-bench", "-m", MODEL, "--token-file", path, "-p", 8, "-n", 4, "-r", 1)

    def test_rpc_server(self):
        for args in (("-p", "abc"), ("-t", "abc"), ("-p", "99999")):
            self.check(1, "Invalid parameters", "ggml-rpc-server", *args)
        self.check(1, "unknown argument", "ggml-rpc-server", "--nope")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            self.check(1, "Failed to create server socket", "ggml-rpc-server", "-p", sock.getsockname()[1])


if __name__ == "__main__":
    unittest.main()
