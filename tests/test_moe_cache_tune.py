"""Test the choices of scripts/moe-cache-tune.py; no GPU or model needed.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_moe_cache_tune.py' -v
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "moe-cache-tune.py"
spec = importlib.util.spec_from_file_location("moe_cache_tune", SCRIPT)
assert spec is not None and spec.loader is not None
tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune)


def table(*tps):
    return {1024 * (i + 1): (0.0, t, t) for i, t in enumerate(tps)}


class TestChoose(unittest.TestCase):
    def test_default_is_the_largest(self):
        self.assertEqual(tune.choose(table(10.0, 20.0, 30.0)), 3072)
        self.assertEqual(tune.choose(table(10.0, 30.0, 20.0)), 3072)

    def test_smallest_within(self):
        pick = table(50.0, 94.0, 96.0, 100.0)
        self.assertEqual(tune.choose(pick, 5), 3072)
        self.assertEqual(tune.choose(pick, 6), 2048)
        self.assertEqual(tune.choose(pick, 0), 4096)

    def test_one_size(self):
        self.assertEqual(tune.choose(table(10.0), 5), 1024)

    def test_ties(self):
        self.assertEqual(tune.choose(table(10.0, 20.0, 20.0), 0), 2048)

    def test_not_monotonic(self):
        # the fastest size is not the largest, and the limit is from the fastest
        self.assertEqual(tune.choose(table(80.0, 100.0, 90.0), 5), 2048)
        self.assertEqual(tune.choose(table(96.0, 80.0, 100.0, 70.0), 5), 1024)


class TestArguments(unittest.TestCase):
    def run_main(self, *args):
        with mock.patch.object(tune, "tune") as run, mock.patch("sys.argv", ["moe-cache-tune.py", *args, "--", "llama-server"]):
            tune.main()
        return run.call_args.args[3:]

    def test_verify(self):
        self.assertEqual(self.run_main(), (None, False))
        self.assertEqual(self.run_main("--keep-within", "5"), (5.0, True))
        self.assertEqual(self.run_main("--keep-within", "5", "--no-verify"), (5.0, False))
        self.assertEqual(self.run_main("--verify"), (None, True))

    def test_bad_percent(self):
        for value in ("-1", "100", "nan", "x"):
            with self.subTest(value=value), mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                self.run_main("--keep-within", value)


class TestServer(unittest.TestCase):
    def run_server(self, cmd):
        """the arguments, the environment and the requests of one run"""
        requests = []

        def urlopen(req, timeout):
            requests.append(req)
            body = {"status": "ok", "default_generation_settings": {"n_ctx": 1024},
                    "timings": {"predicted_n": 8, "predicted_ms": 1.0, "predicted_per_second": 8.0, "prompt_per_second": 8.0}}
            return io.BytesIO(json.dumps(body).encode())

        proc = mock.Mock()
        proc.poll.return_value = None
        with tempfile.TemporaryDirectory() as out, mock.patch.object(tune.subprocess, "Popen", return_value=proc) as popen, \
                mock.patch.object(tune.urllib.request, "urlopen", urlopen), mock.patch.dict(os.environ, {"LLAMA_ARG_MOE_CACHE_FILE": "env.bin"}):
            tune.run_server(cmd, out, 64, 0.0, 8, 1, "1/1", lambda: None, trace=False)
        return popen.call_args.args[0], popen.call_args.kwargs["env"], requests

    def test_does_not_write_the_cache_file(self):
        args, env, _ = self.run_server(["llama-server", "--moe-cache-file", "prod.bin"])
        last = len(args) - 1 - args[::-1].index("--moe-cache-file")
        self.assertEqual(args[last + 1], "")
        self.assertNotIn("LLAMA_ARG_MOE_CACHE_FILE", env)
        # an older server does not know the argument
        self.assertNotIn("--moe-cache-file", self.run_server(["llama-server"])[0])

    def test_api_key(self):
        args, _, requests = self.run_server(["llama-server", "--api-key", "user-key"])
        last = len(args) - 1 - args[::-1].index("--api-key")
        self.assertNotEqual(args[last + 1], "user-key")
        for req in requests:
            if not req.full_url.endswith("/health"):
                self.assertEqual(req.get_header("Authorization"), f"Bearer {args[last + 1]}")


if __name__ == "__main__":
    unittest.main()
