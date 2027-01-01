"""Test the llama-bench tables of scripts/compare-llama-bench.py; no GPU or model needed.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_compare_llama_bench.py' -v
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

ROW = {
    "build_commit": "aaaaaaaa", "build_number": 1, "cpu_info": "CPU", "gpu_info": "", "backends": "CPU", "model_filename": "m.gguf",
    "model_type": "llama", "model_size": 1000, "model_n_params": 1000, "n_batch": 2048, "n_ubatch": 512, "n_threads": 4,
    "cpu_mask": "0x0", "cpu_strict": False, "poll": 50, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "n_cpu_moe": 0,
    "split_mode": "layer", "main_gpu": 0, "no_kv_offload": False, "flash_attn": -1, "devices": "auto", "tensor_split": "0.00",
    "tensor_buft_overrides": "none", "load_mode": "auto", "lazy_mode": "auto", "embeddings": False, "no_op_offload": 0,
    "no_host": False, "repack": True, "fit_target": 0, "fit_min_ctx": 0, "n_prompt": 8, "n_gen": 0, "n_depth": 0,
    "test_time": "2027-01-01T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 50.0, "stddev_ts": 0.1,
}
NEW_FIELDS = ["devices", "lazy_mode", "no_op_offload", "no_host", "repack"]


@unittest.skipUnless(importlib.util.find_spec("git") and importlib.util.find_spec("tabulate"), "needs GitPython and tabulate")
class TestCompareLlamaBench(unittest.TestCase):
    def compare(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            res = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare-llama-bench.py"), "-i", str(path), "-b", "aaaaaaaa", "-c", "bbbbbbbb"],
                                 cwd=tmp, capture_output=True, text=True, check=True)
        return [[c.strip() for c in line.strip("|").split("|")] for line in res.stdout.splitlines() if line.startswith("|") and "pp8" in line]

    def test_other_settings_are_not_averaged(self):
        for field, value in (("devices", "CPU"), ("lazy_mode", "on"), ("no_op_offload", 1), ("no_host", True), ("repack", False)):
            with self.subTest(field=field):
                table = self.compare([ROW, {**ROW, field: value, "avg_ts": 100.0}, {**ROW, "build_commit": "bbbbbbbb"}])
                self.assertEqual([r[-3:] for r in table], [["50.00", "50.00", "1.00"]])

    def test_older_data(self):
        old = {k: v for k, v in ROW.items() if k not in NEW_FIELDS}
        table = self.compare([old, {**ROW, "build_commit": "bbbbbbbb"}])
        self.assertEqual([r[-1] for r in table], ["1.00"])

    def test_different_settings_are_shown(self):
        rows = [ROW, {**ROW, "repack": False, "avg_ts": 100.0}]
        table = self.compare(rows + [{**r, "build_commit": "bbbbbbbb"} for r in rows])
        self.assertEqual(sorted((r[-5], r[-1]) for r in table), [("No", "1.00"), ("Yes", "1.00")])


class TestFields(unittest.TestCase):
    def test_all_fields_are_known(self):
        bench = (ROOT / "tools" / "llama-bench" / "llama-bench.cpp").read_text(encoding="utf-8")
        lists = re.search(r"get_fields\(\) \{(.*?)return moe_fields", bench, re.S)
        assert lists is not None
        script = (ROOT / "scripts" / "compare-llama-bench.py").read_text(encoding="utf-8")
        known = re.search(r"LLAMA_BENCH_DB_FIELDS = \[(.*?)\]", script, re.S)
        assert known is not None
        fields = set(re.findall(r'"(\w+)"', lists.group(1)))
        self.assertIn("repack", fields)
        self.assertEqual(fields - set(re.findall(r'"(\w+)"', known.group(1))), set())


if __name__ == "__main__":
    unittest.main()
