"""GGUF 元数据解析、分片过滤、_build_args 与 mmproj 自动检测测试。"""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app import llama_cpp, llama_models


def _str(v: str) -> bytes:
    b = v.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _u32(v: int) -> bytes:
    return struct.pack("<I", v)


def _u64(v: int) -> bytes:
    return struct.pack("<Q", v)


def _gguf_bytes(pairs, version: int = 3) -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<I", version)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", len(pairs))
    for key, vt, payload in pairs:
        kb = key.encode("utf-8")
        out += struct.pack("<Q", len(kb)) + kb
        out += struct.pack("<I", vt)
        out += payload
    return bytes(out)


class TestExtractModelInfo(unittest.TestCase):
    def test_arch_prefix_and_fallback(self):
        info = llama_models._extract_model_info({
            "general.architecture": "qwen2",
            "qwen2.context_length": 131072,
            "qwen2.block_count": 80,
            "qwen2.expert_count": 64,
        })
        self.assertEqual(info, {"ctx": 131072, "layers": 80, "experts": 64, "nextn": 0, "moe": True})

        fb = llama_models._extract_model_info({
            "general.architecture": "llama",
            "llama.context_length": 8192,
            "llama.block_count": 32,
        })
        self.assertEqual((fb["ctx"], fb["layers"], fb["moe"]), (8192, 32, False))

    def test_edge_values_and_non_moe(self):
        for meta in (
            {},
            {"general.architecture": "qwen2", "qwen2.expert_count": 1},
            {"llama.expert_count": 0},
            {"general.architecture": "llama", "llama.context_length": "很多"},
            {"general.architecture": "llama", "llama.context_length": [32768]},
        ):
            info = llama_models._extract_model_info(meta)
            self.assertFalse(info["moe"])
            self.assertEqual(info["ctx"], 0)


class TestReadGgufMeta(unittest.TestCase):
    def test_full_kv_array_and_uint64(self):
        data = _gguf_bytes([
            ("general.name", 8, _str("TestMoE")),
            ("test.array", 9, _u32(4) + _u64(2) + _u32(1) + _u32(2)),
            ("llama.expert_count", 10, _u64(8)),
            ("llama.expert_used_count", 4, _u32(2)),
            ("llama.context_length", 4, _u32(32768)),
            ("llama.block_count", 4, _u32(64)),
        ])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "moe.gguf"
            p.write_bytes(data)
            meta = llama_models._read_gguf_meta(p)
        self.assertEqual(meta["general.name"], "TestMoE")
        self.assertEqual(meta["test.array"], [1, 2])
        self.assertEqual((meta["llama.expert_count"], meta["llama.context_length"], meta["llama.block_count"]),
                         (8, 32768, 64))

    def test_invalid_truncated_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            bad_magic = Path(td) / "x.gguf"
            bad_magic.write_bytes(b"GGUX" + b"\x00" * 64)
            self.assertEqual(llama_models._read_gguf_meta(bad_magic), {})

            bad_ver = Path(td) / "ver.gguf"
            bad_ver.write_bytes(_gguf_bytes([("general.architecture", 8, _str("qwen2"))], version=5))
            self.assertEqual(llama_models._read_gguf_meta(bad_ver), {})

            trunc = bytearray(_gguf_bytes([("general.name", 8, _str("x"))]))
            struct.pack_into("<Q", trunc, 16, 5)
            tp = Path(td) / "t.gguf"
            tp.write_bytes(bytes(trunc))
            self.assertEqual(llama_models._read_gguf_meta(tp).get("general.name"), "x")

        self.assertEqual(llama_models._read_gguf_meta(Path("N:/不存在的文件.gguf")), {})


class TestScanModelsShards(unittest.TestCase):
    def setUp(self):
        p = mock.patch("gui_app.llama_models._save_scan_cache")
        p.start()
        self.addCleanup(p.stop)

    def test_first_shard_helper(self):
        for name in ("model.gguf", "model-q4_K_M.gguf", "model-00001-of-00003.gguf"):
            self.assertTrue(llama_models._is_first_shard(name))
        for name in ("model-00002-of-00003.gguf", "model-00010-of-00010.gguf"):
            self.assertFalse(llama_models._is_first_shard(name))

    def test_shards_arch_keys_and_mmproj_excluded(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "model-00001-of-00002.gguf").write_bytes(_gguf_bytes([
                ("general.architecture", 8, _str("deepseek2")),
                ("deepseek2.context_length", 4, _u32(163840)),
                ("deepseek2.block_count", 4, _u32(61)),
                ("deepseek2.expert_count", 4, _u32(256)),
            ]))
            (Path(td) / "model-00002-of-00002.gguf").write_bytes(_gguf_bytes([("general.name", 8, _str("s2"))]))
            (Path(td) / "plain.gguf").write_bytes(_gguf_bytes([("general.name", 8, _str("x"))]))
            (Path(td) / "vision.mmproj-Q4_K_M.gguf").write_bytes(_gguf_bytes([("general.name", 8, _str("p"))]))
            models = llama_models.scan_models(Path(td))
        by_name = {m["name"]: m for m in models}
        self.assertEqual(set(by_name), {"model.gguf", "plain.gguf"})
        self.assertEqual((by_name["model.gguf"]["ctx"], by_name["model.gguf"]["layers"],
                          by_name["model.gguf"]["moe"], by_name["model.gguf"]["expert_count"]),
                         (163840, 61, True, 256))
        self.assertEqual((by_name["plain.gguf"]["ctx"], by_name["plain.gguf"]["layers"],
                          by_name["plain.gguf"]["moe"]), (0, 0, False))


class TestBuildArgs(unittest.TestCase):
    def test_moe_and_kv_flags(self):
        base = llama_cpp._build_args(Path("m.gguf"), {})
        for absent in ("--n-cpu-moe", "--moe-cache-mib", "--cache-type-k", "--image-min-tokens", "--mmproj"):
            self.assertNotIn(absent, base)
        self.assertIn("--kv-unified", base)

        args = llama_cpp._build_args(Path("m.gguf"), {
            "n_cpu_moe": 16,
            "moe_cache_mib": 1024,
            "kv_quant": "Q8_0",
            "kv_preset": "no_kv_unified",
            "image_min_tokens": "70",
            "image_max_tokens": "140",
            "extra_args": [["-ts", "1,2"], ["--temp", "0.7"]],
        })
        self.assertEqual(args[args.index("--n-cpu-moe") + 1], "16")
        self.assertEqual(args[args.index("--moe-cache-mib") + 1], "1024")
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
        self.assertIn("--no-kv-unified", args)
        self.assertEqual(args[args.index("--image-min-tokens") + 1], "70")
        self.assertEqual(args[args.index("--image-max-tokens") + 1], "140")
        self.assertEqual(args[args.index("-ts") + 1], "1,2")
        self.assertEqual(args[args.index("--temp") + 1], "0.7")

    def test_load_mode_and_invalid_tokens(self):
        self.assertEqual(llama_cpp._build_args(Path("m.gguf"), {})[
            llama_cpp._build_args(Path("m.gguf"), {}).index("--load-mode") + 1], "none")
        for val, want in (("", None), ("MLOCK", "mlock"), ("mmap+mlock", "mmap+mlock"), ("bogus", None)):
            args = llama_cpp._build_args(Path("m.gguf"), {"load_mode": val})
            if want is None:
                self.assertNotIn("--load-mode", args)
            else:
                self.assertEqual(args[args.index("--load-mode") + 1], want)
        bad = llama_cpp._build_args(Path("m.gguf"), {"image_min_tokens": "abc", "image_max_tokens": "1e3"})
        self.assertNotIn("--image-min-tokens", bad)
        self.assertNotIn("--image-max-tokens", bad)

    def test_mmproj_cpu_offload(self):
        self.assertNotIn("--no-mmproj-offload", llama_cpp._build_args(Path("m.gguf"), {"no_mmproj_offload": True}))
        self.assertNotIn("--no-mmproj-offload", llama_cpp._build_args(Path("m.gguf"), {"mmproj": "C:/p.gguf"}))
        both = llama_cpp._build_args(Path("m.gguf"), {"mmproj": "C:/p.gguf", "no_mmproj_offload": True})
        self.assertIn("--mmproj", both)
        self.assertIn("--no-mmproj-offload", both)


class TestLaunchMmprojAuto(unittest.TestCase):
    def setUp(self):
        self.proc = mock.MagicMock(pid=4321)
        self.proc.poll.return_value = None
        self._patches = [
            mock.patch("pathlib.Path.is_file", return_value=True),
            mock.patch("gui_app.llama_cpp.subprocess.Popen", return_value=self.proc),
            mock.patch("gui_app.llama_cpp.register_subprocess"),
            mock.patch("gui_app.llama_cpp.unregister_subprocess"),
            mock.patch("gui_app.llama_cpp._wait_for_health", return_value=True),
            mock.patch("gui_app.llama_cpp._reader_thread"),
            mock.patch("gui_app.llama_cpp._port_in_use", return_value=False),
            mock.patch("gui_app.config_store.update_llama_config"),
        ]
        for p in self._patches:
            p.start()
        self.addCleanup(self._stop_patches)

    def _stop_patches(self):
        for p in self._patches:
            p.stop()
        llama_cpp._llama_proc = None

    def _launch_cmd(self, params):
        llama_cpp._llama_proc = None
        llama_cpp._llama_state.update({"running": False, "starting": False, "launch_failed": None})
        r = llama_cpp.launch("C:/models/llama.gguf", params, log_fn=lambda m: None)
        self.assertTrue(r["ok"], r.get("error"))
        return llama_cpp.subprocess.Popen.call_args[0][0]

    def test_auto_detect_when_unset(self):
        with mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=["C:/models/mmproj-qwen2.5vl.gguf"]) as sc, \
             mock.patch("gui_app.llama_cpp.pick_mmproj", return_value="C:/models/mmproj-qwen2.5vl.gguf") as pk:
            cmd = self._launch_cmd({})
        sc.assert_called_once()
        pk.assert_called_once()
        self.assertEqual(cmd[cmd.index("--mmproj") + 1], "C:/models/mmproj-qwen2.5vl.gguf")

    def test_disabled_explicit_and_missing(self):
        with mock.patch("gui_app.llama_cpp.scan_mmprojs") as sc:
            cmd = self._launch_cmd({"mmproj_auto": False})
            sc.assert_not_called()
            self.assertNotIn("--mmproj", cmd)

            cmd = self._launch_cmd({"mmproj": "C:/other.gguf", "mmproj_auto": True})
            sc.assert_not_called()
            self.assertEqual(cmd[cmd.index("--mmproj") + 1], "C:/other.gguf")

        with mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=[]):
            self.assertNotIn("--mmproj", self._launch_cmd({}))


if __name__ == "__main__":
    unittest.main()
