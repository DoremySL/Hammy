"""可插拔模块（llama/语音转写/tagger）测试。"""
import json
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest

from gui_app.config_store import _default_config, _tagger_defaults, _transcribe_defaults
from gui_app.llama_integration import llama_settle as _llama_settle


def _cfg(**over):
    c = _default_config()
    c["experimental"].update(over)
    return c


def _redirect_workspace_files(ws_dir):
    from gui_app import config_store, transcribe_service, workspace_paths
    from gui_app.api_mixins import experimental
    config_file = ws_dir / "config.json"
    tagger_file = ws_dir / "tagger" / "config.json"
    tagger_db = ws_dir / "tagger" / "tagger.db"
    transcribe_file = ws_dir / "transcribe" / "config.json"
    transcribe_db = ws_dir / "transcribe" / "transcribe.db"
    transcribe_srt = ws_dir / "transcribe" / "srt"
    llama_file = ws_dir / "llama" / "config.json"
    mcfgs_file = ws_dir / "llama" / "model_configs.json"
    scan_cache = ws_dir / "llama" / "scan_cache.json"
    patchers = [
        mock.patch.object(config_store, "CONFIG_FILE", config_file),
        mock.patch.object(config_store, "TAGGER_CONFIG_FILE", tagger_file),
        mock.patch.object(config_store, "TRANSCRIBE_CONFIG_FILE", transcribe_file),
        mock.patch.object(config_store, "LLAMA_CONFIG_FILE", llama_file),
        mock.patch.object(config_store, "LLAMA_MODEL_CONFIGS_FILE", mcfgs_file),
        mock.patch.object(transcribe_service, "TRANSCRIBE_SRT_DIR", transcribe_srt),
        mock.patch.object(experimental, "LLAMA_CONFIG_FILE", llama_file),
        mock.patch.object(workspace_paths, "TAGGER_CONFIG_FILE", tagger_file),
        mock.patch.object(workspace_paths, "TAGGER_DB_FILE", tagger_db),
        mock.patch.object(workspace_paths, "TRANSCRIBE_CONFIG_FILE", transcribe_file),
        mock.patch.object(workspace_paths, "TRANSCRIBE_DB_FILE", transcribe_db),
        mock.patch.object(workspace_paths, "TRANSCRIBE_SRT_DIR", transcribe_srt),
        mock.patch.object(workspace_paths, "LLAMA_SCAN_CACHE_FILE", scan_cache),
    ]
    paths = {
        "config": config_file, "tagger": tagger_file, "tagger_db": tagger_db,
        "transcribe": transcribe_file, "transcribe_db": transcribe_db,
        "transcribe_srt": transcribe_srt, "llama": llama_file, "mcfgs": mcfgs_file,
        "scan_cache": scan_cache,
    }
    return patchers, paths


class _WorkspaceTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        patchers, self.paths = _redirect_workspace_files(Path(self._tmp.name))
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)

    def _write(self, key, data):
        p = self.paths[key]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class TestLlamaSettle(unittest.TestCase):
    def test_starting_settles_to_ready(self):
        statuses = iter([
            {"running": True, "starting": True, "launch_failed": None},
            {"running": True, "starting": False, "launch_failed": None},
        ])
        with mock.patch("gui_app.llama_cpp.get_status", side_effect=lambda: next(statuses)):
            self.assertTrue(_llama_settle(threading.Event()))

    def test_launch_failed_and_stopped_return_false(self):
        with mock.patch("gui_app.llama_cpp.get_status",
                        return_value={"running": False, "starting": False, "launch_failed": "boom"}):
            self.assertFalse(_llama_settle(threading.Event()))
        stop = threading.Event()
        stop.set()
        self.assertFalse(_llama_settle(stop))


class TestTranscribeVideosProbe(unittest.TestCase):
    def test_probe_filter_keeps_order(self):
        from gui_app import transcribe_service
        probes = {"C:/a.mp4": {"has_audio": True},
                  "C:/b.mp4": {"has_audio": False},
                  "C:/c.mp4": {}}
        batch = {"ok": True, "per_video": [
            {"ok": True, "srt": "1\nx --> y\n第一段", "language": "ja"},
            {"ok": True, "srt": "1\nx --> y\n第三段", "language": "ja"},
        ]}
        with mock.patch("gui_app.discovery.probe_video", side_effect=lambda p: probes[p]), \
             mock.patch("gui_app.transcribe_cpp.get_current_model", return_value="m"), \
             mock.patch("gui_app.transcribe_cpp.run_transcription_batch", return_value=batch) as rb, \
             mock.patch.object(transcribe_service, "_save_transcribe_srt"):
            r = transcribe_service.transcribe_videos(
                ["v1", "v2", "v3"], ["C:/a.mp4", "C:/b.mp4", "C:/c.mp4"])
        self.assertEqual(rb.call_args[0][0], ["C:/a.mp4", "C:/c.mp4"])
        self.assertEqual(r["results"]["v1"]["srt"], "1\nx --> y\n第一段")
        self.assertEqual(r["results"]["v3"]["srt"], "1\nx --> y\n第三段")
        self.assertEqual(r["skipped_ids"], ["v2"])
        self.assertEqual((r["ok"], r["ok_count"], r["skipped"]), (True, 2, 1))

    def test_stop_during_probe_aborts(self):
        from gui_app import transcribe_service
        stop = threading.Event()
        stop.set()
        with mock.patch("gui_app.discovery.probe_video", return_value={"has_audio": True}), \
             mock.patch("gui_app.transcribe_cpp.run_transcription_batch") as rb, \
             mock.patch.object(transcribe_service, "gpu_stop_event", stop):
            r = transcribe_service.transcribe_videos(["v1"], ["C:/a.mp4"])
        self.assertFalse(r["ok"])
        self.assertEqual(r["error"], "已停止")
        rb.assert_not_called()


class TestSetEnabled(unittest.TestCase):
    def test_writes_when_installed_and_noop_when_absent(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        api = ExperimentalMixin()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        existing = Path(tmp.name)
        missing = existing / "absent"
        cases = [
            (api.set_tagger_enabled, "gui_app.tagger.TAGGER_DIR",
             "gui_app.api_mixins.experimental.update_tagger_config"),
            (api.set_transcribe_enabled, "gui_app.transcribe_cpp.TRANSCRIBE_DIR",
             "gui_app.api_mixins.experimental.update_transcribe_config"),
            (api.set_llama_enabled, "gui_app.llama_cpp.LLAMA_DIR",
             "gui_app.api_mixins.experimental.update_llama_config"),
        ]
        for setter, dir_attr, update_attr in cases:
            with mock.patch(dir_attr, existing), mock.patch(update_attr) as up:
                self.assertEqual(setter(True), {"ok": True, "enabled": True})
                cfg = {"enabled": False}
                self.assertIsNone(up.call_args[0][0](cfg))
                self.assertIs(cfg["enabled"], True)
            with mock.patch(dir_attr, missing), mock.patch(update_attr) as up:
                self.assertEqual(setter(False), {"ok": True, "enabled": False})
                up.assert_not_called()


class TestRemove(unittest.TestCase):
    def test_remove_tagger_and_transcribe_lifecycle(self):
        from gui_app.tagger import remove_tagger
        from gui_app.transcribe_cpp import remove_transcribe
        specs = [
            (remove_tagger, "gui_app.tagger.TAGGER_DIR", "gui_app.tagger.shutil.rmtree",
             "gui_app.workspace_paths.TAGGER_CONFIG_FILE"),
            (remove_transcribe, "gui_app.transcribe_cpp.TRANSCRIBE_DIR",
             "gui_app.transcribe_cpp.shutil.rmtree", "gui_app.workspace_paths.TRANSCRIBE_CONFIG_FILE"),
        ]
        for fn, dir_attr, rmtree_attr, cfg_attr in specs:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                inst, mod = base / "inst", base / "mod"
                inst.mkdir()
                mod.mkdir()
                with mock.patch(dir_attr, inst), mock.patch(cfg_attr, mod / "config.json"):
                    self.assertTrue(fn()["ok"])
                self.assertFalse(inst.exists())
                self.assertFalse(mod.exists())

                # 安装目录不存在时仍清理残留模块目录
                mod.mkdir()
                with mock.patch(dir_attr, inst), mock.patch(cfg_attr, mod / "config.json"):
                    self.assertTrue(fn()["ok"])
                self.assertFalse(mod.exists())

                # 删除安装目录失败时保留模块目录
                inst.mkdir()
                mod.mkdir()
                with mock.patch(dir_attr, inst), \
                     mock.patch(rmtree_attr, side_effect=OSError("拒绝访问")), \
                     mock.patch(cfg_attr, mod / "config.json"):
                    self.assertFalse(fn()["ok"])
                self.assertTrue(inst.exists() and mod.exists())

    def test_remove_ragvec_resets_module_config(self):
        from gui_app import config_store
        from gui_app.ort_embedding import remove_ort_embedding
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            inst = base / "ort-embedding"
            inst.mkdir()
            cfg_file = base / "config.json"
            cfg_file.write_text(json.dumps(
                _cfg(rag_vec_enabled=True, rag_vec_device="gpu"),
                ensure_ascii=False), encoding="utf-8")
            with mock.patch("gui_app.ort_embedding.ORT_DIR", inst), \
                 mock.patch.object(config_store, "CONFIG_FILE", cfg_file):
                r = remove_ort_embedding()
            self.assertTrue(r["ok"])
            self.assertFalse(inst.exists())
            disk = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertFalse(disk["experimental"].get("rag_vec_enabled", False))
            self.assertEqual(disk["experimental"].get("rag_vec_device", ""), "")


class TestModuleConfigStore(_WorkspaceTestCase):
    def test_tagger_and_transcribe_roundtrip_and_corrupt_tolerance(self):
        from gui_app.config_store import (
            load_tagger_config, load_transcribe_config,
            update_tagger_config, update_transcribe_config,
        )
        cases = [
            ("tagger", _tagger_defaults, load_tagger_config, update_tagger_config,
             {"enabled": True, "threshold": 0.75}),
            ("transcribe", _transcribe_defaults, load_transcribe_config, update_transcribe_config,
             {"enabled": True, "workers": 3, "max_chars": 1200}),
        ]
        for key, defaults_fn, load_fn, update_fn, patch in cases:
            self.assertEqual(load_fn(), defaults_fn())
            update_fn(lambda c, p=patch: c.update(p) or c)
            loaded = load_fn()
            for k, v in patch.items():
                self.assertEqual(loaded[k], v)
            for bad in ("{broken", '["not-dict"]'):
                self.paths[key].write_text(bad, encoding="utf-8")
                self.assertEqual(load_fn(), defaults_fn())
            update_fn(lambda c: c.update(enabled=True) or c)
            self.assertIs(load_fn()["enabled"], True)


class TestTaggerTagDelete(_WorkspaceTestCase):
    def _api(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        return ExperimentalMixin()

    def _seed(self):
        from gui_app.tagger import save_tag_results
        save_tag_results({
            "vid1": {"character_tags": [{"name": "hakurei_reimu", "score": 0.9}],
                     "ip_tags": [{"name": "touhou", "score": 0.95}],
                     "general_tags": [{"name": "1girl", "score": 0.8}],
                     "category": "2d"}})

    def test_delete_tag_and_char_ip_tracking(self):
        from gui_app.tagger import load_tagger_entry
        api = self._api()
        self._seed()
        r = api.delete_tagger_tag("vid1", "ip_tags", "touhou")
        self.assertTrue(r["ok"] and r["char_ip"])
        disk = load_tagger_entry("vid1")
        self.assertEqual(disk["ip_tags"], [])
        self.assertEqual(disk["category"], "2d")
        r2 = api.delete_tagger_tag("vid1", "character_tags", "hakurei_reimu")
        self.assertIs(r2["char_ip"], False)
        self.assertFalse(api.delete_tagger_tag("vid1", "tags", "x")["ok"])


class TestTaggerGeneralCount(_WorkspaceTestCase):
    _GENERAL = [{"name": f"gen_{i:02d}", "score": round(0.9 - i * 0.01, 2)} for i in range(20)]

    def _seed(self):
        from gui_app.tagger import save_tag_results
        save_tag_results({
            "vid1": {"character_tags": [{"name": "hakurei_reimu", "score": 0.9}],
                     "ip_tags": [{"name": "touhou", "score": 0.95}],
                     "general_tags": self._GENERAL,
                     "category": "2d"}})

    def test_slice_by_config_and_default_15(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        api = ExperimentalMixin()
        self._seed()
        with mock.patch("gui_app.tagger.load_term_library_map", return_value=None):
            self.assertEqual(len(api.get_tagger_tags("vid1")["general_tags"]), 15)
            self._write("tagger", {"enabled": True, "general_count": 5})
            d = api.get_tagger_tags("vid1")
            m = api.get_tagger_all_tags()
        expected = [f"gen_{i:02d}" for i in range(5)]
        self.assertEqual([t["name"] for t in d["general_tags"]], expected)
        self.assertEqual([n for n in m["vid1"] if n.startswith("gen_")], expected)


if __name__ == "__main__":
    unittest.main()
