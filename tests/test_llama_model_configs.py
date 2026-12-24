"""llama per-model 配置记忆 / 目录变更清理 / 模块文件存储测试。"""
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest

from gui_app import llama_cpp, llama_models
from gui_app.config_store import _default_config


def _cfg(**over):
    c = _default_config()
    c["experimental"].update(over)
    return c


def _model(path="C:/models/llama.gguf", **over):
    m = {"path": path, "name": "llama.gguf", "size_mb": 100.0, "mmprojs": [],
         "moe": False, "expert_count": 0, "ctx": 8192, "layers": 80}
    m.update(over)
    return m


def _redirect_workspace_files(ws_dir):
    from gui_app import config_store, workspace_paths
    config_file = ws_dir / "config.json"
    llama_dir = ws_dir / "llama"
    llama_dir.mkdir(parents=True, exist_ok=True)
    llama_file = llama_dir / "config.json"
    mcfgs_file = llama_dir / "model_configs.json"
    patchers = [
        mock.patch.object(config_store, "CONFIG_FILE", config_file),
        mock.patch.object(config_store, "LLAMA_CONFIG_FILE", llama_file),
        mock.patch.object(config_store, "LLAMA_MODEL_CONFIGS_FILE", mcfgs_file),
        mock.patch.object(workspace_paths, "LLAMA_SCAN_CACHE_FILE", llama_dir / "scan_cache.json"),
    ]
    return patchers, config_file, llama_file, mcfgs_file


class _FileStoreTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        patchers, self.config_file, self.llama_file, self.mcfgs_file = \
            _redirect_workspace_files(Path(self._tmp.name))
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)


class TestModelConfigUpdates(unittest.TestCase):
    def test_split_filters_global_keys_and_handles_moe(self):
        self.assertEqual(llama_cpp.model_config_updates({"host": "x"}), ("", {}))
        model, u = llama_cpp.model_config_updates({
            "model": "C:/m.gguf", "host": "0.0.0.0", "port": 11434, "ctx": 8192,
            "npredict": -1, "kv_preset": "kv_unified", "load_mode": "none",
            "no_mmproj_offload": False, "mmproj_auto": False, "n_cpu_moe": 0,
            "auto_run": True, "show_logs": False, "models_dir": "d",
            "last_model": "m", "enabled": True, "integrate": True,
        })
        self.assertEqual(model, "C:/m.gguf")
        self.assertEqual(u, {
            "host": "0.0.0.0", "port": 11434, "ctx": 8192, "npredict": -1,
            "kv_preset": "kv_unified", "load_mode": "none",
            "no_mmproj_offload": False, "mmproj_auto": False, "n_cpu_moe": None,
        })

    def test_n_cpu_moe_variants(self):
        self.assertEqual(llama_cpp.model_config_updates({"model": "m", "n_cpu_moe": 16})[1]["n_cpu_moe"], 16)
        for bad in (0, "", "abc"):
            self.assertIsNone(llama_cpp.model_config_updates({"model": "m", "n_cpu_moe": bad})[1]["n_cpu_moe"])


class TestApplyModelConfigs(unittest.TestCase):
    def setUp(self):
        self.mcfgs = {}
        p = mock.patch("gui_app.config_store.update_llama_model_configs",
                       side_effect=lambda m: m(self.mcfgs))
        p.start()
        self.addCleanup(p.stop)

    def test_apply_writes_updates_and_removes_zero_moe(self):
        self.assertFalse(llama_cpp.apply_model_configs({"host": "x"}))
        with mock.patch("gui_app.config_store.update_config") as uc:
            self.assertTrue(llama_cpp.apply_model_configs(
                {"model": "m", "host": "0.0.0.0", "port": 9999, "n_cpu_moe": 32}))
            uc.assert_not_called()
        self.assertEqual(self.mcfgs["m"], {"host": "0.0.0.0", "port": 9999, "n_cpu_moe": 32})
        llama_cpp.apply_model_configs({"model": "m", "n_cpu_moe": 0})
        self.assertNotIn("n_cpu_moe", self.mcfgs["m"])


class TestEnsureModelConfigs(unittest.TestCase):
    def setUp(self):
        self.llama_cfg = {"ngl": 100, "host": "0.0.0.0"}
        self.mcfgs = {}
        self.update_mock = mock.Mock(side_effect=lambda m: m(self.mcfgs))
        for p in (
            mock.patch("gui_app.config_store.load_llama_config", side_effect=lambda: self.llama_cfg),
            mock.patch("gui_app.config_store.load_llama_model_configs", side_effect=lambda: self.mcfgs),
            mock.patch("gui_app.config_store.update_llama_model_configs", new=self.update_mock),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_initializes_missing_and_preserves_existing(self):
        self.mcfgs["C:/a.gguf"] = {"host": "h", "ctx": 4096}
        mcfgs = llama_cpp.ensure_model_configs([_model("C:/a.gguf"), _model("C:/b.gguf")])
        self.assertEqual(mcfgs["C:/a.gguf"], {"host": "h", "ctx": 4096})
        b = mcfgs["C:/b.gguf"]
        self.assertEqual((b["ctx"], b["ngl"], b["host"]), (8192, "all", "127.0.0.1"))
        for k in ("n_cpu_moe", "layers", "model", "auto_run", "show_logs", "models_dir", "last_model"):
            self.assertNotIn(k, b)
        self.update_mock.assert_called_once()

    def test_idempotent_and_empty_noop(self):
        self.assertEqual(llama_cpp.ensure_model_configs([]), {})
        self.update_mock.assert_not_called()
        llama_cpp.ensure_model_configs([_model("C:/a.gguf", layers=0)])
        llama_cpp.ensure_model_configs([_model("C:/a.gguf", layers=0)])
        self.update_mock.assert_called_once()


class TestSetLlamaConfigPersists(unittest.TestCase):
    def setUp(self):
        self.llama_cfg = {}
        self.mcfgs = {}
        from gui_app.api_mixins.experimental import ExperimentalMixin
        self.api = ExperimentalMixin()
        for p in (
            mock.patch("gui_app.llama_integration.load_llama_config", side_effect=lambda: self.llama_cfg),
            mock.patch("gui_app.llama_integration.update_llama_config", side_effect=lambda m: m(self.llama_cfg)),
            mock.patch("gui_app.config_store.update_llama_model_configs", side_effect=lambda m: m(self.mcfgs)),
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_with_model_writes_per_model_only(self):
        r = self.api.set_llama_config({
            "model": "C:/m.gguf", "host": "0.0.0.0", "port": 9999,
            "ctx": 8192, "n_cpu_moe": 0, "kv_preset": "kv_unified", "load_mode": "none",
        })
        self.assertTrue(r["ok"])
        self.assertEqual(self.llama_cfg["model"], "C:/m.gguf")
        self.assertNotIn("host", self.llama_cfg)
        self.assertNotIn("model_configs", self.llama_cfg)
        entry = self.mcfgs["C:/m.gguf"]
        self.assertEqual((entry["port"], entry["kv_preset"], entry["load_mode"]), (9999, "kv_unified", "none"))
        self.assertNotIn("n_cpu_moe", entry)

    def test_without_model_keeps_integrate_in_llama_file(self):
        r = self.api.set_llama_config({"integrate": True, "host": "0.0.0.0"})
        self.assertTrue(r["ok"])
        self.assertIs(self.llama_cfg["integrate"], True)
        self.assertNotIn("host", self.llama_cfg)
        self.assertEqual(self.mcfgs, {})
        self.assertEqual(r["config"]["host"], "127.0.0.1")


class _AutostartTestCase(unittest.TestCase):
    def _patch_llama(self, llama_cfg, status, is_file, mcfgs):
        launch_mock = mock.Mock(return_value={"ok": True, "model": "C:/m.gguf"})
        for p in (
            mock.patch("gui_app.llama_integration.load_llama_config", side_effect=lambda: llama_cfg),
            mock.patch("gui_app.llama_integration.update_llama_config", side_effect=lambda m: m(llama_cfg)),
            mock.patch("gui_app.llama_cpp.get_status", return_value=status),
            mock.patch("pathlib.Path.is_file", new=is_file),
            mock.patch("gui_app.llama_cpp.launch", new=launch_mock),
            mock.patch("gui_app.llama_integration.load_llama_model_configs", side_effect=lambda: mcfgs),
        ):
            p.start()
            self.addCleanup(p.stop)
        return launch_mock


class TestAutoRunAndEnsureRunning(_AutostartTestCase):
    def test_auto_run_target_selection_and_model_config(self):
        from gui_app import llama_integration
        llama = {"enabled": True, "auto_run": True,
                 "last_model": "C:/m.gguf", "model": "C:/other.gguf"}
        mcfgs = {"C:/m.gguf": {"host": "0.0.0.0", "port": 9999, "ctx": 8192}}
        launch_mock = self._patch_llama(
            llama, {"ready": True, "running": False}, lambda self: True, mcfgs)
        r = llama_integration.auto_run_llama()
        self.assertTrue(r["ok"])
        model, params = launch_mock.call_args[0][:2]
        self.assertEqual(model, "C:/m.gguf")
        self.assertEqual((params["port"], params["ctx"]), (9999, 8192))
        self.assertNotIn("integrate", params)

    def test_auto_run_fallbacks(self):
        from gui_app import llama_integration
        llama = {"enabled": True, "auto_run": True,
                 "last_model": "C:/gone.gguf", "model": "C:/m.gguf"}
        launch_mock = self._patch_llama(
            llama, {"ready": True, "running": False},
            lambda self: self.name != "gone.gguf", {"C:/m.gguf": {"port": 7777}})
        llama_integration.auto_run_llama()
        self.assertEqual(launch_mock.call_args[0][0], "C:/m.gguf")
        self.assertEqual(launch_mock.call_args[0][1]["port"], 7777)

        launch_mock2 = self._patch_llama(
            {"enabled": True, "auto_run": True},
            {"ready": True, "running": False}, lambda self: False, {})
        self.assertTrue(llama_integration.auto_run_llama()["ok"])
        self.assertEqual(launch_mock2.call_args[0][0], "")

    def test_ensure_llama_running_states_and_guards(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        api = ExperimentalMixin()

        launch_mock = self._patch_llama(
            {"enabled": True}, {"ready": True, "running": True}, lambda self: True, {})
        self.assertEqual(api.ensure_llama_running(), {"ok": True, "ready": True})
        launch_mock.assert_not_called()

        launch_mock = self._patch_llama(
            {"enabled": True}, {"ready": True, "running": True, "starting": True},
            lambda self: True, {})
        self.assertEqual(api.ensure_llama_running(), {"ok": True, "ready": False, "starting": True})
        launch_mock.assert_not_called()

        launch_mock = self._patch_llama(
            {"enabled": True}, {"ready": False, "running": False}, lambda self: True, {})
        r = api.ensure_llama_running()
        self.assertFalse(r["ok"])
        self.assertIn("未安装", r["error"])

        launch_mock = self._patch_llama(
            {}, {"ready": True, "running": False}, lambda self: True, {})
        r = api.ensure_llama_running()
        self.assertFalse(r["ok"])
        self.assertIn("总开关", r["error"])

        launch_mock = self._patch_llama(
            {"enabled": True, "last_model": "C:/m.gguf", "model": "C:/other.gguf"},
            {"ready": True, "running": False}, lambda self: True,
            {"C:/m.gguf": {"port": 9999, "ctx": 8192}})
        self.assertTrue(api.ensure_llama_running()["ok"])
        self.assertEqual(launch_mock.call_args[0][0], "C:/m.gguf")
        self.assertEqual(launch_mock.call_args[0][1]["port"], 9999)


class TestLaunchRecordsLastModel(unittest.TestCase):
    def _api(self, llama_cfg):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        for p in (
            mock.patch("gui_app.llama_integration.load_llama_config", side_effect=lambda: llama_cfg),
            mock.patch("gui_app.llama_integration.update_llama_config", side_effect=lambda m: m(llama_cfg)),
        ):
            p.start()
            self.addCleanup(p.stop)
        return ExperimentalMixin()

    def test_records_on_success_not_failure(self):
        llama_cfg = {}
        api = self._api(llama_cfg)
        with mock.patch("gui_app.llama_cpp.launch", return_value={"ok": False, "error": "x"}):
            api.launch_llama("C:/m.gguf", {})
        self.assertNotIn("last_model", llama_cfg)

        with mock.patch("gui_app.llama_cpp.launch", return_value={"ok": True, "model": "C:/resolved.gguf"}):
            self.assertTrue(api.launch_llama("", {})["ok"])
        self.assertEqual(llama_cfg["last_model"], "C:/resolved.gguf")

        with mock.patch("gui_app.llama_cpp.launch", return_value={"ok": True}):
            api.launch_llama("C:/arg.gguf", {})
        self.assertEqual(llama_cfg["last_model"], "C:/arg.gguf")


class TestDirHelpers(unittest.TestCase):
    def test_path_in_dir_and_abs_dir(self):
        self.assertTrue(llama_models._path_in_dir("C:/new/sub/b.gguf", "C:/new"))
        self.assertTrue(llama_models._path_in_dir("C:\\new/sub\\m.gguf", "C:/new"))
        self.assertFalse(llama_models._path_in_dir("C:/models2/y.gguf", "C:/models"))
        self.assertFalse(llama_models._path_in_dir("C:/x/m.gguf", ""))
        from gui_app.env import APP_ROOT
        self.assertEqual(llama_models._abs_dir(""), str(llama_cpp.MODELS_DIR))
        self.assertEqual(llama_models._abs_dir("models/x"), str(APP_ROOT / "models" / "x"))
        self.assertEqual(llama_models._abs_dir("D:/m"), str(Path("D:/m")))


class TestPurgeAfterDirChange(_FileStoreTestCase):
    def _seed(self, mcfgs, last_model="C:/old/a.gguf", models_dir="C:/old"):
        self.mcfgs_file.write_text(json.dumps(mcfgs, ensure_ascii=False), encoding="utf-8")
        self.llama_file.write_text(
            json.dumps({"models_dir": models_dir, "last_model": last_model}, ensure_ascii=False),
            encoding="utf-8")
        self.config_file.write_text(json.dumps(_cfg(), ensure_ascii=False), encoding="utf-8")

    def _read(self, p):
        return json.loads(p.read_text(encoding="utf-8"))

    def test_purges_stale_entries_and_updates_last_model(self):
        self._seed({"C:/old/a.gguf": {"port": 1111}, "C:/new/b.gguf": {"port": 2222}})
        self.assertTrue(llama_cpp.purge_stale_after_dir_change("C:/old", "C:/new"))
        self.assertEqual(self._read(self.mcfgs_file), {"C:/new/b.gguf": {"port": 2222}})
        self.assertNotIn("last_model", self._read(self.llama_file))

        self._seed({"C:/old/a.gguf": {"port": 1}, "C:/new/b.gguf": {"port": 2}},
                   last_model="C:/new/b.gguf")
        self.assertTrue(llama_cpp.purge_stale_after_dir_change("C:/old", "C:/new"))
        self.assertEqual(self._read(self.llama_file)["last_model"], "C:/new/b.gguf")

    def test_same_dir_or_no_stale_noop(self):
        self._seed({"C:/old/a.gguf": {"port": 1}}, last_model="C:/old/a.gguf")
        self.assertFalse(llama_cpp.purge_stale_after_dir_change("C:/old", "C:/old"))
        self._seed({"C:/new/b.gguf": {"port": 2}}, last_model="C:/new/b.gguf", models_dir="C:/old")
        self.assertFalse(llama_cpp.purge_stale_after_dir_change("C:/old", "C:/new"))

    def test_empty_new_dir_defaults_to_models(self):
        self._seed({"C:/old/a.gguf": {"port": 1}}, last_model="C:/old/a.gguf")
        with mock.patch.object(llama_models, "MODELS_DIR", Path("D:/models")):
            self.assertTrue(llama_cpp.purge_stale_after_dir_change("C:/old", ""))
        self.assertEqual(self._read(self.mcfgs_file), {})
        self.assertNotIn("last_model", self._read(self.llama_file))


class TestSetLlamaConfigDirChange(unittest.TestCase):
    def test_dir_change_triggers_purge(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        llama_cfg = {"models_dir": "C:/old", "last_model": "C:/old/a.gguf"}
        mcfgs = {"C:/old/a.gguf": {"port": 1111}, "C:/new/b.gguf": {"port": 2222}}
        api = ExperimentalMixin()
        with mock.patch("gui_app.llama_integration.load_llama_config", side_effect=lambda: llama_cfg), \
             mock.patch("gui_app.llama_integration.update_llama_config", side_effect=lambda m: m(llama_cfg)), \
             mock.patch("gui_app.config_store.load_llama_config", side_effect=lambda: llama_cfg), \
             mock.patch("gui_app.config_store.update_llama_config", side_effect=lambda m: m(llama_cfg)), \
             mock.patch("gui_app.config_store.load_llama_model_configs", side_effect=lambda: mcfgs), \
             mock.patch("gui_app.config_store.update_llama_model_configs", side_effect=lambda m: m(mcfgs)):
            api.set_llama_config({"host": "0.0.0.0"})
            self.assertIn("C:/old/a.gguf", mcfgs)
            r = api.set_llama_config({"models_dir": "C:/new"})
        self.assertTrue(r["ok"])
        self.assertEqual(list(mcfgs), ["C:/new/b.gguf"])
        self.assertNotIn("last_model", llama_cfg)


class TestLlamaFileStores(_FileStoreTestCase):
    def test_model_configs_and_llama_config_roundtrip_and_corrupt_tolerance(self):
        from gui_app.config_store import (
            load_llama_config, load_llama_model_configs,
            update_llama_config, update_llama_model_configs,
        )
        cases = [
            (self.mcfgs_file, load_llama_model_configs, update_llama_model_configs,
             lambda d: d.__setitem__("C:/m.gguf", {"port": 9999}) or d,
             {"C:/m.gguf": {"port": 9999}}),
            (self.llama_file, load_llama_config, update_llama_config,
             lambda d: d.update({"host": "0.0.0.0", "port": 10000}) or d,
             {"host": "0.0.0.0", "port": 10000}),
        ]
        for path, load_fn, update_fn, mut, expected in cases:
            self.assertEqual(load_fn(), {})
            update_fn(mut)
            self.assertEqual(load_fn(), expected)
            for bad in ("{broken", "[1, 2]"):
                path.write_text(bad, encoding="utf-8")
                self.assertEqual(load_fn(), {})


if __name__ == "__main__":
    unittest.main()
