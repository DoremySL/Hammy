"""transcribe.cpp 语音转写单元测试：安装检测 / 配置同步 / 工作目录清理 / 参数传导。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app import transcribe_cpp as tc


def _seed_model(model_dir: Path, key: str) -> Path:
    meta = tc.TRANSCRIBE_MODELS[key]
    author, _, name = meta["hf_repo"].partition("/")
    sub = model_dir / author / name
    sub.mkdir(parents=True, exist_ok=True)
    gguf = sub / meta["gguf"]
    gguf.write_bytes(b"x")
    return gguf


class TestModelStatusAndCurrent(unittest.TestCase):
    def test_install_detection_and_status_ready(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            venv_py = base / "venv" / "Scripts" / "python.exe"
            with mock.patch.object(tc, "MODEL_DIR", base), \
                 mock.patch.object(tc, "VENV_DIR", base / "venv"), \
                 mock.patch.object(tc, "venv_python_path", return_value=venv_py), \
                 mock.patch("gui_app.config_store.load_transcribe_config",
                            return_value={"model": "whisper-turbo", "inject_model": "sensevoice"}):
                self.assertIsNone(tc._model_path("unknown-model"))
                self.assertFalse(tc.is_model_installed("whisper-turbo"))
                st = tc.get_status()
                self.assertFalse(st["ready"])
                self.assertEqual(st["current_model"], "whisper-turbo")
                self.assertEqual(st["inject_model"], "sensevoice")

                _seed_model(base, "whisper-turbo")
                self.assertTrue(tc.is_model_installed("whisper-turbo"))
                self.assertFalse(tc.get_installed_models()["moss"])
                st = tc.get_status()
                self.assertTrue(st["model_exists"] and not st["ready"])

                venv_py.parent.mkdir(parents=True)
                venv_py.write_bytes(b"x")
                self.assertTrue(tc.get_status()["ready"])

    def test_current_and_inject_model_fallback(self):
        with mock.patch("gui_app.config_store.load_transcribe_config",
                        return_value={"model": "moss", "inject_model": "bad-key"}):
            self.assertEqual(tc.get_current_model(), "moss")
            self.assertEqual(tc.get_inject_model(), "sensevoice")
        with mock.patch("gui_app.config_store.load_transcribe_config",
                        return_value={"model": "bad-key"}):
            self.assertEqual(tc.get_current_model(), tc.DEFAULT_MODEL)


class TestDownloadValidation(unittest.TestCase):
    def test_download_unknown_model_and_conflict(self):
        r = tc.download_model("not-a-model")
        self.assertFalse(r["ok"])
        self.assertIn("未知模型", r["error"])

        with mock.patch("gui_app.models_downloader.begin_download", return_value=False) as bd:
            r2 = tc.download_model("whisper-turbo")
        self.assertFalse(r2["ok"])
        self.assertIn("进行中", r2["error"])
        bd.assert_called_once_with()


class TestInstallAndGuards(unittest.TestCase):
    def _run_install(self, model="moss", preseed=False, dl_side_effect=None):
        dl_mock = mock.Mock(
            side_effect=dl_side_effect or (
                lambda k, **_: {"ok": True, "downloaded": 1, "failed": [], "cancelled": False}))
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            if preseed:
                _seed_model(base / "models", model)
            with mock.patch.object(tc, "TRANSCRIBE_DIR", base), \
                 mock.patch.object(tc, "VENV_DIR", base / "venv"), \
                 mock.patch.object(tc, "MODEL_DIR", base / "models"), \
                 mock.patch.object(tc, "_ensure_uv_and_mirror",
                                   return_value=("uv", "https://mirrors.nju.edu.cn/pypi/web/simple")), \
                 mock.patch.object(tc, "_run_subprocess_streaming", return_value=(0, ["ok"])), \
                 mock.patch.object(tc, "venv_python_path", return_value=base / "venv" / "python"), \
                 mock.patch.object(tc, "download_model", new=dl_mock), \
                 mock.patch.object(tc, "_download_vad", return_value=True), \
                 mock.patch("gui_app.config_store.update_transcribe_config") as uwc:
                r = tc.install_dependencies(model=model)
        return r, uwc, dl_mock

    def test_install_syncs_selected_model_and_keeps_other_keys(self):
        r, uwc, dl = self._run_install(model="moss")
        self.assertTrue(r["ok"])
        self.assertEqual(dl.call_args.args[0], "moss")
        cfg = {"enabled": True}
        self.assertIsNone(uwc.call_args.args[0](cfg))
        self.assertEqual(cfg, {"enabled": True, "model": "moss", "inject_model": "moss"})

    def test_install_skips_existing_and_handles_failures(self):
        r_bad = tc.install_dependencies(model="bad-key")
        self.assertFalse(r_bad["ok"])

        r_fail, uwc, _ = self._run_install(
            model="moss", dl_side_effect=lambda k, **_: {"ok": False, "error": "网络错误"})
        self.assertFalse(r_fail["ok"])
        uwc.assert_not_called()

        r_skip, _, dl = self._run_install(model="whisper-turbo", preseed=True)
        self.assertTrue(r_skip["ok"])
        dl.assert_not_called()

    def test_run_batch_requires_ffmpeg(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            _seed_model(base / "models", "moss")
            vpy = base / "venv" / "Scripts" / "python.exe"
            vpy.parent.mkdir(parents=True)
            vpy.write_bytes(b"x")
            with mock.patch.object(tc, "TRANSCRIBE_DIR", base), \
                 mock.patch.object(tc, "VENV_DIR", base / "venv"), \
                 mock.patch.object(tc, "venv_python_path", return_value=vpy), \
                 mock.patch("gui_app.config_store.load_transcribe_config",
                            return_value={"model": "moss"}), \
                 mock.patch.object(tc, "FFMPEG_EXE", ""), \
                 mock.patch.object(tc, "MODEL_DIR", base / "models"):
                r = tc.run_transcription_batch(["C:/v.mp4"])
        self.assertFalse(r["ok"])
        self.assertIn("ffmpeg", r["error"])

    def test_inject_ready_checks_venv_and_configured_model(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            vpy = base / "venv" / "Scripts" / "python.exe"
            with mock.patch.object(tc, "VENV_DIR", base / "venv"), \
                 mock.patch.object(tc, "venv_python_path", return_value=vpy), \
                 mock.patch.object(tc, "MODEL_DIR", base / "models"), \
                 mock.patch("gui_app.config_store.load_transcribe_config",
                            return_value={"inject_model": "whisper-turbo"}):
                self.assertFalse(tc.inject_ready())
                vpy.parent.mkdir(parents=True)
                vpy.write_bytes(b"x")
                self.assertFalse(tc.inject_ready())
                _seed_model(base / "models", "whisper-turbo")
                self.assertTrue(tc.inject_ready())


class TestWorkDirCleanup(unittest.TestCase):
    def _run(self, fake):
        with mock.patch.object(tc, "_run_venv_script", fake):
            return tc._run_batch_script({"video_paths": ["a.mp4"]}, [], None,
                                        None, None, "转写")

    def test_workdir_cleaned_on_normal_and_error(self):
        box = {}

        def fake_ok(venv_dir, script, params, **kw):
            wd = params["work_dir"]
            box["wd"] = wd
            os.makedirs(os.path.join(wd, "v1"), exist_ok=True)
            with open(os.path.join(wd, "v1", "a.wav"), "wb") as f:
                f.write(b"x")
            box["exists_during"] = os.path.isdir(wd)
            return 0, "", ""

        error, _ = self._run(fake_ok)
        self.assertTrue(box["exists_during"])
        self.assertEqual(error, "转写无输出")
        self.assertFalse(os.path.isdir(box["wd"]))

        def fake_err(venv_dir, script, params, **kw):
            box["wd2"] = params["work_dir"]
            return 1, "", "boom"

        error2, _ = self._run(fake_err)
        self.assertIn("失败", error2)
        self.assertFalse(os.path.isdir(box["wd2"]))


class TestTranscriptionParams(unittest.TestCase):
    def test_params_carry_vad_model(self):
        captured = {}

        def fake_batch(params, per_video, on_video_done, on_log, stop_event, err_label):
            captured["params"] = params
            return None, []

        with tempfile.TemporaryDirectory() as td:
            vpy = Path(td) / "Scripts" / "python.exe"
            vpy.parent.mkdir(parents=True)
            vpy.write_bytes(b"x")
            with mock.patch.object(tc, "get_current_model", lambda: "sensevoice"), \
                 mock.patch.object(tc, "VENV_DIR", Path(td)), \
                 mock.patch.object(tc, "_model_path", lambda k: Path("m.gguf")), \
                 mock.patch.object(tc, "FFMPEG_EXE", "ffmpeg"), \
                 mock.patch.object(tc, "_run_batch_script", fake_batch):
                r = tc.run_transcription_batch(["a.mp4"])
        self.assertTrue(r["ok"])
        self.assertIn("vad_model", captured["params"])
        self.assertEqual(captured["params"]["mode"], "srt")


if __name__ == "__main__":
    unittest.main()
