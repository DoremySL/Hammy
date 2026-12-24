"""llama-server 显存让出（pause_for_task）与启动状态流转测试。"""
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest

from gui_app import llama_cpp
from gui_app.config_store import _tagger_defaults


def _reset_runtime_state():
    llama_cpp._llama_proc = None
    llama_cpp._llama_state.update({
        "running": False, "pid": None, "port": None, "model": None,
        "starting": False, "launch_failed": None,
    })


class TestPauseForTask(unittest.TestCase):
    def setUp(self):
        _reset_runtime_state()

    def test_pause_states(self):
        # 未运行 / 无进程 → noop
        with mock.patch("gui_app.llama_cpp._llama_proc", None), \
             mock.patch("gui_app.llama_cpp.stop") as stop_mock:
            self.assertFalse(llama_cpp.pause_for_task()["was_running"])
            stop_mock.assert_not_called()

        exited = mock.MagicMock()
        exited.poll.return_value = 0
        with mock.patch("gui_app.llama_cpp._llama_proc", exited), \
             mock.patch("gui_app.llama_cpp._llama_state", {}), \
             mock.patch("gui_app.llama_cpp.stop") as stop_mock:
            self.assertFalse(llama_cpp.pause_for_task()["was_running"])
            stop_mock.assert_not_called()

        # 运行中 → 调用 stop 并透传结果
        running = mock.MagicMock()
        running.poll.return_value = None
        for stop_ret in ({"ok": True}, {"ok": False, "error": "x"}):
            with mock.patch("gui_app.llama_cpp._llama_proc", running), \
                 mock.patch("gui_app.llama_cpp._llama_state", {}), \
                 mock.patch("gui_app.llama_cpp.stop", return_value=stop_ret) as stop_mock:
                r = llama_cpp.pause_for_task()
            self.assertEqual((r["ok"], r["was_running"]), (stop_ret["ok"], True))
            stop_mock.assert_called_once()


class _FakeStream:
    def __init__(self, ready: bool = True):
        self.sent = []
        self.closed = False
        self.broken = False
        self._ready = ready

    def wait_ready(self, timeout: float = 120.0) -> bool:
        return self._ready

    def send(self, item: dict) -> bool:
        self.sent.append(item)
        return True

    def next_result(self):
        return None

    def try_next_result(self):
        return None

    def close(self):
        self.closed = True
        return {"ok": True, "error": None}


class TestTaskHooks(unittest.TestCase):
    def _api(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        return ExperimentalMixin()

    def _tagger_patches(self, extract):
        return [
            mock.patch("gui_app.tagger.get_status", return_value={"ready": True}),
            mock.patch("gui_app.tagger_service.load_tagger_config", side_effect=_tagger_defaults),
            mock.patch("gui_app.tagger.save_tag_results"),
            mock.patch("batch_rename.dependencies.ffmpeg_tools.ffmpeg", "/fake/ffmpeg.exe"),
            mock.patch("gui_app.tagger.ensure_model_files", return_value=None),
            mock.patch("gui_app.tagger.extract_frames_for_tagger", **extract),
            mock.patch("gui_app.tagger.start_analyze_stream", return_value=_FakeStream()),
        ]

    def test_detect_ip_tags_degrades_on_extract_error(self):
        api = self._api()
        with mock.patch("gui_app.llama_cpp.pause_for_task") as pause_mock, ExitStack() as stack:
            for p in self._tagger_patches({"side_effect": RuntimeError("boom")}):
                stack.enter_context(p)
            r = api.detect_ip_tags([["vid1", "C:/v.mp4"]])
        self.assertTrue(r["ok"])
        self.assertEqual(r["results"]["vid1"]["error"], "抽帧异常: boom")
        pause_mock.assert_called_once()

    def test_detect_ip_tags_skips_extract_when_not_ready(self):
        api = self._api()
        bad = _FakeStream(ready=False)
        with mock.patch("gui_app.llama_cpp.pause_for_task"), ExitStack() as stack:
            for p in self._tagger_patches({"return_value": []}):
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.tagger.start_analyze_stream", return_value=bad))
            ext = stack.enter_context(mock.patch("gui_app.tagger.extract_frames_for_tagger"))
            r = api.detect_ip_tags([["vid1", "C:/v.mp4"]])
        self.assertFalse(r["ok"])
        ext.assert_not_called()
        self.assertTrue(bad.closed)

    def test_detect_speech_pauses(self):
        api = self._api()
        with mock.patch("gui_app.transcribe_cpp.get_status", return_value={"ready": True}), \
             mock.patch("gui_app.transcribe_cpp.run_transcription_batch",
                        return_value={"ok": False, "per_video": [], "error": "x"}), \
             mock.patch("gui_app.llama_cpp.pause_for_task") as pause_mock:
            r = api.detect_speech([["v1", "C:/v.mp4"]])
        self.assertFalse(r["ok"])
        pause_mock.assert_called_once()


class TestLaunchState(unittest.TestCase):
    def setUp(self):
        _reset_runtime_state()

    def _mk_proc(self, poll_value):
        proc = mock.MagicMock()
        proc.pid = 1234
        proc.poll.return_value = poll_value
        return proc

    def _launch_patches(self):
        return [
            mock.patch("pathlib.Path.is_file", return_value=True),
            mock.patch("gui_app.llama_cpp.scan_models"),
            mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=[]),
            mock.patch("gui_app.llama_cpp.pick_mmproj", return_value=""),
            mock.patch("gui_app.llama_cpp._build_args", return_value=[]),
            mock.patch("gui_app.llama_cpp.register_subprocess"),
            mock.patch("gui_app.llama_cpp._reader_thread"),
            mock.patch("gui_app.llama_cpp.threading.Thread"),
            mock.patch("gui_app.llama_cpp._port_in_use", return_value=False),
            mock.patch("gui_app.config_store.update_llama_config"),
        ]

    def test_launch_success_clears_starting(self):
        proc = self._mk_proc(None)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen", return_value=proc))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health", return_value=True))
            r = llama_cpp.launch("C:/m.gguf", {})
        self.assertTrue(r["ok"])
        st = llama_cpp._llama_state
        self.assertTrue(st["running"])
        self.assertFalse(st["starting"])
        self.assertIsNone(st["launch_failed"])

    def test_popen_failure_records_launch_failed(self):
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen", side_effect=OSError("boom")))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
        self.assertFalse(r["ok"])
        self.assertFalse(llama_cpp._llama_state["starting"])
        self.assertIn("boom", llama_cpp._llama_state["launch_failed"])

    def test_health_timeout_and_early_exit_record_failed(self):
        for poll_val, expect_term, keyword in ((None, True, "秒"), (0, False, "进程已退出")):
            _reset_runtime_state()
            proc = self._mk_proc(poll_val)
            with ExitStack() as stack:
                for p in self._launch_patches():
                    stack.enter_context(p)
                stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen", return_value=proc))
                stack.enter_context(mock.patch("gui_app.llama_cpp.unregister_subprocess"))
                stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health", return_value=False))
                r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
            self.assertFalse(r["ok"])
            if expect_term:
                proc.terminate.assert_called_once()
            st = llama_cpp._llama_state
            self.assertFalse(st["running"] or st["starting"])
            self.assertIn(keyword, st["launch_failed"])

    def test_health_timeout_terminate_failure_keeps_handle(self):
        proc = self._mk_proc(None)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen", return_value=proc))
            unreg = stack.enter_context(mock.patch("gui_app.llama_cpp.unregister_subprocess"))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health", return_value=False))
            stack.enter_context(mock.patch("gui_app.llama_cpp._terminate_process",
                                           side_effect=TimeoutError("进程在强制终止后仍未退出")))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
            self.assertFalse(r["ok"])
            self.assertIn("自动停止失败", r["error"])
            self.assertIs(llama_cpp._llama_proc, proc)
            unreg.assert_not_called()

    def test_launch_reaps_orphan_and_guards_running(self):
        orphan = self._mk_proc(None)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp._llama_proc", orphan))
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen",
                                           return_value=self._mk_proc(None)))
            stack.enter_context(mock.patch("gui_app.llama_cpp.unregister_subprocess"))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health", return_value=False))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
            self.assertNotIn("已在运行", r["error"])
            orphan.terminate.assert_called_once()

        for flag in ("running", "starting"):
            proc = self._mk_proc(None)
            with ExitStack() as stack:
                for p in self._launch_patches():
                    stack.enter_context(p)
                stack.enter_context(mock.patch("gui_app.llama_cpp._llama_proc", proc))
                stack.enter_context(mock.patch("gui_app.llama_cpp._llama_state",
                                               {"running": flag == "running",
                                                "starting": flag == "starting",
                                                "launch_failed": None}))
                r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
            self.assertFalse(r["ok"])
            self.assertIn("已在运行", r["error"])
            proc.terminate.assert_not_called()

    def test_stop_clears_state_with_or_without_proc(self):
        for proc in (self._mk_proc(None), None):
            state = {"running": proc is not None, "starting": True, "launch_failed": "旧失败"}
            with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
                 mock.patch("gui_app.llama_cpp.unregister_subprocess"), \
                 mock.patch("gui_app.llama_cpp._llama_state", state):
                self.assertTrue(llama_cpp.stop()["ok"])
            self.assertFalse(state.get("running") or state["starting"])
            self.assertIsNone(state["launch_failed"])

    def test_stop_terminate_failure_keeps_handle(self):
        proc = self._mk_proc(None)
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess") as unreg, \
             mock.patch("gui_app.llama_cpp._terminate_process",
                        side_effect=TimeoutError("进程在强制终止后仍未退出")), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"running": True, "starting": False, "launch_failed": None}):
            r = llama_cpp.stop()
            self.assertFalse(r["ok"])
            self.assertIs(llama_cpp._llama_proc, proc)
            unreg.assert_not_called()

        proc.poll.return_value = 0
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess"), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"running": True, "starting": False, "launch_failed": None}):
            self.assertTrue(llama_cpp.stop()["ok"])


class TestReaderThreadExitCleanup(unittest.TestCase):
    def setUp(self):
        _reset_runtime_state()

    def test_reader_clears_running_and_starting_on_exit(self):
        proc = mock.MagicMock()
        proc.stdout = None
        state = {"running": True, "starting": True}
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp._llama_state", state), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess"):
            llama_cpp._reader_thread(proc, lambda m: None, [], threading.Lock())
        proc.wait.assert_called_once()
        self.assertFalse(state["running"])
        self.assertFalse(state["starting"])


if __name__ == "__main__":
    unittest.main()
