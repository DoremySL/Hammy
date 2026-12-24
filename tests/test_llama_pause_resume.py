"""llama-server 显存让出（pause_for_task）与启动状态测试。

覆盖：GPU 任务（标签获取/转写）前的让出挂钩（仅停止、不恢复）、
launch 的输出固定接管与 server_log_fn 分流、启动 4 态（starting/launch_failed）流转。
"""
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import unittest

from gui_app import llama_cpp
from gui_app.config_store import _default_config, _tagger_defaults


def _reset_runtime_state():
    """恢复 llama_cpp 模块级运行时状态（测试可能污染）。"""
    llama_cpp._llama_proc = None
    llama_cpp._llama_state.update({
        "running": False, "pid": None, "port": None, "model": None,
        "starting": False, "launch_failed": None,
    })


class TestPauseForTask(unittest.TestCase):
    """pause_for_task：其他高显存任务开始前停止 llama-server（不恢复）。"""

    def setUp(self):
        _reset_runtime_state()

    def test_running_stops(self):
        proc = mock.MagicMock()
        proc.poll.return_value = None  # 运行中
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp._llama_state", {}), \
             mock.patch("gui_app.llama_cpp.stop",
                        return_value={"ok": True}) as stop_mock:
            r = llama_cpp.pause_for_task()
        self.assertTrue(r["ok"])
        self.assertTrue(r["was_running"])
        stop_mock.assert_called_once()

    def test_not_running_noop(self):
        proc = mock.MagicMock()
        proc.poll.return_value = 0  # 进程已退出
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp._llama_state", {}), \
             mock.patch("gui_app.llama_cpp.stop") as stop_mock:
            r = llama_cpp.pause_for_task()
        self.assertTrue(r["ok"])
        self.assertFalse(r["was_running"])
        stop_mock.assert_not_called()

    def test_no_proc_noop(self):
        with mock.patch("gui_app.llama_cpp._llama_proc", None), \
             mock.patch("gui_app.llama_cpp.stop") as stop_mock:
            r = llama_cpp.pause_for_task()
        self.assertFalse(r["was_running"])
        stop_mock.assert_not_called()

    def test_stop_failure_reported(self):
        proc = mock.MagicMock()
        proc.poll.return_value = None
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp._llama_state", {}), \
             mock.patch("gui_app.llama_cpp.stop",
                        return_value={"ok": False, "error": "x"}) as stop_mock:
            r = llama_cpp.pause_for_task()
        self.assertFalse(r["ok"])
        self.assertTrue(r["was_running"])
        self.assertEqual(r["error"], "x")
        stop_mock.assert_called_once()


class TestTaskHooks(unittest.TestCase):
    """detect_ip_tags / detect_speech：任务开始前让出（停止）本地推理服务。"""

    def _api(self):
        from gui_app.api_mixins.experimental import ExperimentalMixin
        return ExperimentalMixin()

    def _tagger_patches(self, extract):
        """detect_ip_tags 的公共 mock：模块就绪、配置默认、不写真实 workspace、
        假分析流（start_analyze_stream 在函数体内导入，patch 源模块）。
        ensure_model_files 同样在函数体内导入，必须 mock，否则缺失模型会触发真实下载。"""
        return [
            mock.patch("gui_app.tagger.get_status",
                       return_value={"ready": True}),
            mock.patch("gui_app.api_mixins.experimental.load_tagger_config",
                       side_effect=_tagger_defaults),
            mock.patch("gui_app.api_mixins.experimental.load_config",
                       return_value={"video": {"frame_max_side": 640}}),
            mock.patch("gui_app.tagger.save_tag_results"),
            mock.patch("batch_rename.dependencies.ffmpeg_tools.ffmpeg",
                       "/fake/ffmpeg.exe"),
            mock.patch("gui_app.tagger.ensure_model_files",
                       return_value=None),
            mock.patch("gui_app.tagger.extract_frames_for_tagger",
                       **extract),
            mock.patch("gui_app.tagger.start_analyze_stream",
                       return_value=_FakeStream()),
        ]

    def test_detect_ip_tags_pauses(self):
        api = self._api()
        with mock.patch("gui_app.llama_cpp.pause_for_task") as pause_mock, \
             ExitStack() as stack:
            for p in self._tagger_patches({"return_value": []}):
                stack.enter_context(p)
            r = api.detect_ip_tags([["vid1", "C:/v.mp4"]])
        self.assertTrue(r["ok"])
        pause_mock.assert_called_once()   # 开始前让出显存

    def test_detect_ip_tags_degrades_on_extract_error(self):
        # 抽帧异常按视频降级（该视频记 error，不整体失败）：异常路径同样先让出
        api = self._api()
        with mock.patch("gui_app.llama_cpp.pause_for_task") as pause_mock, \
             ExitStack() as stack:
            for p in self._tagger_patches({"side_effect": RuntimeError("boom")}):
                stack.enter_context(p)
            r = api.detect_ip_tags([["vid1", "C:/v.mp4"]])
        self.assertTrue(r["ok"])                          # 单视频异常不影响整体
        self.assertEqual(r["results"]["vid1"]["error"], "抽帧异常: boom")
        pause_mock.assert_called_once()   # 开始前让出显存

    def test_detect_ip_tags_skips_extract_when_not_ready(self):
        api = self._api()
        bad = _FakeStream(ready=False)
        with mock.patch("gui_app.llama_cpp.pause_for_task"), \
             ExitStack() as stack:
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
        with mock.patch("gui_app.transcribe_cpp.get_status",
                        return_value={"ready": True}), \
             mock.patch("gui_app.api_mixins.experimental.load_config",
                        return_value=_default_config()), \
             mock.patch("gui_app.transcribe_cpp.run_transcription_batch",
                        return_value={"ok": False, "per_video": [],
                                      "error": "x"}), \
             mock.patch("gui_app.llama_cpp.pause_for_task") as pause_mock:
            r = api.detect_speech([["v1", "C:/v.mp4"]])
        self.assertFalse(r["ok"])  # 转写失败路径
        pause_mock.assert_called_once()


class _FakeStream:
    """假分析流：捕获 send、永不返回结果、close 报告成功。

    测试环境防真实启动推理子进程/加载模型（mock start_analyze_stream 的返回）。
    当前两个用例抽帧均无帧（无 send），走「全部抽帧失败」路径即可。
    """

    def __init__(self, ready: bool = True):
        self.sent: list = []
        self.closed = False
        self.broken = False  # send-ahead 主循环会检查的引擎状态位
        self._ready = ready

    def wait_ready(self, timeout: float = 120.0) -> bool:
        return self._ready

    def send(self, item: dict) -> bool:
        self.sent.append(item)
        return True

    def next_result(self):
        return None

    def try_next_result(self):
        return None  # 机会性排空：无就绪结果

    def close(self):
        self.closed = True
        return {"ok": True, "error": None}


class TestLaunchTerminal(unittest.TestCase):
    """llama-server 输出固定接管管道，转发到程序内专用日志视图。"""

    def setUp(self):
        _reset_runtime_state()

    def _launch(self, params):
        proc = mock.MagicMock()
        proc.pid = 1234
        proc.poll.return_value = None
        with mock.patch("pathlib.Path.is_file", return_value=True), \
             mock.patch("gui_app.llama_cpp.scan_models"), \
             mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=[]), \
             mock.patch("gui_app.llama_cpp._pick_mmproj", return_value=""), \
             mock.patch("gui_app.llama_cpp._build_args", return_value=[]), \
             mock.patch("gui_app.llama_cpp.subprocess.Popen",
                        return_value=proc) as popen_mock, \
             mock.patch("gui_app.llama_cpp.register_subprocess"), \
             mock.patch("gui_app.llama_cpp._reader_thread") as reader_mock, \
             mock.patch("gui_app.llama_cpp.threading.Thread") as thread_cls, \
             mock.patch("gui_app.llama_cpp._wait_for_health",
                        return_value=True), \
             mock.patch("gui_app.llama_cpp._port_in_use", return_value=False), \
             mock.patch("gui_app.config_store.update_llama_config"):
            r = llama_cpp.launch("C:/m.gguf", params)
        self.assertTrue(r["ok"])
        return proc, popen_mock, reader_mock, thread_cls

    def test_always_pipes_output(self):
        # 始终接管管道：输出不依赖程序终端，走程序内专用日志视图
        proc, popen_mock, reader_mock, thread_cls = self._launch({})
        kw = popen_mock.call_args.kwargs
        self.assertIs(kw["stdout"], llama_cpp.subprocess.PIPE)
        self.assertIs(kw["stderr"], llama_cpp.subprocess.STDOUT)
        self.assertIsNotNone(kw["creationflags"])  # SUBPROCESS_KWARGS 的 flag
        thread_cls.assert_called_once()
        self.assertEqual(thread_cls.call_args.kwargs["target"], reader_mock)
        self.assertEqual(thread_cls.call_args.kwargs["args"],
                         (proc, mock.ANY, mock.ANY, mock.ANY))

    def test_launch_success_clears_starting(self):
        # 健康检查通过后：starting 收起、无失败残留 → 胶囊「运行中」
        self._launch({})
        self.assertTrue(llama_cpp._llama_state["running"])
        self.assertFalse(llama_cpp._llama_state["starting"])
        self.assertIsNone(llama_cpp._llama_state["launch_failed"])

    def test_server_log_fn_routes_raw_output(self):
        # server_log_fn 指定时：原始输出转发给它，生命周期提示留在 log_fn
        proc = mock.MagicMock()
        proc.pid = 1234
        proc.poll.return_value = None
        life, server = [], []
        life_append, server_append = life.append, server.append
        with mock.patch("pathlib.Path.is_file", return_value=True), \
             mock.patch("gui_app.llama_cpp.scan_models"), \
             mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=[]), \
             mock.patch("gui_app.llama_cpp._pick_mmproj", return_value=""), \
             mock.patch("gui_app.llama_cpp._build_args", return_value=[]), \
             mock.patch("gui_app.llama_cpp.subprocess.Popen",
                        return_value=proc) as popen_mock, \
             mock.patch("gui_app.llama_cpp.register_subprocess"), \
             mock.patch("gui_app.llama_cpp._reader_thread"), \
             mock.patch("gui_app.llama_cpp.threading.Thread") as thread_cls, \
             mock.patch("gui_app.llama_cpp._wait_for_health", return_value=True), \
             mock.patch("gui_app.llama_cpp._port_in_use", return_value=False), \
             mock.patch("gui_app.config_store.update_llama_config"):
            llama_cpp.launch("C:/m.gguf", {},
                             log_fn=life_append, server_log_fn=server_append)
        thread_cls.assert_called_once()
        self.assertIs(thread_cls.call_args.kwargs["args"][1], server_append)
        self.assertIn("正在加载模型", "".join(life))
        self.assertIn("模型加载完成", "".join(life))
        self.assertEqual(server, [])


class TestLaunchState(unittest.TestCase):
    """启动状态 4 态的后端支撑：starting / launch_failed 状态流转。"""

    def setUp(self):
        _reset_runtime_state()

    def _mk_proc(self, poll_value):
        proc = mock.MagicMock()
        proc.pid = 1234
        proc.poll.return_value = poll_value
        return proc

    def _launch_patches(self):
        """launch 到 Popen 为止的公共 mock（health 结果由调用方另行 patch）。"""
        return [
            mock.patch("pathlib.Path.is_file", return_value=True),
            mock.patch("gui_app.llama_cpp.scan_models"),
            mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=[]),
            mock.patch("gui_app.llama_cpp._pick_mmproj", return_value=""),
            mock.patch("gui_app.llama_cpp._build_args", return_value=[]),
            mock.patch("gui_app.llama_cpp.register_subprocess"),
            mock.patch("gui_app.llama_cpp._reader_thread"),
            mock.patch("gui_app.llama_cpp.threading.Thread"),
            mock.patch("gui_app.llama_cpp._port_in_use", return_value=False),
        ]

    def test_popen_failure_records_launch_failed(self):
        # Popen 抛异常（如 exe 无法拉起）：胶囊「启动失败」+ 失败原因
        with mock.patch("pathlib.Path.is_file", return_value=True), \
             mock.patch("gui_app.llama_cpp.scan_models"), \
             mock.patch("gui_app.llama_cpp.scan_mmprojs", return_value=[]), \
             mock.patch("gui_app.llama_cpp._pick_mmproj", return_value=""), \
             mock.patch("gui_app.llama_cpp._build_args", return_value=[]), \
             mock.patch("gui_app.llama_cpp.subprocess.Popen",
                        side_effect=OSError("boom")), \
             mock.patch("gui_app.llama_cpp._port_in_use", return_value=False):
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
        self.assertFalse(r["ok"])
        st = llama_cpp._llama_state
        self.assertFalse(st["starting"])
        self.assertIn("boom", st["launch_failed"])

    def test_health_timeout_stops_and_records_failed(self):
        # 健康检查超时但进程仍存活：回收进程 + 胶囊「启动失败」
        proc = self._mk_proc(None)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen",
                                           return_value=proc))
            stack.enter_context(mock.patch("gui_app.llama_cpp.unregister_subprocess"))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health",
                                           return_value=False))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
        self.assertFalse(r["ok"])
        proc.terminate.assert_called_once()  # 未就绪进程被回收
        st = llama_cpp._llama_state
        self.assertFalse(st["running"])
        self.assertFalse(st["starting"])
        self.assertIn("秒", st["launch_failed"])

    def test_health_timeout_terminate_failure_keeps_handle(self):
        # 健康检查超时 + 强杀失败：报「启动失败」，句柄与注册保留（可再次启动/停止回收）
        proc = self._mk_proc(None)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen",
                                           return_value=proc))
            unreg = stack.enter_context(mock.patch("gui_app.llama_cpp.unregister_subprocess"))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health",
                                           return_value=False))
            stack.enter_context(mock.patch("gui_app.llama_cpp._terminate_process",
                                           side_effect=TimeoutError("进程在强制终止后仍未退出")))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
            self.assertFalse(r["ok"])
            self.assertIn("自动停止失败", r["error"])
            st = llama_cpp._llama_state
            self.assertIn("自动停止失败", st["launch_failed"])
            self.assertFalse(st["running"])
            self.assertFalse(st["starting"])
            self.assertIs(llama_cpp._llama_proc, proc)  # 句柄保留
            unreg.assert_not_called()

    def test_launch_reaps_orphaned_stale_proc(self):
        # 启动失败残留（标志全假 + 进程仍存活）：先回收再正常启动，不报「已在运行」
        orphan = self._mk_proc(None)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp._llama_proc", orphan))
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen",
                                           return_value=self._mk_proc(None)))
            stack.enter_context(mock.patch("gui_app.llama_cpp.unregister_subprocess"))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health",
                                           return_value=False))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
            self.assertFalse(r["ok"])  # 新实例健康检查失败（本测试无关）
            self.assertNotIn("已在运行", r["error"])
            orphan.terminate.assert_called_once()  # 残留被回收

    def test_launch_running_proc_still_guarded(self):
        # 运行中/启动中的进程照常拒绝重复启动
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

    def test_proc_exited_during_start_records_failed(self):
        # 启动过程中进程异常退出（模型加载失败/显存不足）：胶囊「启动失败」
        proc = self._mk_proc(0)
        with ExitStack() as stack:
            for p in self._launch_patches():
                stack.enter_context(p)
            stack.enter_context(mock.patch("gui_app.llama_cpp.subprocess.Popen",
                                           return_value=proc))
            stack.enter_context(mock.patch("gui_app.llama_cpp._wait_for_health",
                                           return_value=False))
            r = llama_cpp.launch("C:/m.gguf", {}, log_fn=lambda m: None)
        self.assertFalse(r["ok"])
        st = llama_cpp._llama_state
        self.assertFalse(st["running"])
        self.assertFalse(st["starting"])
        self.assertIn("进程已退出", st["launch_failed"])

    def test_stop_clears_starting_and_launch_failed(self):
        # 运行中停止：胶囊回到「未启动」（无失败残留）
        proc = self._mk_proc(None)
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess"), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"running": True, "starting": True,
                         "launch_failed": "旧失败"}):
            r = llama_cpp.stop()
        self.assertTrue(r["ok"])
        st = llama_cpp._llama_state
        self.assertFalse(st["running"])
        self.assertFalse(st["starting"])
        self.assertIsNone(st["launch_failed"])

    def test_stop_terminate_failure_keeps_handle(self):
        # 强杀后仍不退出：句柄与注册保留（可再次停止）；进程随后退出则照常收尾
        proc = self._mk_proc(None)
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess") as unreg, \
             mock.patch("gui_app.llama_cpp._terminate_process",
                        side_effect=TimeoutError("进程在强制终止后仍未退出")), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"running": True, "starting": False, "launch_failed": None}):
            r = llama_cpp.stop()
            self.assertFalse(r["ok"])
            self.assertIn("停止失败", r["error"])
            self.assertIs(llama_cpp._llama_proc, proc)  # 句柄保留
            unreg.assert_not_called()

        proc.poll.return_value = 0  # 随后自行退出 → 可正常停止
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess"), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"running": True, "starting": False, "launch_failed": None}):
            r2 = llama_cpp.stop()
        self.assertTrue(r2["ok"])

    def test_stop_no_proc_clears_starting_and_launch_failed(self):
        # 无进程（含上次启动失败后）：停止入口同样清掉失败残留
        with mock.patch("gui_app.llama_cpp._llama_proc", None), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"starting": True, "launch_failed": "旧失败"}):
            r = llama_cpp.stop()
        self.assertTrue(r["ok"])
        st = llama_cpp._llama_state
        self.assertFalse(st["starting"])
        self.assertIsNone(st["launch_failed"])

    def test_get_status_exposes_starting_and_launch_failed(self):
        # 胶囊 4 态所需字段如实上报；进程不存在时 running 收敛为 False
        with mock.patch("gui_app.llama_cpp._llama_proc", None), \
             mock.patch("gui_app.llama_cpp._llama_state",
                        {"running": True, "starting": True,
                         "launch_failed": "加载超时", "pid": 1, "port": 8080,
                         "model": "C:/m.gguf"}), \
             mock.patch("gui_app.llama_cpp.scan_models", return_value=[]):
            st = llama_cpp.get_status()
        self.assertTrue(st["starting"])
        self.assertEqual(st["launch_failed"], "加载超时")
        self.assertFalse(st["running"])


class TestReaderThreadExitCleanup(unittest.TestCase):
    """_reader_thread 收尾语义：EOF 后快速 wait、退出后才清状态（防 running 误清）。"""

    def setUp(self):
        _reset_runtime_state()

    def _run(self, state):
        proc = mock.MagicMock()
        proc.stdout = None
        with mock.patch("gui_app.llama_cpp._llama_proc", proc), \
             mock.patch("gui_app.llama_cpp._llama_state", state), \
             mock.patch("gui_app.llama_cpp.unregister_subprocess"):
            import threading
            llama_cpp._reader_thread(proc, lambda m: None, [], threading.Lock())
        return proc, state

    def test_pipe_waits_with_short_timeout(self):
        # 固定管道模式保持快速收尾语义（EOF 后进程基本已退出）
        proc, state = self._run({"running": True})
        _, kwargs = proc.wait.call_args
        self.assertEqual(kwargs.get("timeout"), 5)
        self.assertFalse(state["running"])

    def test_reader_clears_starting_on_exit(self):
        # 进程在「正在启动」窗口内退出：收起启动中标记
        # （失败原因由 launch 的健康检查分支补记 launch_failed）
        state = self._run({"running": True, "starting": True})[1]
        self.assertFalse(state["running"])
        self.assertFalse(state["starting"])


if __name__ == "__main__":
    unittest.main()
