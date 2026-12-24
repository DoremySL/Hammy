"""format_fix：_decodable 命令形态与返回值映射。"""
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import format_fix


class TestDecodable(unittest.TestCase):
    def _patch(self, result):
        captured = {}

        def fake_run(cmd, timeout, stop_event=None):
            captured.update(cmd=cmd, timeout=timeout)
            return result

        return captured, mock.patch.object(format_fix, "_run", fake_run)

    def test_null_muxer_single_frame(self):
        # null muxer 丢弃输出，不出二进制 stdout
        captured, p = self._patch((0, "", ""))
        with p:
            self.assertTrue(format_fix._decodable("v.mp4"))
        cmd = captured["cmd"]
        self.assertEqual(cmd[cmd.index("-f") + 1], "null")
        self.assertNotIn("-c:v", cmd)
        self.assertEqual(cmd[cmd.index("-frames:v") + 1], "1")
        self.assertEqual(captured["timeout"], format_fix._VALIDATE_TIMEOUT_SEC)

    def test_nonzero_or_none_is_undecodable(self):
        for result in ((1, "", ""), None):
            _, p = self._patch(result)
            with p:
                self.assertFalse(format_fix._decodable("v.mp4"))


class TestConvertContainer(unittest.TestCase):
    def _run(self, name, info):
        with mock.patch.object(format_fix, "path_exists", lambda p: True), \
             mock.patch.object(format_fix, "_probe_json", lambda p, stop_event=None: info), \
             mock.patch.object(format_fix, "_ensure_tools", lambda: None):
            return format_fix.convert_container(name)

    def test_extension_not_listed_is_skipped(self):
        r = self._run("a.mp4", {"format": {"format_name": "mov,mp4"}})
        self.assertTrue(r.get("skipped"))
        self.assertFalse(r.get("ok"))

    def test_format_mismatch_is_skipped(self):
        r = self._run("a.ts", {"format": {"format_name": "matroska,webm"},
                               "streams": [{"codec_type": "video"}]})
        self.assertTrue(r.get("skipped"))

    def test_unprobeable_is_skipped(self):
        self.assertTrue(self._run("a.ts", None).get("skipped"))

    def test_no_video_stream_is_skipped(self):
        r = self._run("a.ts", {"format": {"format_name": "mpegts"}, "streams": []})
        self.assertTrue(r.get("skipped"))
        self.assertIn("无视频流", r["reason"])

    def test_extensionless_weak_container_converts(self):
        info = {"format": {"format_name": "mpegts"},
                "streams": [{"codec_type": "video"}]}
        with mock.patch.object(format_fix, "_remux",
                               return_value={"ok": True, "out": "batch_04.mp4",
                                             "container": "mp4"}) as remux, \
             mock.patch.object(format_fix, "move_with_companion",
                               return_value=(True, Path("dups/batch_04"), "")):
            r = self._run("batch_04", info)
        self.assertTrue(r.get("ok"))
        self.assertEqual(remux.call_args.args[2], "batch_04")


class TestScanFixable(unittest.TestCase):
    def test_merged_items_with_convert_flag(self):
        from gui_app.api_mixins import sources as sources_mod
        from gui_app.api_mixins.sources import SourcesMixin
        extless = [
            {"path": r"D:\x\a", "name": "a", "dir": r"D:\x", "size": 10,
             "ok": True, "ext": ".avi", "codecs": "h264", "reason": ""},
            {"path": r"D:\x\b", "name": "b", "dir": r"D:\x", "size": 20,
             "ok": True, "ext": ".ts", "codecs": "h264", "reason": ""},
            {"path": r"D:\x\c", "name": "c", "dir": r"D:\x", "size": 5,
             "ok": False, "ext": None, "codecs": "", "reason": "无法识别"},
        ]
        stream = [{"path": r"D:\x\d.ts", "name": "d.ts", "dir": r"D:\x", "size": 99}]
        with tempfile.TemporaryDirectory() as root:
            with mock.patch.object(sources_mod, "load_manifest", lambda: {"roots": [root]}), \
                 mock.patch.object(sources_mod.format_fix, "scan_extensionless",
                                   lambda roots, stop_event=None: extless), \
                 mock.patch.object(sources_mod.discovery, "scan_all",
                                   lambda: {"stream": stream}):
                r = SourcesMixin().scan_fixable()
        items = {it["name"]: it for it in r["items"]}
        self.assertEqual(len(items), 4)
        self.assertFalse(items["a"]["convert"])
        self.assertTrue(items["b"]["convert"])
        self.assertFalse(items["c"]["convert"])
        self.assertTrue(items["d.ts"]["convert"] and items["d.ts"]["ok"])
        self.assertEqual(r["roots"], 1)


if __name__ == "__main__":
    unittest.main()
