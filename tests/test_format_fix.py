"""format_fix：_decodable 命令形态与返回值映射。"""
import sys
from pathlib import Path
from subprocess import CompletedProcess
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import format_fix


class TestDecodable(unittest.TestCase):
    def _patch(self, result):
        captured = {}

        def fake_run(cmd, timeout):
            captured.update(cmd=cmd, timeout=timeout)
            return result

        return captured, mock.patch.object(format_fix, "_run", fake_run)

    def test_null_muxer_single_frame(self):
        # null muxer 丢弃输出，不出二进制 stdout
        captured, p = self._patch(CompletedProcess([], 0, "", ""))
        with p:
            self.assertTrue(format_fix._decodable("v.mp4"))
        cmd = captured["cmd"]
        self.assertEqual(cmd[cmd.index("-f") + 1], "null")
        self.assertNotIn("-c:v", cmd)
        self.assertEqual(cmd[cmd.index("-frames:v") + 1], "1")
        self.assertEqual(captured["timeout"], format_fix._VALIDATE_TIMEOUT_SEC)

    def test_nonzero_or_none_is_undecodable(self):
        for result in (CompletedProcess([], 1, "", ""), None):
            _, p = self._patch(result)
            with p:
                self.assertFalse(format_fix._decodable("v.mp4"))


class TestConvertContainer(unittest.TestCase):
    def _run(self, name, info):
        format_fix.reset_cancel()
        with mock.patch.object(format_fix, "path_exists", lambda p: True), \
             mock.patch.object(format_fix, "_probe_json", lambda p: info), \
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


if __name__ == "__main__":
    unittest.main()
