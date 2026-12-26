import sys
import threading
from pathlib import Path
from subprocess import CompletedProcess
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import similarity as sim
from gui_app import discovery


def _gray_raw(n):
    """n 帧非平坦灰度 raw（IQR > 4）。"""
    out = b""
    for k in range(n):
        out += bytes([k % 100 + 1, k % 100 + 80] * 36)
    return out


class TestFingerprintWindows(unittest.TestCase):
    def _capture_run(self):
        calls = []

        def fake_run(cmd, timeout, stop):
            calls.append((list(cmd), timeout))
            return 0, _gray_raw(20), b""

        return calls, fake_run

    def test_fast_point_mode(self):
        calls, fake_run = self._capture_run()
        with mock.patch.object(sim, "run_subprocess_with_cancel", fake_run):
            frames = sim.fingerprint_windows("v.ts", 200.0, (1, 2),
                                             threading.Event(), mode=sim.FAST)
        self.assertEqual(len(calls), 2)
        for (cmd, _), i in zip(calls, (1, 2)):
            self.assertIn("-skip_loop_filter", cmd)
            self.assertIn("-frames:v", cmd)
            pos = round(sim.SAMPLE_POS[i] * 200.0, 2)
            self.assertEqual(cmd[cmd.index("-ss") + 1], f"{pos:.3f}")
            self.assertEqual(len(frames[i]), 1)

    def test_long_video_windows(self):
        calls, fake_run = self._capture_run()
        with mock.patch.object(sim, "run_subprocess_with_cancel", fake_run):
            frames = sim.fingerprint_windows("v.ts", 2000.0, (0, 1, 2, 3, 4),
                                             threading.Event(), mode=sim.NORMAL)
        self.assertEqual(len(calls), 5)
        for (cmd, _), i in zip(calls, range(5)):
            pos, sec = sim._window_span(2000.0, i, sim.NORMAL)
            self.assertIn("-skip_loop_filter", cmd)
            self.assertEqual(cmd[cmd.index("-ss") + 1], f"{pos:.3f}")
            self.assertEqual(cmd[cmd.index("-t") + 1], f"{sec:.3f}")
            self.assertLess(cmd.index("-ss"), cmd.index("-i"))
            self.assertAlmostEqual(frames[i][0][0], pos)

    def test_short_video_uses_window_not_full_decode(self):
        calls, fake_run = self._capture_run()
        with mock.patch.object(sim, "run_subprocess_with_cancel", fake_run):
            sim.fingerprint_windows("v.mp4", 60.0, (2,),
                                    threading.Event(), mode=sim.NORMAL)
        cmd = calls[0][0]
        self.assertIn("-ss", cmd)
        self.assertIn("-t", cmd)
        self.assertEqual(cmd[cmd.index("-t") + 1], "20.000")


class TestThumbSeekChain(unittest.TestCase):
    def _probe(self, **info):
        base = {"duration": 1200, "size": 100}
        base.update(info)
        return base

    def test_attempts_long_ts_unified(self):
        with mock.patch.object(discovery, "probe_video",
                               lambda p: self._probe()), \
             mock.patch.object(discovery, "_history_thumb_seconds", lambda vid: None):
            attempts = discovery._thumb_seek_attempts("v.ts", "x")
        self.assertEqual(attempts, [120, 1.0, 0.0])

    def test_attempts_thumbs_time_priority(self):
        with mock.patch.object(discovery, "probe_video",
                               lambda p: self._probe()), \
             mock.patch.object(discovery, "_history_thumb_seconds", lambda vid: 300.75):
            attempts = discovery._thumb_seek_attempts("v.mkv", "x")
        self.assertEqual(attempts, [300.75, 120, 1.0, 0.0])

    def test_attempts_tiny_duration(self):
        with mock.patch.object(discovery, "probe_video",
                               lambda p: self._probe(duration=1)), \
             mock.patch.object(discovery, "_history_thumb_seconds", lambda vid: None):
            attempts = discovery._thumb_seek_attempts("v.ts", "x")
        self.assertEqual(attempts, [0.0])

    def test_input_seek_content_time(self):
        captured = {}

        def fake_run(cmd, capture_output, timeout, **kw):
            captured["cmd"] = cmd
            return CompletedProcess(cmd, 0, b"\xff\xd8ok", b"")

        with mock.patch.object(discovery.subprocess, "run", fake_run):
            r = discovery._run_frame_extract("v.ts", 120.0, 5)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(captured["cmd"][captured["cmd"].index("-ss") + 1],
                         f"{120.0:.6f}")
        self.assertLess(captured["cmd"].index("-ss"), captured["cmd"].index("-i"))


if __name__ == "__main__":
    unittest.main()
