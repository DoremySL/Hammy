"""抽帧路由：mp4 走错位短读 direct；弱容器/RealMedia 走慢速路径；依赖缺失/bisect 回退。"""
import sys
import threading
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import video as video_mod
from batch_rename.config import Config
from batch_rename.types import Frame
from gui_app.tagger import per_point_frames


def _make_cfg():
    return Config(sampling_points=5, frames_per_point=3)


_META_MP4 = {"duration": 100.0, "start_time": 0.0, "format_name": "matroska,webm",
             "video": {"frame_rate": 24.0}, "audio": []}


class _DirectHarness:
    """mock 探针/选点/抽帧，记录 direct 路径的调用参数。"""

    def __init__(self, meta=None, key_ts=None, select=None):
        self.meta = dict(meta or _META_MP4)
        self.key_ts = [0.0, 50.0] if key_ts is None else list(key_ts)
        self.select = select
        self.calls = {}

    def _meta(self, path, stop):
        return dict(self.meta)

    def _probe(self, path, config, stop, duration, start_time):
        self.calls["probe"] = (duration, start_time)
        return list(self.key_ts)

    def _select(self, duration, key_ts, points, per_point):
        self.calls["select"] = (duration, list(key_ts), points, per_point)
        return self.select or [(t, i) for i, t in enumerate(key_ts)]

    def _extract(self, path, samples, config, stop, frame_rate, frame_vf=None,
                 start_time=0.0):
        self.calls["extract"] = ([t for t, _ in samples], frame_rate, start_time)
        return [Frame(t, f"F{i}", pi) for i, (t, pi) in enumerate(samples)]

    def run(self, cfg=None):
        with mock.patch.object(video_mod, "_probe_meta", self._meta), \
             mock.patch.object(video_mod, "_staggered_keyframe_probe", self._probe), \
             mock.patch.object(video_mod, "select_point_samples", self._select), \
             mock.patch.object(video_mod, "_extract_frames_resilient", self._extract), \
             mock.patch.object(video_mod, "preprocess_frames", lambda f: list(f)), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            return video_mod.probe_and_extract_keyframes("x.mp4", cfg or _make_cfg(),
                                                          threading.Event())


class TestExtractRouting(unittest.TestCase):
    def test_direct_path(self):
        h = _DirectHarness(select=[(0.0, 0), (50.0, 1)])
        _, frames = h.run()
        self.assertEqual(h.calls["probe"], (100.0, 0.0))
        self.assertEqual(h.calls["select"], (100.0, [0.0, 50.0], 5, 3))
        self.assertEqual(h.calls["extract"], ([0.0, 50.0], 24.0, 0.0))
        self.assertEqual(frames, [Frame(0.0, "F0", 0), Frame(50.0, "F1", 1)])

    def test_start_time_passed_to_concat(self):
        h = _DirectHarness(meta=dict(_META_MP4, start_time=2.8))
        h.run()
        self.assertEqual(h.calls["probe"], (100.0, 2.8))
        self.assertEqual(h.calls["extract"][2], 2.8)

    def test_duration_falls_back_to_stream_duration(self):
        meta = dict(_META_MP4, duration=0.0,
                    video={"frame_rate": 24.0, "duration": 123.0})
        h = _DirectHarness(meta=meta)
        h.run()
        self.assertEqual(h.calls["probe"], (123.0, 0.0))
        self.assertEqual(h.calls["select"][0], 123.0)

    def test_zero_duration_single_sample(self):
        meta = dict(_META_MP4, duration=0.0, video={"frame_rate": 24.0})
        h = _DirectHarness(meta=meta)
        h.run()
        self.assertNotIn("probe", h.calls)
        self.assertNotIn("select", h.calls)
        self.assertEqual(h.calls["extract"], ([0.0], 24.0, 0.0))

    def test_slow_ext_routes_to_slow(self):
        with mock.patch.object(video_mod, "_probe_and_extract_slow",
                               return_value=({"duration": 1.0}, [])) as slow, \
             mock.patch.object(video_mod, "_probe_and_extract_direct",
                               side_effect=AssertionError("不应进入 direct")), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            meta, frames = video_mod.probe_and_extract_keyframes(
                "x.mpg", _make_cfg(), threading.Event())
        self.assertEqual(meta, {"duration": 1.0})
        self.assertEqual(frames, [])
        self.assertEqual(slow.call_args[0][4], 3)  # per_point = frames_per_point

    def test_point_slow_ext_routes(self):
        with mock.patch.object(video_mod, "_probe_and_extract_slow",
                               return_value=({}, [])) as slow, \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            video_mod.probe_and_extract_point_keyframes("x.rm", _make_cfg(),
                                                        threading.Event())
        self.assertEqual(slow.call_args[0][4], 1)  # 点位路径每点 1 帧

    def test_missing_tools(self):
        with mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", None), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", None):
            self.assertEqual(
                video_mod.probe_and_extract_keyframes("x.mp4", _make_cfg(),
                                                      threading.Event()), ({}, []))

    def test_cancel_before_start(self):
        ev = threading.Event()
        ev.set()
        self.assertEqual(
            video_mod.probe_and_extract_keyframes("x.mp4", _make_cfg(), ev), ({}, []))


class TestPointKeyframes(unittest.TestCase):
    """点位短读：关键帧按最近点位归号，供同点去重与每点取帧。"""

    def _run(self, key_ts):
        captured = {}

        def fake_extract(path, samples, config, stop, frame_rate, frame_vf=None,
                         start_time=0.0):
            captured["samples"] = list(samples)
            return [Frame(t, f"F{i}", pi) for i, (t, pi) in enumerate(samples)]

        with mock.patch.object(video_mod, "_probe_meta", lambda p, s: dict(_META_MP4)), \
             mock.patch.object(video_mod, "_point_key_ts", lambda *a: list(key_ts)), \
             mock.patch.object(video_mod, "_extract_frames_resilient", fake_extract), \
             mock.patch.object(video_mod, "preprocess_frames", lambda f: list(f)), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            video_mod.probe_and_extract_point_keyframes("x.mp4", _make_cfg(),
                                                        threading.Event())
        return captured["samples"]

    def test_same_point_keyframes_share_index(self):
        # 点位 50 附近 3 个关键帧 → 同一索引，Tagger 只取一帧
        samples = self._run([49.0, 50.5, 52.0])
        self.assertEqual([pi for _, pi in samples], [2, 2, 2])
        self.assertEqual(len(per_point_frames([Frame(t, "b", pi) for t, pi in samples])), 1)

    def test_keyframes_split_by_nearest_point(self):
        # 100s / 5 点位 → positions [0, 25, 50, 75, 100]
        self.assertEqual(self._run([0.0, 25.5, 74.0, 99.0]),
                         [(0.0, 0), (25.5, 1), (74.0, 3), (99.0, 4)])


class TestBisectFallback(unittest.TestCase):
    def test_bad_segment_bisects_to_single_frame(self):
        samples = [(float(i), 0) for i in range(8)]
        concat_calls = []

        def fake_concat(path, chunk, config, stop, frame_rate, frame_vf=None,
                        start_time=0.0):
            ts = [t for t, _ in chunk]
            concat_calls.append(ts)
            if len(ts) > 1 and 2.0 in ts:  # 含坏段的多段 concat 配帧不齐
                return None
            if ts == [2.0]:                # 坏段单跑 concat 也失败
                return None
            return [Frame(t, f"J{t}", pi) for t, pi in chunk]

        def fake_frame(path, ts, pi, config, stop, frame_vf=None):
            return Frame(ts, f"P{ts}", pi)

        with mock.patch.object(video_mod, "_extract_frames_concat", fake_concat), \
             mock.patch.object(video_mod, "_extract_frame", fake_frame):
            frames = video_mod._extract_frames_resilient(
                "x.mp4", samples, _make_cfg(), threading.Event(), 24.0)
        self.assertEqual([f.b64 for f in frames],
                         ["J0.0", "J1.0", "P2.0", "J3.0",
                          "J4.0", "J5.0", "J6.0", "J7.0"])
        self.assertEqual(concat_calls, [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                                        [0.0, 1.0, 2.0, 3.0], [0.0, 1.0],
                                        [2.0, 3.0], [2.0], [3.0],
                                        [4.0, 5.0, 6.0, 7.0]])

    def test_no_samples(self):
        self.assertEqual(
            video_mod._extract_frames_resilient(
                "x.mp4", [], _make_cfg(), threading.Event(), 24.0), [])


class TestSingleFrameSubprocess(unittest.TestCase):
    def test_nudge_applied(self):
        captured = {}

        def fake_run(cmd, timeout, stop):
            captured["cmd"] = cmd
            return 0, b"\xff\xd8\xff\xe0tail", b""

        with mock.patch.object(video_mod, "run_subprocess_with_cancel", fake_run):
            jpeg = video_mod._extract_single_frame("v.mp4", 5.5, "scale",
                                                   threading.Event())
        self.assertIsNotNone(jpeg)
        idx = captured["cmd"].index("-ss")
        self.assertEqual(captured["cmd"][idx + 1], "5.550000")


class TestParseFormatStartTime(unittest.TestCase):
    def test_start_time_parsed(self):
        meta = video_mod._parse_format({"duration": "10", "start_time": "1.442000"})
        self.assertAlmostEqual(meta["start_time"], 1.442)

    def test_start_time_missing_is_zero(self):
        meta = video_mod._parse_format({"duration": "10"})
        self.assertEqual(meta["start_time"], 0.0)

    def test_start_time_negative_clamped(self):
        meta = video_mod._parse_format({"start_time": "-0.5"})
        self.assertEqual(meta["start_time"], 0.0)


if __name__ == "__main__":
    unittest.main()
