"""抽帧路由测试。"""
import sys
import threading
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import video as video_mod
from batch_rename.config import Config
from batch_rename.types import Frame
from batch_rename.utils import to_long_path
from gui_app.tagger import per_point_frames


def _make_cfg():
    return Config(sampling_points=5, frames_per_point=3)


_META_MP4 = {"duration": 100.0, "start_time": 0.0, "format_name": "matroska,webm",
             "video": {"frame_rate": 24.0}, "audio": []}


class _DirectHarness:
    """记录 direct 路径各阶段调用参数。"""

    def __init__(self, meta=None, key_ts=None, select=None):
        self.meta = dict(meta or _META_MP4)
        self.key_ts = [10.0, 50.0] if key_ts is None else list(key_ts)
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

    def _extract(self, path, samples, config, stop, frame_rate,
                 start_time=0.0, duration=0.0):
        self.calls["extract"] = ([t for t, _ in samples], frame_rate, start_time, duration)
        return [(t, f"F{i}".encode(), pi) for i, (t, pi) in enumerate(samples)]

    def _preprocess(self, raw_frames, max_side=None):
        self.calls["max_side"] = max_side
        return [Frame(t, j.decode(), pi) for t, j, pi in raw_frames]

    def run(self, cfg=None):
        with mock.patch.object(video_mod, "_probe_meta", self._meta), \
             mock.patch.object(video_mod, "_staggered_keyframe_probe", self._probe), \
             mock.patch.object(video_mod, "select_point_samples", self._select), \
             mock.patch.object(video_mod, "_extract_frames_resilient", self._extract), \
             mock.patch.object(video_mod, "preprocess_frames", self._preprocess), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            return video_mod.probe_and_extract_keyframes("x.mp4", cfg or _make_cfg(),
                                                          threading.Event())


class TestExtractRouting(unittest.TestCase):
    def test_direct_path(self):
        h = _DirectHarness(select=[(10.0, 0), (50.0, 2)])
        _, frames = h.run()
        self.assertEqual(h.calls["probe"], (100.0, 0.0))
        self.assertEqual(h.calls["select"], (100.0, [10.0, 50.0], 5, 3))
        self.assertEqual(h.calls["extract"], ([10.0, 50.0], 24.0, 0.0, 100.0))
        self.assertEqual(h.calls["max_side"], 672)
        self.assertEqual(frames, [Frame(10.0, "F0", 0), Frame(50.0, "F1", 2)])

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
        self.assertEqual(h.calls["extract"], ([0.0], 24.0, 0.0, 0.0))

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
        self.assertEqual(slow.call_args[0][3], 3)

    def test_point_slow_ext_routes(self):
        with mock.patch.object(video_mod, "_probe_and_extract_slow",
                               return_value=({}, [])) as slow, \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            video_mod.probe_and_extract_point_keyframes("x.rm", _make_cfg(),
                                                        threading.Event())
        self.assertEqual(slow.call_args[0][3], 1)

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
    def _run(self, key_ts):
        captured = {}

        def fake_extract(path, samples, config, stop, frame_rate,
                         start_time=0.0, duration=0.0):
            captured["samples"] = list(samples)
            return [(t, f"F{i}".encode(), pi) for i, (t, pi) in enumerate(samples)]

        with mock.patch.object(video_mod, "_probe_meta", lambda p, s: dict(_META_MP4)), \
             mock.patch.object(video_mod, "_point_key_ts", lambda *a: list(key_ts)), \
             mock.patch.object(video_mod, "_extract_frames_resilient", fake_extract), \
             mock.patch.object(video_mod, "preprocess_frames",
                               lambda f, max_side=None: [Frame(t, j.decode(), pi) for t, j, pi in f]), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"), \
             mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"):
            video_mod.probe_and_extract_point_keyframes("x.mp4", _make_cfg(),
                                                        threading.Event())
        return captured["samples"]

    def test_same_point_keyframes_share_index(self):
        samples = self._run([49.0, 50.5, 52.0])
        self.assertEqual([pi for _, pi in samples], [2, 2, 2])
        self.assertEqual(len(per_point_frames([Frame(t, "b", pi) for t, pi in samples])), 1)

    def test_keyframes_split_by_nearest_point(self):
        self.assertEqual(self._run([9.0, 31.5, 69.0, 91.0]),
                         [(9.0, 0), (31.5, 1), (69.0, 3), (91.0, 4)])


class TestBisectFallback(unittest.TestCase):
    def test_bad_segment_bisects_to_single_frame(self):
        samples = [(float(i), 0) for i in range(8)]
        concat_calls = []

        def fake_concat(path, chunk, config, stop, frame_rate, start_time=0.0):
            ts = [t for t, _ in chunk]
            concat_calls.append(ts)
            if 2.0 in ts:
                return None, len(ts) - 1
            return [(t, f"J{t}".encode(), pi) for t, pi in chunk], len(ts)

        def fake_frame(path, ts, pi, config, stop, duration=0.0):
            return (ts, f"P{ts}".encode(), pi)

        with mock.patch.object(video_mod, "_extract_frames_concat", fake_concat), \
             mock.patch.object(video_mod, "_extract_frame", fake_frame):
            frames = video_mod._extract_frames_resilient(
                "x.mp4", samples, _make_cfg(), threading.Event(), 24.0)
        self.assertEqual([j.decode() for _, j, _ in frames],
                         ["J0.0", "J1.0", "P2.0", "P3.0",
                          "J4.0", "J5.0", "J6.0", "J7.0"])
        self.assertEqual(concat_calls, [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                                        [0.0, 1.0, 2.0, 3.0], [0.0, 1.0],
                                        [2.0, 3.0],
                                        [4.0, 5.0, 6.0, 7.0]])

    def test_zero_produced_skips_bisect(self):
        samples = [(float(i), 0) for i in range(4)]
        concat_calls = []

        def fake_concat(path, chunk, config, stop, frame_rate, start_time=0.0):
            concat_calls.append(len(chunk))
            return None, 0

        def fake_frame(path, ts, pi, config, stop, duration=0.0):
            return (ts, f"P{ts}".encode(), pi)

        with mock.patch.object(video_mod, "_extract_frames_concat", fake_concat), \
             mock.patch.object(video_mod, "_extract_frame", fake_frame):
            frames = video_mod._extract_frames_resilient(
                "x.mp4", samples, _make_cfg(), threading.Event(), 24.0)
        self.assertEqual(concat_calls, [4])
        self.assertEqual([j.decode() for _, j, _ in frames], ["P0.0", "P1.0", "P2.0", "P3.0"])

    def test_single_sample_skips_concat(self):
        with mock.patch.object(video_mod, "_extract_frames_concat",
                               side_effect=AssertionError("单帧不应走 concat")), \
             mock.patch.object(video_mod, "_extract_frame",
                               return_value=(1.0, b"P1", 0)):
            frames = video_mod._extract_frames_resilient(
                "x.mp4", [(1.0, 0)], _make_cfg(), threading.Event(), 24.0)
        self.assertEqual(frames, [(1.0, b"P1", 0)])

    def test_no_samples(self):
        self.assertEqual(
            video_mod._extract_frames_resilient(
                "x.mp4", [], _make_cfg(), threading.Event(), 24.0), [])


class TestConcatPtsValidation(unittest.TestCase):
    def _run_concat(self, pts_vals):
        jpegs = [f"\xff\xd8J{i}\xff\xd9".encode("latin1") for i in range(len(pts_vals))]
        stderr = "".join(f"Parsed_showinfo_1 n:{i} pts_time:{p}\n"
                         for i, p in enumerate(pts_vals)).encode()
        samples = [(float(i * 10), i) for i in range(len(pts_vals))]
        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               return_value=(0, b"".join(jpegs), stderr)):
            return video_mod._extract_frames_concat(
                "x.mp4", samples, _make_cfg(), threading.Event(), 24.0)

    def test_out_of_order_open_gop_restored(self):
        frames, produced = self._run_concat([1.084, 0.084, 3.084, 2.084])
        self.assertEqual(produced, 4)
        self.assertEqual([j for _, j, _ in frames],
                         [b"\xff\xd8J1\xff\xd9", b"\xff\xd8J0\xff\xd9",
                          b"\xff\xd8J3\xff\xd9", b"\xff\xd8J2\xff\xd9"])

    def test_non_grid_pts_rejected(self):
        frames, produced = self._run_concat([0.0, 1.0, 3.0, 3.958])
        self.assertIsNone(frames)
        self.assertEqual(produced, 4)

    def test_duplicate_pts_rejected(self):
        frames, produced = self._run_concat([0.0, 1.0, 1.0])
        self.assertIsNone(frames)
        self.assertEqual(produced, 3)


class TestSingleFrameSubprocess(unittest.TestCase):
    def test_nudge_and_clamp_applied(self):
        captured = {}

        def fake_run(cmd, timeout, stop):
            captured["cmd"] = cmd
            return 0, b"\xff\xd8\xff\xe0tail", b""

        with mock.patch.object(video_mod, "run_subprocess_with_cancel", fake_run):
            jpeg = video_mod._extract_single_frame("v.mp4", 5.5, "scale",
                                                   threading.Event(), duration=10.0)
        self.assertIsNotNone(jpeg)
        self.assertIn("-threads", captured["cmd"])
        self.assertEqual(captured["cmd"][captured["cmd"].index("-ss") + 1], "5.550000")
        self.assertEqual(captured["cmd"][captured["cmd"].index("-i") + 1], to_long_path("v.mp4"))

        with mock.patch.object(video_mod, "run_subprocess_with_cancel", fake_run):
            video_mod._extract_single_frame("v.mp4", 9.98, "scale",
                                            threading.Event(), duration=10.0)
        self.assertEqual(captured["cmd"][captured["cmd"].index("-ss") + 1], "9.950000")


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
