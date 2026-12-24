import json
import sys
import threading
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import video as video_mod
from batch_rename.config import Config
from batch_rename.utils import to_long_path
from batch_rename.video import (select_point_samples,
                                _parse_frame_rate, _parse_format, _parse_streams,
                                _anchor_keyframe_indices, _frame_tau,
                                _kf_from_csv_line, _point_positions, _point_regions,
                                probe_meta, _staggered_keyframe_probe,
                                _write_ffconcat_script)


class TestParseFormatCreationTime(unittest.TestCase):
    def test_microseconds_preserved(self):
        meta = _parse_format({"tags": {"creation_time": "2023-06-01T10:00:00.000000Z"}})
        self.assertEqual(meta["creation_time"], "2023-06-01T10:00:00.000000Z")

    def test_no_microseconds_preserved(self):
        meta = _parse_format({"tags": {"creation_time": "2023-06-01T10:00:00Z"}})
        self.assertEqual(meta["creation_time"], "2023-06-01T10:00:00Z")

    def test_zero_placeholder_filtered(self):
        meta = _parse_format({"tags": {"creation_time": "0000-00-00T00:00:00.000000Z"}})
        self.assertEqual(meta["creation_time"], "")

    def test_empty(self):
        meta = _parse_format({"tags": {}})
        self.assertEqual(meta["creation_time"], "")


class TestParseFrameRate(unittest.TestCase):
    def test_fraction(self):
        self.assertAlmostEqual(_parse_frame_rate("30000/1001"), 29.97, places=2)

    def test_plain(self):
        self.assertEqual(_parse_frame_rate("25"), 25.0)

    def test_empty(self):
        self.assertEqual(_parse_frame_rate(""), 0.0)

    def test_zero_denominator(self):
        self.assertEqual(_parse_frame_rate("0/0"), 0.0)

    def test_avg_frame_rate_preferred(self):
        res = _parse_streams({"streams": [{
            "codec_type": "video", "avg_frame_rate": "30000/1001", "r_frame_rate": "1000/1",
        }]})
        self.assertAlmostEqual(res["video"]["frame_rate"], 29.97, places=2)

    def test_r_frame_rate_fallback(self):
        res = _parse_streams({"streams": [{
            "codec_type": "video", "avg_frame_rate": "0/0", "r_frame_rate": "25/1",
        }]})
        self.assertEqual(res["video"]["frame_rate"], 25.0)

    def test_frame_tau_clamped(self):
        self.assertEqual(_frame_tau(1000.0), 0.01)
        self.assertEqual(_frame_tau(2.0), 0.1)
        self.assertEqual(_frame_tau(0.0), 0.033)


class TestSelectPointSamplesNoKeyframes(unittest.TestCase):
    def test_no_keyframes_no_samples(self):
        self.assertEqual(select_point_samples(100.0, [], 5, 1), [])
        self.assertEqual(select_point_samples(100.0, [], 5, 3), [])

    def test_mixed_regions_kf_and_skip(self):
        s = select_point_samples(100.0, [10.0], 5, 1)
        self.assertEqual(s, [(10.0, 0)])

    def test_no_duration_uniform_over_keyframes(self):
        self.assertEqual(select_point_samples(0.0, [2.0, 4.0, 6.0, 8.0], 3, 1),
                         [(2.0, 0), (6.0, 1), (8.0, 2)])
        self.assertEqual(select_point_samples(0.0, [2.0, 4.0], 3, 1),
                         [(2.0, 0), (4.0, 1)])

    def test_no_duration_no_keyframes_first_frame(self):
        self.assertEqual(select_point_samples(0.0, [], 3, 1), [(0.0, 0)])


class TestAnchors(unittest.TestCase):
    def test_anchor_indices(self):
        self.assertEqual(_anchor_keyframe_indices(100, 5), [0, 25, 50, 74, 99])


class TestKfFromCsvLine(unittest.TestCase):
    def test_keyframe(self):
        self.assertEqual(_kf_from_csv_line(b"1.234567,K_"), 1.234567)

    def test_non_keyframe(self):
        self.assertIsNone(_kf_from_csv_line(b"1.234567,__"))

    def test_invalid_lines(self):
        self.assertIsNone(_kf_from_csv_line(b"N/A,K"))
        self.assertIsNone(_kf_from_csv_line(b"abc,K"))
        self.assertIsNone(_kf_from_csv_line(b"1.0"))
        self.assertIsNone(_kf_from_csv_line(b"-0.5,K"))


class TestPointRegions(unittest.TestCase):
    def test_short_video_tiles(self):
        regions = _point_regions(20.0, 5)
        self.assertEqual([(round(lo, 3), round(hi, 3)) for _, _, lo, hi in regions],
                         [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0),
                          (12.0, 16.0), (16.0, 20.0)])

    def test_single_point(self):
        regions = _point_regions(6.0, 1)
        self.assertEqual([(round(lo, 3), round(hi, 3)) for _, _, lo, hi in regions],
                         [(0.0, 6.0)])

    def test_radius_independent_of_frame_quota(self):
        regions = _point_regions(1000.0, 5)
        self.assertEqual([(round(lo, 3), round(hi, 3)) for _, _, lo, hi in regions],
                         [(66.667, 133.333), (266.667, 333.333), (466.667, 533.333),
                          (666.667, 733.333), (866.667, 933.333)])

    def test_radius_grows_with_spacing(self):
        regions = _point_regions(1800.0, 9)
        self.assertEqual([(round(lo, 1), round(hi, 1)) for _, _, lo, hi in regions[:2]],
                         [(66.7, 133.3), (266.7, 333.3)])

    def test_radius_capped(self):
        regions = _point_regions(7200.0, 9)
        self.assertEqual([(round(lo, 1), round(hi, 1)) for _, _, lo, hi in regions[:2]],
                         [(340.0, 460.0), (1140.0, 1260.0)])

    def test_radius_floor_between(self):
        regions = _point_regions(180.0, 9)
        self.assertEqual([(round(lo, 1), round(hi, 1)) for _, _, lo, hi in regions[1:2]],
                         [(25.0, 35.0)])


class TestSelectPointSamples(unittest.TestCase):
    def test_each_position_contributes(self):
        kf = [14.0, 16.0, 48.0, 50.5, 52.0, 82.0, 83.0]
        ts = select_point_samples(100.0, kf, 3, 2)
        self.assertEqual(ts, [(14.0, 0), (16.0, 0), (48.0, 1), (52.0, 1), (82.0, 2)])

    def test_cluster_does_not_steal_other_positions(self):
        kf = [16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 58.0, 61.0, 98.0, 101.0, 138.0, 141.0, 179.0]
        ts = select_point_samples(200.0, kf, 5, 2)
        near = {p: [t for t, _ in ts if abs(t - p) <= 7] for p in (20, 60, 100, 140, 180)}
        self.assertTrue(all(near[p] for p in near), f"有点位没帧: {near}")
        self.assertEqual(ts, [(16.0, 0), (20.0, 0), (58.0, 1), (61.0, 1), (98.0, 2),
                              (101.0, 2), (138.0, 3), (141.0, 3), (179.0, 4)])

    def test_per_point_one_nearest_to_position(self):
        kf = [15.0, 17.0, 48.0, 50.5, 52.0, 84.0]
        ts = select_point_samples(100.0, kf, 3, 1)
        self.assertEqual(ts, [(17.0, 0), (50.5, 1), (84.0, 2)])

    def test_short_video_points_do_not_collapse(self):
        ts = select_point_samples(20.0, [2.0, 6.0, 10.0, 14.0], 5, 3)
        self.assertEqual([(round(t, 3), pi) for t, pi in ts],
                         [(2.0, 0), (6.0, 1), (10.0, 2), (14.0, 3)])

    def test_gap_filter_skips_partition(self):
        ts = select_point_samples(20.0, [6.4, 6.9], 3, 2)
        self.assertEqual(ts, [(6.4, 0)])

    def test_no_duration_gap_filter(self):
        self.assertEqual(select_point_samples(0.0, [1.0, 1.5, 3.0], 3, 1),
                         [(1.0, 0), (3.0, 1)])


class TestWriteFfconcatScript(unittest.TestCase):
    def _read(self, path):
        with open(path, encoding="utf-8") as f:
            content = f.read()
        Path(path).unlink()
        return content

    def test_plain_path(self):
        script = _write_ffconcat_script(r"D:\a\b.mp4", [(10.0, 10.02)])
        lp = to_long_path(r"D:\a\b.mp4")
        self.assertEqual(
            self._read(script),
            "ffconcat version 1.0\n"
            f"file '{lp}'\n"
            "inpoint 10.000000\noutpoint 10.020000\nduration 1.0\n")

    def test_quote_in_path_escaped(self):
        raw = r"D:\x\quote'video.mp4"
        script = _write_ffconcat_script(raw, [(0.0, 0.02)])
        lp = to_long_path(raw).replace("'", "'\\''")
        self.assertIn(f"file '{lp}'", self._read(script))


class TestProbeMeta(unittest.TestCase):
    def test_parses_meta(self):
        meta_json = json.dumps(
            {"format": {"duration": "90.0", "format_name": "matroska"},
             "streams": []}).encode()
        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               return_value=(0, meta_json, b"")):
            meta = probe_meta("Z:\\a.mkv", threading.Event())
        self.assertEqual(meta["duration"], 90.0)

    def test_nonzero_rc_returns_empty(self):
        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               return_value=(1, b"{}", b"")):
            self.assertEqual(probe_meta("Z:\\a.mkv", threading.Event()), {})

    def test_cancel_returns_empty(self):
        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               return_value=(None, None, None)):
            self.assertEqual(probe_meta("Z:\\a.mkv", threading.Event()), {})


class TestStaggeredKeyframeProbe(unittest.TestCase):
    def test_targets_and_coordinates(self):
        cfg = Config(sampling_points=2, frames_per_point=3)
        specs = []

        def fake_run(cmd, timeout, stop_event):
            specs.append(cmd[cmd.index("-read_intervals") + 1])
            return 0, b"26.442,K_\n76.442,K_\n", b""

        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               side_effect=fake_run):
            kf = _staggered_keyframe_probe("Z:\\a.mp4", cfg, threading.Event(),
                                           100.0, 1.442)
        self.assertEqual(kf, [25.0, 75.0])
        # 2 分区 × 4 右偏目标（不含 lo，含 p 与 hi）
        self.assertEqual(len(specs[0].split(",")), 8)
        targets = [round(float(x.split("%")[0]) - 1.442, 3) for x in specs[0].split(",")]
        for _, p, lo, hi in _point_regions(100.0, 2):
            self.assertNotIn(round(lo, 3), targets)
            self.assertIn(round(p, 3), targets)
            self.assertIn(round(hi, 3), targets)

    def test_probe_failure_returns_none(self):
        cfg = Config(sampling_points=2, frames_per_point=3)
        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               return_value=(1, b"", b"")):
            self.assertIsNone(_staggered_keyframe_probe("Z:\\a.mkv", cfg,
                                                        threading.Event(), 100.0, 0.0))

    def _targets(self, cfg, duration, start_time):
        specs = []

        def fake_run(cmd, timeout, stop_event):
            specs.append(cmd[cmd.index("-read_intervals") + 1])
            return 0, b"", b""

        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               side_effect=fake_run):
            _staggered_keyframe_probe("Z:\\a.mp4", cfg, threading.Event(),
                                      duration, start_time)
        return [round(float(x.split("%")[0]) - start_time, 3)
                for x in specs[0].split(",")]

    def test_point_itself_probed(self):
        targets = self._targets(Config(sampling_points=7, frames_per_point=1),
                                3600.0, 1.442)
        for p in _point_positions(3600.0, 7):
            self.assertIn(round(p, 3), targets)
        self.assertEqual(len(targets), 14)


class TestSlowPath(unittest.TestCase):
    def test_select_skips_non_keyframes_except_rv(self):
        def cmd_for(name):
            calls = []

            def fake_run(cmd, timeout, stop_event):
                calls.append(cmd)
                return 1, None, b""

            with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                                   side_effect=fake_run):
                video_mod._extract_frames_select(name, 60.0, Config(),
                                                 threading.Event(), 2)
            return calls[0]

        ts_cmd = cmd_for("a.ts")
        self.assertIn("-skip_frame", ts_cmd)
        self.assertNotIn("-threads", ts_cmd)
        self.assertNotIn("key*(", ts_cmd[ts_cmd.index("-vf") + 1])

        rm_cmd = cmd_for("a.rm")
        self.assertNotIn("-skip_frame", rm_cmd)
        self.assertIn("key*(", rm_cmd[rm_cmd.index("-vf") + 1])

    def test_select_pairs_showinfo_pts_and_picks_samples(self):
        j1 = b"\xff\xd8AAA\xff\xd9"
        j2 = b"\xff\xd8BBB\xff\xd9"
        j3 = b"\xff\xd8CCC\xff\xd9"
        stderr = (b"Parsed_showinfo_2 n:0 pts_time:10.0\n"
                  b"Parsed_showinfo_2 n:1 pts_time:50.0\n"
                  b"Parsed_showinfo_2 n:2 pts_time:90.0\n")
        with mock.patch.object(video_mod, "run_subprocess_with_cancel",
                               return_value=(0, j1 + j2 + j3, stderr)):
            frames = video_mod._extract_frames_select(
                "a.ts", 100.0, Config(sampling_points=5, frames_per_point=1),
                threading.Event(), 1)
        self.assertEqual(frames, [(10.0, j1, 0), (50.0, j2, 2), (90.0, j3, 4)])


class TestFindToolWingetPackages(unittest.TestCase):
    def test_packages_layout(self):
        import os
        import tempfile
        from batch_rename import dependencies
        with tempfile.TemporaryDirectory() as td:
            bin_dir = (Path(td) / "Microsoft" / "WinGet" / "Packages"
                       / "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
                       / "ffmpeg-7.1-full_build" / "bin")
            bin_dir.mkdir(parents=True)
            exe = bin_dir / "ffmpeg.exe"
            exe.write_bytes(b"")
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": td}), \
                 mock.patch("platform.system", return_value="Windows"), \
                 mock.patch("shutil.which", return_value=None):
                self.assertEqual(dependencies.find_tool("ffmpeg"), str(exe))


if __name__ == "__main__":
    unittest.main()
