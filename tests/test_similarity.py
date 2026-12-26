"""similarity.py 纯逻辑单测：哈希 / IQR / 匹配 / 对齐 / 聚组（合成指纹，不依赖 ffmpeg）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import similarity as sim


def _f(t, h):
    return (float(t), h)


FULL = (1 << 64) - 1


def _non_flat_frame(high=100, low=0):
    return bytes([low, high] * 36)


class TestDhash(unittest.TestCase):
    def test_all_decreasing_sets_all_bits(self):
        b = bytes(list(range(8, -1, -1)) * 8)
        self.assertEqual(sim.dhash_gray(b), FULL)

    def test_all_increasing_clears_all_bits(self):
        b = bytes(list(range(9)) * 8)
        self.assertEqual(sim.dhash_gray(b), 0)

    def test_is_flat_iqr(self):
        self.assertTrue(sim._is_flat(bytes([5] * 72)))
        self.assertTrue(sim._is_flat(bytes([5, 7] * 36)))
        # 大面积暗场 + 小面积亮色水印：IQR 为 0，仍判定平坦
        dark_with_logo = bytes([10] * 64 + [250] * 8)
        self.assertTrue(sim._is_flat(dark_with_logo))
        self.assertFalse(sim._is_flat(_non_flat_frame()))

    def test_frames_from_raw_skips_flat_and_stamps_time(self):
        f1 = _non_flat_frame(100, 0)
        flat = bytes([10] * 64 + [250] * 8)
        frames = sim._frames_from_raw(f1 + flat + f1, 10)
        self.assertEqual([t for t, _ in frames], [10.0, 12.0])


class TestMatchCountMap(unittest.TestCase):
    @staticmethod
    def _mix(t):
        return (t * 0x9E3779B97F4A7C15) & FULL

    def test_shift_match(self):
        a = [_f(t, self._mix(t)) for t in range(10)]
        b_map = {t + 3: self._mix(t) for t in range(10)}
        self.assertEqual(sim._match_count_map(a, b_map, 3), 10)
        self.assertEqual(sim._match_count_map(a, b_map, 0), 0)

    def test_hamming_threshold(self):
        self.assertEqual(sim._match_count_map([_f(0, 0)], {0: 0b0011}, 0), 1)
        self.assertEqual(sim._match_count_map([_f(0, 0)], {0: FULL}, 0), 0)

    def test_empty(self):
        self.assertEqual(sim._match_count_map([], {0: 1}, 0), 0)
        self.assertEqual(sim._match_count_map([_f(0, 1)], {}, 0), 0)


class TestMatchPoints(unittest.TestCase):
    def test_quick_accepts_single_close_point(self):
        fa = {1: [_f(10, 0x0)], 2: [_f(20, 0x0)]}
        fb = {1: [_f(10, FULL)], 2: [_f(20, 0x3FF)]}  # 距离 10 <= 14
        r = sim.match_points(fa, fb, (1, 2), quick=True)
        self.assertIsNotNone(r)
        self.assertEqual(r.matched_bins, 1)

    def test_quick_rejects_all_far(self):
        fa = {1: [_f(10, 0x0)], 2: [_f(20, 0x0)]}
        fb = {1: [_f(10, FULL)], 2: [_f(20, FULL)]}
        self.assertIsNone(sim.match_points(fa, fb, (1, 2), quick=True))

    def test_full_accepts_three_hits_or_two_tight(self):
        fa = {i: [_f(i * 10, 0x0)] for i in range(5)}
        # 3 个距离 10（<=12）命中
        fb3 = {0: [_f(0, 0x3FF)], 1: [_f(10, 0x3FF)], 2: [_f(20, 0x3FF)],
               3: [_f(30, FULL)], 4: [_f(40, FULL)]}
        r3 = sim.match_points(fa, fb3, (0, 1, 2, 3, 4), quick=False)
        self.assertIsNotNone(r3)
        self.assertEqual(r3.matched_bins, 3)

        # 2 个距离 3（<=5）紧命中
        fb2 = {0: [_f(0, 0b111)], 1: [_f(10, 0b111)],
               2: [_f(20, FULL)], 3: [_f(30, FULL)], 4: [_f(40, FULL)]}
        r2 = sim.match_points(fa, fb2, (0, 1, 2, 3, 4), quick=False)
        self.assertIsNotNone(r2)
        self.assertEqual(r2.matched_bins, 2)

    def test_full_rejects_insufficient_hits(self):
        fa = {i: [_f(i * 10, 0x0)] for i in range(5)}
        fb = {0: [_f(0, 0x0)], 1: [_f(10, 0x3FF)],
              2: [_f(20, FULL)], 3: [_f(30, FULL)], 4: [_f(40, FULL)]}
        self.assertIsNone(sim.match_points(fa, fb, (0, 1, 2, 3, 4), quick=False))


class TestResolution(unittest.TestCase):
    def test_aspect_ratio(self):
        self.assertAlmostEqual(sim.aspect_ratio("1920x1080"), 16 / 9)
        self.assertEqual(sim.aspect_ratio("bogus"), 0.0)
        self.assertEqual(sim.aspect_ratio("100x0"), 0.0)

    def test_res_area(self):
        self.assertEqual(sim._res_area("1920x1080"), 1920 * 1080)
        self.assertEqual(sim._res_area("bogus"), 0)


class TestScanMode(unittest.TestCase):
    def test_flat_tol_when_not_tiered(self):
        self.assertEqual(sim.NORMAL.dur_tol_for(30.0), 15.0)
        self.assertEqual(sim.EXTREME.dur_tol_for(30.0), 35.0)

    def test_tiered_tol_fast(self):
        self.assertEqual(sim.FAST.dur_tol_for(30.0), 1.0)
        self.assertEqual(sim.FAST.dur_tol_for(120.0), 1.5)
        self.assertEqual(sim.FAST.dur_tol_for(180.0), 2.5)
        self.assertEqual(sim.FAST.dur_tol_for(300.0), 2.5)

    def test_aspect_flags(self):
        self.assertTrue(sim.FAST.check_aspect)
        self.assertTrue(sim.NORMAL.check_aspect)
        self.assertFalse(sim.EXTREME.check_aspect)


class TestClusterGroups(unittest.TestCase):
    def _meta(self, res="1920x1080", codec="h264", size=100, duration=100.0, has_audio=True):
        return {"resolution": res, "codec": codec, "size": size,
                "duration": duration, "has_audio": has_audio}

    def test_union_of_edges(self):
        metas = {k: self._meta() for k in ("a.mp4", "b.mp4", "c.mp4")}
        r = sim.AlignResult(0, 5, 5, 25)
        groups = sim.cluster_groups(metas, [("a.mp4", "b.mp4", r), ("b.mp4", "c.mp4", r)])
        self.assertEqual(len(groups), 1)
        self.assertEqual(sorted(groups[0]["paths"]), ["a.mp4", "b.mp4", "c.mp4"])
        self.assertNotIn("extras", groups[0])

    def test_disconnected_stay_separate(self):
        metas = {k: self._meta() for k in ("a.mp4", "b.mp4", "c.mp4", "d.mp4")}
        r = sim.AlignResult(0, 5, 5, 25)
        groups = sim.cluster_groups(metas, [("a.mp4", "b.mp4", r), ("c.mp4", "d.mp4", r)])
        self.assertEqual(len(groups), 2)

    def test_keep_prefers_audio_then_area(self):
        metas = {
            "silent_4k.mp4": self._meta(res="3840x2160", has_audio=False),
            "land_1080.mp4": self._meta(res="1920x1080", has_audio=True),
            "port_720.mp4": self._meta(res="720x1280", has_audio=True),
        }
        r = sim.AlignResult(0, 5, 5, 25)
        groups = sim.cluster_groups(metas, [("silent_4k.mp4", "land_1080.mp4", r),
                                            ("land_1080.mp4", "port_720.mp4", r)])
        self.assertEqual(groups[0]["keeps"], ["land_1080.mp4"])

    def test_keep_prefers_standard_container_and_res_tier(self):
        metas = {
            "a.ts": self._meta(res="1920x1080", size=500),
            "b.mp4": self._meta(res="1920x1040", size=200),  # 面积差 < 5%，同档
        }
        r = sim.AlignResult(0, 5, 5, 25)
        groups = sim.cluster_groups(metas, [("a.ts", "b.mp4", r)])
        self.assertEqual(groups[0]["keeps"], ["b.mp4"])

    def test_keep_effective_bitrate_ignores_duration_diff(self):
        # 高码率 h264 胜过低码率 hevc；同体积 hevc 胜过 h264；不因时长短而偏向
        metas = {
            "hq_h264_long.mp4": self._meta(codec="h264", size=2000, duration=120.0),
            "lq_hevc_short.mp4": self._meta(codec="hevc", size=800, duration=100.0),
        }
        r = sim.AlignResult(0, 5, 5, 25)
        self.assertEqual(sim.cluster_groups(metas, [("hq_h264_long.mp4", "lq_hevc_short.mp4", r)])[0]["keeps"],
                         ["hq_h264_long.mp4"])

        metas2 = {
            "a_h264.mp4": self._meta(codec="h264", size=1000, duration=100.0),
            "b_hevc.mp4": self._meta(codec="hevc", size=1000, duration=100.0),
        }
        self.assertEqual(sim.cluster_groups(metas2, [("a_h264.mp4", "b_hevc.mp4", r)])[0]["keeps"],
                         ["b_hevc.mp4"])

    def test_keep_tiebreak_by_file_keep_key(self):
        metas = {
            "a/video (1).mp4": self._meta(size=1000, duration=100.0),
            "z/video.mp4": self._meta(size=1000, duration=100.0),
        }
        r = sim.AlignResult(0, 5, 5, 25)
        self.assertEqual(sim.cluster_groups(metas, [("a/video (1).mp4", "z/video.mp4", r)])[0]["keeps"],
                         ["z/video.mp4"])

    def test_keep_prefers_processed(self):
        metas = {"a.mp4": self._meta(res="1920x1080"), "b.mp4": self._meta(res="1280x720")}
        r = sim.AlignResult(0, 5, 5, 25)
        groups = sim.cluster_groups(metas, [("a.mp4", "b.mp4", r)], {"b.mp4"})
        self.assertEqual(groups[0]["keeps"], ["b.mp4"])


class TestAlign(unittest.TestCase):
    def test_quick_align_finds_shift(self):
        mix = lambda t: (t * 0x9E3779B97F4A7C15) & FULL
        fa = [_f(t, mix(t)) for t in range(20)]
        fb = [_f(t + 12, mix(t)) for t in range(20)]
        r = sim.align([fa], [fb], 12.0, 200.0, 212.0, quick=True, mode=sim.NORMAL)
        self.assertIsNotNone(r)
        self.assertEqual(r.delta, 12.0)
        self.assertEqual(r.n_bins, 1)

    def test_quick_align_unmatchable_returns_none(self):
        fa = [_f(t, 0) for t in range(20)]
        fb = [_f(t, FULL) for t in range(20)]
        self.assertIsNone(sim.align([fa], [fb], 0.0, 200.0, 200.0, quick=True, mode=sim.NORMAL))

    def test_empty_segments_return_none(self):
        self.assertIsNone(sim.align([[]], [[_f(0, 1)]], 0.0, 100.0))

    def test_align_multi_window_shift_in_normal_mode(self):
        mix = lambda t: (t * 0x9E3779B97F4A7C15) & FULL
        bases = (20, 60, 100, 140, 180)
        wins_a = [[_f(b + t, mix(b + t)) for t in range(20)] for b in bases]
        wins_b = [[_f(b + t + 12, mix(b + t)) for t in range(20)] for b in bases]
        r = sim.align(wins_a, wins_b, 12.0, 200.0, 212.0, mode=sim.NORMAL)
        self.assertIsNotNone(r)
        self.assertEqual(r.delta, 12.0)
        self.assertEqual(r.matched_bins, 5)

    def test_align_prefers_more_matched_windows_over_raw_total(self):
        mix = lambda t: (t * 0x9E3779B97F4A7C15) & FULL
        w0_a = [_f(45 + t, mix(100 + (t if t >= 6 else 0))) for t in range(15)]
        w0_b = list(w0_a)
        w2_a = [_f(135 + t, mix(300 + (t if t >= 6 else 0))) for t in range(15)]
        w2_b = list(w2_a)
        w1_a = [_f(90 + t, mix(200 + t)) for t in range(15)]
        w1_b = [_f(90 + t - 1, mix(200 + t)) for t in range(15)]
        r = sim.align([w0_a, w1_a, w2_a], [w0_b, w1_b, w2_b], 0.0, 182.0, 182.0, mode=sim.NORMAL)
        self.assertIsNotNone(r)
        self.assertEqual(r.delta, -1.0)
        self.assertEqual(r.matched_bins, 3)

    def test_match_pair_dispatches_by_mode(self):
        fa = {i: [_f(i * 10, 0x0)] for i in range(5)}
        fb = {i: [_f(i * 10, 0x1)] for i in range(5)}
        self.assertIsNotNone(sim.match_pair(fa, fb, 200.0, 200.0, mode=sim.FAST, quick=True))
        self.assertIsNotNone(sim.match_pair(fa, fb, 200.0, 200.0, mode=sim.FAST, quick=False))
        mix = lambda t: (t * 0x9E3779B97F4A7C15) & FULL
        wa = {i: [_f(i * 40 + t, mix(i * 40 + t)) for t in range(20)] for i in range(5)}
        wb = {i: [_f(i * 40 + t + 5, mix(i * 40 + t)) for t in range(20)] for i in range(5)}
        r = sim.match_pair(wa, wb, 200.0, 205.0, mode=sim.NORMAL, quick=False)
        self.assertIsNotNone(r)
        self.assertEqual(r.delta, 5.0)


if __name__ == "__main__":
    unittest.main()
