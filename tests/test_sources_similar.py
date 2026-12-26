"""similar_service 相似扫描流水线单测：预筛 / 两阶段 / 终验 / busy / 取消。

指纹全部用合成帧（mock fingerprint_windows），不依赖 ffmpeg。
"""
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app import similar_service
from gui_app.api_mixins.sources import SourcesMixin
from batch_rename import similarity as sim


def _meta(duration, res="1920x1080", codec="h264", size=1000):
    return {"duration": duration, "size": size, "resolution": res, "codec": codec,
            "audio_codec": "aac", "has_audio": True, "video": {"frame_rate": 1.0}}


def _const_frames(h, n=10):
    return [(float(t), h) for t in range(n)]


FULL64 = (1 << 64) - 1


class _SimilarTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        p = mock.patch("gui_app.similar_service.CACHE_DB_FILE",
                       self.root / "cache.db")
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)


class TestSimilarPairs(_SimilarTestBase):
    def test_duration_and_aspect_prescreen(self):
        metas = {"a": _meta(100), "b": _meta(105), "c": _meta(200), "d": _meta(100)}
        aspect = {"a": 16 / 9, "b": 16 / 9, "c": 16 / 9, "d": 4 / 3}
        order = ["a", "d", "b", "c"]
        pairs_n = similar_service._similar_pairs(order, metas, aspect, sim.NORMAL)
        self.assertEqual(pairs_n, [("a", "b")])
        pairs_e = similar_service._similar_pairs(order, metas, aspect, sim.EXTREME)
        self.assertIn(("a", "d"), pairs_e)
        self.assertIn(("d", "b"), pairs_e)

    def test_tiered_tol_fast(self):
        metas = {"a": _meta(50.0), "b": _meta(50.8), "c": _meta(52.0)}
        order = ["a", "b", "c"]
        aspect = {p: 16 / 9 for p in order}
        pairs = similar_service._similar_pairs(order, metas, aspect, sim.FAST)
        self.assertEqual(pairs, [("a", "b")])


class TestPhase1(_SimilarTestBase):
    def test_point_pair_becomes_survivor(self):
        get_fp = lambda p, idxs: {i: [(10.0, 0xF0F0)] for i in idxs}
        metas = {"a": _meta(60), "b": _meta(60.5)}
        fps1, surv = similar_service._similar_phase1(
            ["a", "b"], [("a", "b")], get_fp, metas, sim.FAST)
        self.assertEqual(surv, {"a", "b"})
        self.assertIn(1, fps1["a"])
        self.assertIn(2, fps1["a"])

    def test_prefilter_drops_dissimilar(self):
        fps = {"a": {1: [(0.0, 0x0)], 2: [(0.0, 0x0)]},
               "b": {1: [(0.0, FULL64)], 2: [(0.0, FULL64)]}}
        get_fp = lambda p, idxs: fps[p]
        metas = {"a": _meta(60), "b": _meta(60)}
        _, surv = similar_service._similar_phase1(
            ["a", "b"], [("a", "b")], get_fp, metas, sim.FAST)
        self.assertEqual(surv, set())

    def test_window_pair_becomes_survivor(self):
        frames = _const_frames(0xF0F0, 10)
        get_fp = lambda p, idxs: {i: list(frames) for i in idxs}
        metas = {"a": _meta(200), "b": _meta(200)}
        _, surv = similar_service._similar_phase1(
            ["a", "b"], [("a", "b")], get_fp, metas, sim.NORMAL)
        self.assertEqual(surv, {"a", "b"})


class TestPhase2(_SimilarTestBase):
    def test_accepts_and_records_full_edge(self):
        get_fp = lambda p, idxs: {i: [(float(i), 0xF0F0)] for i in idxs}
        metas = {"a": _meta(200), "b": _meta(200)}
        _, accepted, full_edges = similar_service._similar_phase2(
            {"a", "b"}, [("a", "b")], get_fp, metas, sim.FAST)
        self.assertEqual(len(accepted), 1)
        self.assertIn(frozenset(("a", "b")), full_edges)

    def test_non_survivor_pairs_skipped(self):
        get_fp = lambda p, idxs: {i: _const_frames(0xF0F0, 20) for i in idxs}
        metas = {"a": _meta(200), "b": _meta(200), "c": _meta(200)}
        _, accepted, _ = similar_service._similar_phase2(
            {"a", "b"}, [("a", "b"), ("a", "c")], get_fp, metas, sim.NORMAL)
        self.assertEqual([(a, b) for a, b, _ in accepted], [("a", "b")])


class TestFinalize(_SimilarTestBase):
    def test_reuses_phase2_edge_without_recompute(self):
        frames = {i: [(float(i), 0xF0F0)] for i in range(5)}
        fpsf = {"a": frames, "b": dict(frames)}
        accepted = [("a", "b", sim.AlignResult(0, 5, 5, 5))]
        full_edges = {frozenset(("a", "b")): accepted[0][2]}
        with mock.patch.object(sim, "match_pair", side_effect=AssertionError("should not recompute")):
            groups = similar_service._similar_finalize(
                {"a": _meta(200), "b": _meta(200)}, ["a", "b"],
                accepted, {}, fpsf, sim.FAST, full_edges)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["keeps"], ["a"])

    def test_preferred_all_kept_in_finalize(self):
        frames = {i: _const_frames(0xF0F0, 20) for i in range(5)}
        fps1 = {p: {i: list(v) for i, v in frames.items()} for p in "abc"}
        metas = {p: _meta(200) for p in "abc"}
        r = sim.AlignResult(0, 5, 5, 100)
        groups = similar_service._similar_finalize(
            metas, ["a", "b", "c"],
            [("a", "b", r), ("b", "c", r)], fps1, {}, sim.NORMAL, {}, {"a", "c"})
        self.assertEqual(len(groups), 1)
        self.assertEqual(set(groups[0]["keeps"]), {"a", "c"})
        self.assertEqual(len(groups[0]["items"]), 3)

    def test_bridged_member_kicked_by_terminal_verify(self):
        hashes = {"a": 0x0000, "b": 0x3FF, "c": 0x1FFF}
        fps1 = {p: {i: _const_frames(h, 10) for i in range(5)} for p, h in hashes.items()}
        metas = {p: _meta(200) for p in "abc"}
        r = sim.AlignResult(0, 3, 3, 30)
        groups = similar_service._similar_finalize(
            metas, ["a", "b", "c"],
            [("a", "b", r), ("b", "c", r)], fps1, {}, sim.NORMAL, {})
        self.assertEqual(len(groups), 1)
        paths = {it["path"] for it in groups[0]["items"]}
        self.assertEqual(paths, {"a", "b"})

    def test_recluster_omits_singleton_keep(self):
        frames = {i: _const_frames(0x1FFF, 10) for i in range(5)}
        fps1 = {
            "a": {i: _const_frames(0x0000, 10) for i in range(5)},
            "b": {},
            "c": {i: list(v) for i, v in frames.items()},
            "d": {i: list(v) for i, v in frames.items()},
        }
        metas = {p: _meta(200) for p in "abcd"}
        r = sim.AlignResult(0, 3, 3, 90)
        groups = similar_service._similar_finalize(
            metas, ["a", "b", "c", "d"],
            [("a", "b", r), ("b", "c", r), ("c", "d", r)],
            fps1, {}, sim.NORMAL, {}, {"a", "c"})
        self.assertEqual(len(groups), 1)
        self.assertEqual({it["path"] for it in groups[0]["items"]}, {"c", "d"})
        self.assertEqual(groups[0]["keeps"], ["c"])


class TestSimilarScanFlow(_SimilarTestBase):
    def _write_fake_videos(self, names):
        paths = []
        for n in names:
            p = self.root / n
            p.write_bytes(b"x")
            paths.append(str(p))
        return paths

    def _patch_discovery(self, paths, metas):
        import gui_app.discovery as discovery
        for name, side in (("collect_all", lambda: list(paths)),
                           ("probe_video", lambda p, *_a, **_kw: metas[p]),
                           ("prune_probe_cache", lambda ps: None)):
            p = mock.patch.object(discovery, name, side_effect=side)
            p.start()
            self.addCleanup(p.stop)

    def test_busy_when_another_scan_holds_lock(self):
        if not similar_service._similar_lock.acquire(blocking=False):
            self.skipTest("锁被占用")
        self.addCleanup(similar_service._similar_lock.release)
        r = SourcesMixin().find_similar_versions("fast")
        self.assertTrue(r.get("busy"))
        self.assertNotIn("groups", r)

    def test_full_pipeline_groups_identical_pair(self):
        a, b, c = self._write_fake_videos(["a.mp4", "b.mp4", "c.mp4"])
        metas = {a: _meta(200), b: _meta(200), c: _meta(300)}
        self._patch_discovery([a, b, c], metas)
        good = {i: [(float(i), 0xF0F0)] for i in range(5)}
        bad = {i: [(float(i), 0x111 << 20)] for i in range(5)}

        def fake_fp(path, duration, idxs, stop, mode=None):
            src_frames = good if path in (a, b) else bad
            return {i: list(src_frames[i]) for i in idxs}

        with mock.patch.object(sim, "fingerprint_windows", side_effect=fake_fp):
            r = SourcesMixin().find_similar_versions("fast")
        self.assertEqual(len(r.get("groups", [])), 1)
        paths = {it["path"] for it in r["groups"][0]["items"]}
        self.assertEqual(paths, {a, b})

    def test_stop_event_wired_and_cleared_after_scan(self):
        a, b = self._write_fake_videos(["a.mp4", "b.mp4"])
        metas = {a: _meta(200), b: _meta(200)}
        self._patch_discovery([a, b], metas)
        started = threading.Event()

        def blocking_fp(path, duration, idxs, stop, mode=None):
            started.set()
            stop.wait(5)
            return {i: [] for i in idxs}

        result = {}

        def run():
            result["r"] = SourcesMixin().find_similar_versions("fast")

        with mock.patch.object(sim, "fingerprint_windows", side_effect=blocking_fp):
            th = threading.Thread(target=run)
            th.start()
            self.assertTrue(started.wait(5))
            self.assertTrue(SourcesMixin().stop_similar_scan()["stopped"])
            th.join(10)
        self.assertFalse(th.is_alive())
        self.assertEqual(result["r"], {"groups": []})
        self.assertIsNone(similar_service._similar_stop)
        self.assertFalse(SourcesMixin().stop_similar_scan()["stopped"])


if __name__ == "__main__":
    unittest.main()
