"""关键帧探针缓存测试。"""
import contextlib
import os
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import video as video_mod
from batch_rename.config import Config


_META = {"duration": 100.0, "start_time": 0.0,
         "video": {"frame_rate": 24.0}, "audio": []}


class TestProbeCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.video = Path(self.tmp.name, "a.mp4")
        self.video.write_bytes(b"A" * 1024)
        self.cache_file = Path(self.tmp.name, "cache.db")
        video_mod.init_probe_cache(str(self.cache_file))
        self.cfg = Config(sampling_points=5, frames_per_point=3)
        self.calls = []

        def fake_meta(path, stop):
            self.calls.append("meta")
            return dict(_META)

        def fake_probe(path, config, stop, duration, start_time):
            self.calls.append("probe")
            return [10.0, 50.0]

        def fake_extract(path, samples, config, stop, frame_rate,
                         start_time=0.0, duration=0.0):
            return []

        self._patches = [
            mock.patch.object(video_mod, "_probe_meta", fake_meta),
            mock.patch.object(video_mod, "_staggered_keyframe_probe", fake_probe),
            mock.patch.object(video_mod, "_extract_frames_resilient", fake_extract),
            mock.patch.object(video_mod, "preprocess_frames", lambda f, max_side=None: []),
            mock.patch.object(video_mod.ffmpeg_tools, "ffprobe", "ffprobe-mock"),
            mock.patch.object(video_mod.ffmpeg_tools, "ffmpeg", "ffmpeg-mock"),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        video_mod.clear_probe_cache()
        self.tmp.cleanup()

    def _run(self, path=None, cfg=None):
        return video_mod._probe_and_extract_direct(
            str(path or self.video), cfg or self.cfg, threading.Event())

    def test_second_call_hits_cache(self):
        self._run()
        self._run()
        self.assertEqual(self.calls, ["meta", "probe"])
        self.assertTrue(self.cache_file.exists())

    def test_persisted_across_init(self):
        self._run()
        video_mod.init_probe_cache(str(self.cache_file))
        self._run()
        self.assertEqual(self.calls, ["meta", "probe"])

    def test_config_isolation(self):
        self._run()
        self._run(cfg=Config(sampling_points=7, frames_per_point=3))
        self._run(cfg=Config(sampling_points=5, frames_per_point=4))
        self.assertEqual(self.calls.count("probe"), 3)

    def test_point_cache_ignores_frames_per_point(self):
        with mock.patch.object(video_mod, "_point_key_ts", lambda *a: [10.0]):
            video_mod.probe_and_extract_point_keyframes(
                str(self.video), Config(sampling_points=5, frames_per_point=2), threading.Event())
            video_mod.probe_and_extract_point_keyframes(
                str(self.video), Config(sampling_points=5, frames_per_point=6), threading.Event())
        self.assertEqual(self.calls.count("meta"), 1)

    def test_content_change_invalidates(self):
        self._run()
        old_key = video_mod._cache_key(str(self.video), self.cfg, "direct")
        st = self.video.stat()
        self.video.write_bytes(b"B" * 1024)
        os.utime(self.video, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertEqual(video_mod._cache_key(str(self.video), self.cfg, "direct"), old_key)
        self._run()
        self.assertEqual(self.calls.count("probe"), 2)

    def test_rename_hits_cache(self):
        self._run()
        renamed = Path(self.tmp.name, "b.mp4")
        os.replace(self.video, renamed)
        self._run(renamed)
        self.assertEqual(self.calls, ["meta", "probe"])

    def test_cached_meta_copied(self):
        meta, _ = self._run()
        meta["thumb_time"] = "00:00:01"
        meta2, _ = self._run()
        self.assertNotIn("thumb_time", meta2)

    def test_probe_failure_not_cached(self):
        with mock.patch.object(video_mod, "_staggered_keyframe_probe", return_value=None):
            self._run()
            self._run()
        self.assertEqual(self.calls.count("meta"), 2)
        self.assertFalse(self.cache_file.exists())

    def test_meta_failure_not_cached(self):
        calls = []
        with mock.patch.object(video_mod, "_probe_meta",
                               side_effect=lambda p, s: calls.append(p) or {}):
            self._run()
            self._run()
        self.assertEqual(len(calls), 2)
        self.assertFalse(self.cache_file.exists())

    def test_point_and_direct_kinds_isolated(self):
        self._run()
        with mock.patch.object(video_mod, "_point_key_ts", lambda *a: [10.0]):
            video_mod.probe_and_extract_point_keyframes(str(self.video), self.cfg,
                                                        threading.Event())
            video_mod.probe_and_extract_point_keyframes(str(self.video), self.cfg,
                                                        threading.Event())
        self.assertEqual(self.calls.count("meta"), 2)

    def test_old_schema_entries_pruned(self):
        with contextlib.closing(sqlite3.connect(str(self.cache_file))) as conn:
            conn.execute(video_mod._PROBE_KF_DDL)
            conn.execute(
                "INSERT INTO probe_kf_cache VALUES (?, ?, ?, ?)",
                ("0:0:5:3:direct:1", "x", "{}", "[]"),
            )
            conn.commit()
        video_mod.init_probe_cache(str(self.cache_file))
        self._run()
        self.assertEqual(self.calls, ["meta", "probe"])

    def test_point_index_from_cached_meta(self):
        seen = []

        def fake_extract(path, samples, config, stop, frame_rate,
                         start_time=0.0, duration=0.0):
            seen.append([pi for _, pi in samples])
            return []

        with mock.patch.object(video_mod, "_point_key_ts", lambda *a: [10.0, 50.0]), \
             mock.patch.object(video_mod, "_extract_frames_resilient", fake_extract):
            for _ in range(2):
                video_mod.probe_and_extract_point_keyframes(str(self.video), self.cfg,
                                                           threading.Event())
        self.assertEqual(seen, [[0, 2], [0, 2]])

    def test_clear_removes_file_and_entries(self):
        self._run()
        self.assertTrue(self.cache_file.exists())
        video_mod.clear_probe_cache()
        with contextlib.closing(sqlite3.connect(str(self.cache_file))) as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM probe_kf_cache").fetchone()[0]
        self.assertEqual(cnt, 0)
        self._run()
        self.assertEqual(self.calls.count("probe"), 2)


if __name__ == "__main__":
    unittest.main()
