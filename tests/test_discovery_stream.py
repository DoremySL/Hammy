"""scan_all 弱索引封装分桶：ts/mts/m2ts/mpg/mpeg/vob/flv 同时进 pending 与 stream。"""
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from gui_app import discovery


def _mpegts(num_packets=4):
    return b"".join(bytes([0x47]) + bytes(187) for _ in range(num_packets))


def _mpeg_ps(num_packs=4):
    return b"".join(b"\x00\x00\x01\xba" + bytes(188) for _ in range(num_packs))


def _flv():
    return b"FLV\x01\x05\x00\x00\x00\x09" + bytes(20)


class TestScanStreamBucket(unittest.TestCase):
    def _scan(self, root, hist=None):
        with mock.patch.object(discovery, "load_manifest",
                               lambda: {"roots": [root]}), \
             mock.patch.object(discovery, "load_history",
                               lambda: hist if hist is not None else {"entries": []}):
            return discovery.scan_all()

    def test_stream_bucket(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "a.mp4").write_bytes(b"junk")
            Path(root, "b.ts").write_bytes(_mpegts())
            Path(root, "c.mts").write_bytes(_mpegts())
            Path(root, "script.ts").write_text("export const x = 1;")
            Path(root, "d.mpg").write_bytes(_mpeg_ps())
            Path(root, "e.vob").write_bytes(_mpeg_ps())
            Path(root, "f.flv").write_bytes(_flv())
            Path(root, "g.mpg").write_bytes(b"junk")
            r = self._scan(root)
            self.assertEqual(sorted(e["name"] for e in r["stream"]),
                             ["b.ts", "c.mts", "d.mpg", "e.vob", "f.flv"])
            self.assertEqual([e["status"] for e in r["stream"]], ["stream"] * 5)
            # 弱索引封装可直接处理：同时进入待处理
            self.assertEqual(sorted(e["name"] for e in r["pending"]),
                             ["a.mp4", "b.ts", "c.mts", "d.mpg", "e.vob", "f.flv", "g.mpg"])
            self.assertEqual(r["processed"], [])
            self.assertEqual(r["failed"], [])

    def test_processed_ts_stays_processed(self):
        # 已处理的 .ts 不改判：留在 processed，不进 stream
        with tempfile.TemporaryDirectory() as root:
            ts = Path(root, "done.ts")
            ts.write_bytes(_mpegts())
            hist = {"entries": [{"status": "ok", "new_path": str(ts),
                                 "original_path": str(ts)}]}
            r = self._scan(root, hist=hist)
            self.assertEqual(len(r["processed"]), 1)
            self.assertEqual(r["stream"], [])
            self.assertEqual(r["pending"], [])

    def test_is_stream_video(self):
        with tempfile.TemporaryDirectory() as root:
            ts = Path(root, "a.ts")
            ts.write_bytes(_mpegts())
            mpg = Path(root, "b.mpg")
            mpg.write_bytes(_mpeg_ps())
            flv = Path(root, "c.flv")
            flv.write_bytes(_flv())
            self.assertTrue(discovery._is_stream_video(str(ts)))
            self.assertTrue(discovery._is_stream_video(str(mpg)))
            self.assertTrue(discovery._is_stream_video(str(flv)))
            self.assertFalse(discovery._is_stream_video(str(Path(root, "a.txt"))))

    def test_processable_videos_includes_weak(self):
        # 去重/相似等处理型扫描纳入弱索引封装（已可直接处理）
        with tempfile.TemporaryDirectory() as root:
            Path(root, "a.mp4").write_bytes(b"junk")
            Path(root, "b.ts").write_bytes(_mpegts())
            Path(root, "c.mpg").write_bytes(_mpeg_ps())
            Path(root, "d.flv").write_bytes(_flv())
            with mock.patch.object(discovery, "load_manifest",
                                   lambda: {"roots": [root], "adhoc_files": []}):
                names = [Path(v).name for v in discovery.processable_videos()]
        self.assertEqual(names, ["a.mp4", "b.ts", "c.mpg", "d.flv"])


if __name__ == "__main__":
    unittest.main()
