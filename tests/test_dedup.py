import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tempfile
import unittest

from batch_rename.dedup import DUPLICATES_DIR, find_duplicates, move_to_duplicates, partial_hash
from batch_rename.utils import norm_path
from batch_rename.collector import VideoCollector


class TestDedup(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _write(self, name: str, content: bytes) -> str:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        return str(p)

    # ── partial_hash ────────────────────────────────────
    def test_partial_hash_same_content_same_hash(self):
        a = self._write("a.mp4", b"hello world" * 100)
        b = self._write("b.mp4", b"hello world" * 100)
        self.assertEqual(partial_hash(a), partial_hash(b))

    def test_partial_hash_different_content_different_hash(self):
        a = self._write("a.mp4", b"hello world" * 100)
        b = self._write("b.mp4", b"goodbye world" * 100)
        self.assertNotEqual(partial_hash(a), partial_hash(b))

    def test_partial_hash_small_file_full_read(self):
        # 小于 2*CHUNK 的文件走全量哈希分支
        a = self._write("a.mp4", b"tiny")
        b = self._write("b.mp4", b"tiny")
        self.assertEqual(partial_hash(a), partial_hash(b))

    def test_partial_hash_mid_tail_ignores_head_metadata(self):
        # 3MB 大文件：仅头 1MB 元数据不同 → 哈希相同；中段或尾段不同 → 哈希不同
        m = 1024 * 1024
        a = self._write("a.mp4", b"H1" * (m // 2) + b"M" * m + b"T" * m)
        b = self._write("b.mp4", b"H2" * (m // 2) + b"M" * m + b"T" * m)
        c = self._write("c.mp4", b"H1" * (m // 2) + b"X" * m + b"T" * m)
        d = self._write("d.mp4", b"H1" * (m // 2) + b"M" * m + b"Z" * m)
        self.assertEqual(partial_hash(a), partial_hash(b))
        self.assertNotEqual(partial_hash(a), partial_hash(c))
        self.assertNotEqual(partial_hash(a), partial_hash(d))

    def test_partial_hash_nonexistent_returns_none(self):
        self.assertIsNone(partial_hash(str(self.root / "nope.mp4")))

    # ── find_duplicates ─────────────────────────────────
    def test_find_duplicates_detects_identical(self):
        a = self._write("a.mp4", b"same content here" * 50)
        b = self._write("sub/b.mp4", b"same content here" * 50)
        groups = find_duplicates([a, b])
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]["remove"]), 1)
        # 两个路径分别在 keeps / remove 中
        all_paths = set(groups[0]["keeps"]) | set(groups[0]["remove"])
        self.assertEqual(all_paths, {a, b})

    def test_find_duplicates_different_size_not_grouped(self):
        a = self._write("a.mp4", b"short")
        b = self._write("b.mp4", b"this is a longer content")
        self.assertEqual(find_duplicates([a, b]), [])

    def test_find_duplicates_same_size_different_content(self):
        a = self._write("a.mp4", b"AAAA" * 100)
        b = self._write("b.mp4", b"BBBB" * 100)  # 同大小不同内容
        self.assertEqual(find_duplicates([a, b]), [])

    def test_find_duplicates_keeps_shortest_path(self):
        # 保留路径字典序最前的（通常最短/最浅）
        deep = self._write("x/y/z/deep.mp4", b"dup content" * 50)
        shallow = self._write("top.mp4", b"dup content" * 50)
        groups = find_duplicates([deep, shallow])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["keeps"], [shallow])
        self.assertEqual(groups[0]["remove"], [deep])

    def test_find_duplicates_same_dir_keeps_original(self):
        # 同目录：无副本标记的原版优先（" (1)" 在纯字典序里反而排前面）
        orig = self._write("video.mp4", b"dup content" * 50)
        copy1 = self._write("video (1).mp4", b"dup content" * 50)
        groups = find_duplicates([copy1, orig])
        self.assertEqual(groups[0]["keeps"], [orig])
        self.assertEqual(groups[0]["remove"], [copy1])

    def test_find_duplicates_marker_beats_length(self):
        # 副本标记数量优先于文件名长短
        long_orig = self._write("a very long original name.mp4", b"dup content" * 50)
        copy1 = self._write("x (1).mp4", b"dup content" * 50)
        groups = find_duplicates([copy1, long_orig])
        self.assertEqual(groups[0]["keeps"], [long_orig])
        self.assertEqual(groups[0]["remove"], [copy1])

    def test_find_duplicates_marker_beats_dir_across_dirs(self):
        # 跨目录时无副本标记优先于目录字典序
        copy_a = self._write("a/video (1).mp4", b"dup content" * 50)
        orig_z = self._write("z/video.mp4", b"dup content" * 50)
        groups = find_duplicates([copy_a, orig_z])
        self.assertEqual(groups[0]["keeps"], [orig_z])
        self.assertEqual(groups[0]["remove"], [copy_a])

    def test_find_duplicates_companion_sub_wins(self):
        # 带伴随字幕优先保留
        bare = self._write("a.mp4", b"dup content" * 50)
        subbed = self._write("z/very_long_name_1.mp4", b"dup content" * 50)
        self._write("z/very_long_name_1.zh.srt", b"1\n00:00:00,000 --> 00:00:01,000\nhi\n")
        groups = find_duplicates([bare, subbed])
        self.assertEqual(groups[0]["keeps"], [subbed])
        self.assertEqual(groups[0]["remove"], [bare])

    def test_find_duplicates_copy_markers_extended(self):
        orig = self._write("copyright_notice.mp4", b"dup content" * 50)
        c1 = self._write("video 拷贝.mp4", b"dup content" * 50)
        c2 = self._write("video_1.mp4", b"dup content" * 50)
        groups = find_duplicates([c1, c2, orig])
        self.assertEqual(groups[0]["keeps"], [orig])
        self.assertEqual(set(groups[0]["remove"]), {c1, c2})

    def test_find_duplicates_prefers_processed(self):
        # 已处理视频优先保留，待处理副本推荐移除
        pend = self._write("video.mp4", b"dup content" * 50)
        proc = self._write("20260907-1200_标题.mp4", b"dup content" * 50)
        groups = find_duplicates([pend, proc], {norm_path(proc)})
        self.assertEqual(groups[0]["keeps"], [proc])
        self.assertEqual(groups[0]["remove"], [pend])

    def test_find_duplicates_all_processed_all_kept(self):
        # 多个已处理重复默认全部保留
        a = self._write("a.mp4", b"dup content" * 50)
        b = self._write("b.mp4", b"dup content" * 50)
        groups = find_duplicates([a, b], {norm_path(a), norm_path(b)})
        self.assertEqual(set(groups[0]["keeps"]), {a, b})
        self.assertEqual(groups[0]["remove"], [])

    def test_find_duplicates_processed_beats_sort_key(self):
        # 已处理必进 keeps，即使其 stem 更长
        pend = self._write("x.mp4", b"dup content" * 50)
        proc = self._write("a very long processed name here.mp4", b"dup content" * 50)
        groups = find_duplicates([pend, proc], {norm_path(proc)})
        self.assertEqual(groups[0]["keeps"], [proc])
        self.assertEqual(groups[0]["remove"], [pend])

    def test_find_duplicates_multiple_groups(self):
        a1 = self._write("a1.mp4", b"group one content" * 40)
        a2 = self._write("a2.mp4", b"group one content" * 40)
        b1 = self._write("b1.mp4", b"group two different" * 40)
        b2 = self._write("b2.mp4", b"group two different" * 40)
        groups = find_duplicates([a1, a2, b1, b2])
        self.assertEqual(len(groups), 2)

    def test_find_duplicates_triple(self):
        a = self._write("a.mp4", b"triple" * 100)
        b = self._write("b.mp4", b"triple" * 100)
        c = self._write("c.mp4", b"triple" * 100)
        groups = find_duplicates([a, b, c])
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]["remove"]), 2)

    def test_find_duplicates_empty_input(self):
        self.assertEqual(find_duplicates([]), [])

    # ── move_to_duplicates ──────────────────────────────
    def test_move_creates_duplicates_dir(self):
        a = self._write("keep.mp4", b"data" * 100)
        b = self._write("dup.mp4", b"data" * 100)
        moved, errors = move_to_duplicates([b])
        self.assertEqual(moved, [b])
        self.assertEqual(errors, [])
        self.assertFalse(Path(b).exists())
        self.assertTrue((self.root / DUPLICATES_DIR / "dup.mp4").exists())
        self.assertTrue(Path(a).exists())  # keep 未被移动

    def test_move_handles_name_collision(self):
        b1 = self._write("a/dup.mp4", b"data one" * 100)
        b2 = self._write("b/dup.mp4", b"data two" * 100)
        # 两个同名文件，移到同一个 _duplicates（此处分别在各自父目录，不冲突）
        moved, errors = move_to_duplicates([b1, b2])
        self.assertEqual(len(moved), 2)
        self.assertEqual(errors, [])

    def test_move_same_dir_collision_appends_suffix(self):
        # 同一目录下两个同名重复文件 → 第二个应追加 _1 后缀
        a = self._write("clip.mp4", b"same" * 100)
        b = self._write("clip copy.mp4", b"same" * 100)
        # 先手动制造一个已存在的 _duplicates/clip copy.mp4
        dup_dir = self.root / DUPLICATES_DIR
        dup_dir.mkdir(exist_ok=True)
        (dup_dir / "clip copy.mp4").write_bytes(b"pre-existing")
        moved, errors = move_to_duplicates([b])
        self.assertEqual(moved, [b])
        # 应生成 clip copy_1.mp4 避让冲突
        self.assertTrue((dup_dir / "clip copy_1.mp4").exists())

    def test_move_nonexistent_reported_as_error(self):
        moved, errors = move_to_duplicates([str(self.root / "ghost.mp4")])
        self.assertEqual(moved, [])
        self.assertEqual(len(errors), 1)

    # ── 集成：_duplicates 目录被扫描排除 ─────────────────
    def test_collector_skips_duplicates_dir(self):
        self._write("ok.mp4", b"video")
        self._write(f"{DUPLICATES_DIR}/dup.mp4", b"video")
        result = VideoCollector.collect([str(self.root)])
        names = [Path(p).name for p in result]
        self.assertEqual(names, ["ok.mp4"])


if __name__ == "__main__":
    unittest.main()
