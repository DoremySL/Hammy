"""select_point_samples 点位语义 + preprocess 公用预处理测试。"""
import io
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from PIL import Image, ImageDraw

from batch_rename.video import select_point_samples, _anchor_keyframe_indices
from batch_rename.preprocess import (preprocess_frame_signature, preprocess_frames,
                                     _dedup_point_frames)
from batch_rename.phash import ncc
from batch_rename.types import Frame
from gui_app.tagger import per_point_frames


def _jpeg(im, quality=95):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _noise(size):
    return Image.effect_noise(size, 60).convert("RGB")


class TestSelectPointSamples(unittest.TestCase):
    def test_window_sampling_with_point_index(self):
        s = select_point_samples(100.0, [11.0, 29.9, 51.0, 89.0], 5, 1)
        self.assertEqual(s, [(11.0, 0), (29.9, 1), (51.0, 2), (89.0, 4)])

    def test_empty_window_skipped(self):
        s = select_point_samples(100.0, [11.0, 29.9, 51.0, 89.0], 5, 1)
        self.assertNotIn((70.0, 3), s)

    def test_per_point_one_takes_nearest(self):
        s = select_point_samples(100.0, [45.0, 53.0], 3, 1)
        self.assertEqual([(round(t, 3), pi) for t, pi in s], [(53.0, 1)])

    def test_per_point_multi_uses_anchors(self):
        self.assertEqual(_anchor_keyframe_indices(4, 2), [0, 3])
        s = select_point_samples(100.0, [45.0, 46.5, 53.5, 55.0], 3, 2)
        self.assertEqual([(round(t, 3), pi) for t, pi in s],
                         [(45.0, 1), (55.0, 1)])

    def test_boundary_belongs_to_earlier_point(self):
        s = select_point_samples(12.0, [4.0], 3, 1)
        self.assertEqual(s, [(4.0, 0)])

    def test_dense_keyframes_stay_chronological(self):
        s = select_point_samples(60.0, [float(t) for t in range(0, 60, 2)], 10, 2)
        ts = [t for t, _ in s]
        points = [pi for _, pi in s]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(points, sorted(points))
        self.assertEqual(len(set(points)), 10)

    def test_no_keyframes_skips_all(self):
        self.assertEqual(select_point_samples(8.0, [], 5, 1), [])

    def test_keyframes_outside_regions_skipped(self):
        self.assertEqual(select_point_samples(100.0, [50.0], 2, 1), [])

    def test_invariant_ascending_and_monotonic(self):
        s = select_point_samples(90.0, [12.0, 34.5, 56.0, 56.9, 78.0], 4, 1)
        ts = [t for t, _ in s]
        pis = [pi for _, pi in s]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(pis, sorted(pis))


class TestPreprocessFrame(unittest.TestCase):
    def test_black_frame_dropped(self):
        self.assertIsNone(
            preprocess_frame_signature(_jpeg(Image.new("RGB", (672, 378), (0, 0, 0)))))

    def test_solid_color_frame_dropped(self):
        for color in ((255, 255, 255), (255, 0, 0), (128, 128, 128)):
            self.assertIsNone(
                preprocess_frame_signature(_jpeg(Image.new("RGB", (320, 180), color))))

    def test_nearly_solid_frame_kept(self):
        im = _noise((320, 180))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 96, 96], fill=(255, 255, 255))
        self.assertIsNotNone(preprocess_frame_signature(_jpeg(im)))

    def test_letterbox_cropped(self):
        im = _noise((672, 378))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 672, 94], fill=(0, 0, 0))
        d.rectangle([0, 283, 672, 378], fill=(0, 0, 0))
        result = preprocess_frame_signature(_jpeg(im))
        self.assertIsNotNone(result)
        w, h = Image.open(io.BytesIO(result[0])).size
        self.assertEqual(w, 672)
        self.assertTrue(150 < h < 210)

    def test_pillarbox_crop_keeps_full_max_side(self):
        # 16:9 含竖屏左右黑边（1195x672）裁边后应保留完整 672 高度
        canvas = Image.new("RGB", (1195, 672), (0, 0, 0))
        canvas.paste(_noise((378, 672)), (408, 0))
        result = preprocess_frame_signature(_jpeg(canvas), max_side=672)
        self.assertIsNotNone(result)
        w, h = Image.open(io.BytesIO(result[0])).size
        self.assertEqual(h, 672)
        self.assertTrue(370 <= w <= 386)

    def test_oversize_clean_frame_resized(self):
        result = preprocess_frame_signature(_jpeg(_noise((1195, 672))), max_side=672)
        self.assertIsNotNone(result)
        w, h = Image.open(io.BytesIO(result[0])).size
        self.assertEqual(w, 672)
        self.assertEqual(h, 378)

    def test_clean_frame_no_reencode(self):
        raw = _jpeg(_noise((672, 378)))
        self.assertEqual(preprocess_frame_signature(raw, max_side=672)[0], raw)

    def test_invalid_bytes_dropped(self):
        self.assertIsNone(preprocess_frame_signature(b"not-a-jpeg"))

    def test_batch_keeps_order(self):
        clean = _jpeg(_noise((320, 180)))
        black = _jpeg(Image.new("RGB", (320, 180), (0, 0, 0)))
        out = [r[0] for r in map(preprocess_frame_signature, [black, clean, b"bad"]) if r]
        self.assertEqual(out, [clean])

    def test_idempotent(self):
        im = _noise((672, 378))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 672, 94], fill=(0, 0, 0))
        d.rectangle([0, 283, 672, 378], fill=(0, 0, 0))
        once = preprocess_frame_signature(_jpeg(im), max_side=672)[0]
        self.assertEqual(preprocess_frame_signature(once, max_side=672)[0], once)


class TestSimilaritySignature(unittest.TestCase):
    def test_ncc_identical_and_inverse(self):
        a = bytes([0, 1] * 512)
        self.assertEqual(ncc(a, a), 1.0)
        self.assertEqual(ncc(a, bytes([1, 0] * 512)), -1.0)

    def test_signature_hashes_after_crop(self):
        content = _noise((320, 120))
        plain = preprocess_frame_signature(_jpeg(content))
        canvas = Image.new("RGB", (320, 240), (0, 0, 0))
        canvas.paste(content, (0, 60))
        boxed = preprocess_frame_signature(_jpeg(canvas))
        self.assertIsNotNone(plain)
        self.assertIsNotNone(boxed)
        self.assertEqual(len(plain[2]), 32 * 32)
        self.assertGreaterEqual(ncc(plain[2], boxed[2]), 0.98)
        self.assertEqual(Image.open(io.BytesIO(boxed[0])).size, (320, 120))


class TestDedupPointFrames(unittest.TestCase):
    def test_same_point_similar_dropped_cross_point_kept(self):
        sig = bytes([10]) * 1024
        items = [(0.0, b"a", 0, 0, sig),
                 (1.0, b"b", 0, 0, sig),
                 (2.0, b"c", 1, 0, sig)]
        out = _dedup_point_frames(items)
        self.assertEqual([f.ts for f in out], [0.0, 2.0])

    def test_dhash_prefilter_keeps_distinct(self):
        sig = bytes([10]) * 1024
        items = [(0.0, b"a", 0, 0, sig),
                 (1.0, b"b", 0, (1 << 64) - 1, sig)]
        self.assertEqual(len(_dedup_point_frames(items)), 2)


class TestPreprocessDedup(unittest.TestCase):
    def _raw(self, ts, pi, im):
        return (ts, _jpeg(im), pi)

    def test_identical_same_point_deduped(self):
        a = _noise((320, 180))
        b = _noise((320, 180))
        frames = [self._raw(0.0, 0, a), self._raw(1.0, 0, a),
                  self._raw(2.0, 0, b), self._raw(3.0, 1, a)]
        out = preprocess_frames(frames)
        self.assertEqual([f.ts for f in out], [0.0, 2.0, 3.0])

    def test_black_first_keeps_later_frames(self):
        black = Image.new("RGB", (320, 180), (0, 0, 0))
        frames = [self._raw(49.0, 2, black), self._raw(50.5, 2, _noise((320, 180)))]
        out = per_point_frames(preprocess_frames(frames))
        self.assertEqual([f.ts for f in out], [50.5])


class TestPerPointFrames(unittest.TestCase):
    def _f(self, pi):
        return Frame(0.0, "b64", pi)

    def test_first_survivor_per_point(self):
        frames = [self._f(0), self._f(0), self._f(0),
                  self._f(1), self._f(1),
                  self._f(2),
                  self._f(3), self._f(3), self._f(3),
                  self._f(4), self._f(4), self._f(4)]
        out = per_point_frames(frames)
        self.assertEqual([f.point_index for f in out], [0, 1, 2, 3, 4])

    def test_point_lost_entirely(self):
        frames = [self._f(0), self._f(0), self._f(0),
                  self._f(1), self._f(1), self._f(1),
                  self._f(3), self._f(3), self._f(3)]
        out = per_point_frames(frames)
        self.assertEqual([f.point_index for f in out], [0, 1, 3])

    def test_order_preserved(self):
        frames = [self._f(1), self._f(0), self._f(1), self._f(0)]
        out = per_point_frames(frames)
        self.assertEqual([f.point_index for f in out], [1, 0])


if __name__ == "__main__":
    unittest.main()
