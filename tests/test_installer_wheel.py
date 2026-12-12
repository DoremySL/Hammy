"""installer wheel 源测速单元测试（离线纯函数）。

- _wheel_version：版本段数值元组（post 版排序靠后）
- _is_pre_release：rc/alpha/beta/dev 预发布过滤
- _pick_win_wheel_from_page：PEP 503 索引页解析（相对 href / #sha256 / 最新版 / 非 win 过滤 / yanked 跳过）
- _rank_race：按速度降序（平局保持候选序、失败源剔除、未测完按窗口结束计时）
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app.installer import (
    _is_pre_release,
    _pick_win_wheel_from_page,
    _rank_race,
    _wheel_version,
)


class TestWheelVersion(unittest.TestCase):
    def test_uv_name(self):
        self.assertEqual(_wheel_version("uv-0.5.11-py3-none-win_amd64.whl"), (0, 5, 11))

    def test_multiseg_and_post(self):
        self.assertEqual(
            _wheel_version("tensorrt_cu13_libs-10.13.3.9.post1-py2.py3-none-win_amd64.whl"),
            (10, 13, 3, 9, 0))
        self.assertEqual(
            _wheel_version("tensorrt_cu13_libs-10.13.3.9-py2.py3-none-win_amd64.whl"),
            (10, 13, 3, 9))
        # post 版本排在同号 release 之后
        self.assertGreater(
            _wheel_version("x-10.13.3.9.post1-py2.py3-none-win_amd64.whl"),
            _wheel_version("x-10.13.3.9-py2.py3-none-win_amd64.whl"))

    def test_malformed(self):
        self.assertEqual(_wheel_version("no-version.whl"), (0,))


class TestIsPreRelease(unittest.TestCase):
    def test_pre_release_names(self):
        self.assertTrue(_is_pre_release("uv-0.14.0rc1-py3-none-win_amd64.whl"))
        self.assertTrue(_is_pre_release("uv-1.0a1-py3-none-win_amd64.whl"))
        self.assertTrue(_is_pre_release("uv-1.0b2-py3-none-win_amd64.whl"))
        self.assertTrue(_is_pre_release("uv-1.0.dev5-py3-none-win_amd64.whl"))

    def test_stable_names(self):
        self.assertFalse(_is_pre_release("uv-0.9.5-py3-none-win_amd64.whl"))
        self.assertFalse(_is_pre_release("tensorrt_cu13_libs-10.13.3.9-py2.py3-none-win_amd64.whl"))
        self.assertFalse(_is_pre_release("bad-name.whl"))


class TestRankRace(unittest.TestCase):
    START = 100.0
    END = 103.0

    @staticmethod
    def _race(entries):
        return {name: {"n": n, "err": err, "done_at": done_at}
                for name, n, err, done_at in entries}

    def test_fastest_first(self):
        race = self._race([
            ("slow", 1 << 20, "", self.START + 3.0),
            ("fast", 1 << 20, "", self.START + 1.0),
        ])
        self.assertEqual(_rank_race(race, self.START, self.END), ["fast", "slow"])

    def test_tie_keeps_candidate_order(self):
        race = self._race([
            ("aliyun", 1 << 20, "", self.START + 1.0),
            ("nju", 1 << 20, "", self.START + 1.0),
        ])
        self.assertEqual(_rank_race(race, self.START, self.END), ["aliyun", "nju"])

    def test_err_and_zero_excluded(self):
        race = self._race([
            ("ok", 1 << 20, "", self.START + 1.0),
            ("bad", 0, "HTTP 403", None),
            ("stalled", 0, "", None),
        ])
        self.assertEqual(_rank_race(race, self.START, self.END), ["ok"])

    def test_unfinished_ranked_by_window_end(self):
        race = self._race([
            ("done", 1 << 20, "", self.START + 2.0),
            ("partial", 1 << 19, "", None),
        ])
        self.assertEqual(_rank_race(race, self.START, self.END), ["done", "partial"])

    def test_all_invalid(self):
        race = self._race([("bad", 0, "err", None)])
        self.assertEqual(_rank_race(race, self.START, self.END), [])


class TestPickWinWheelFromPage(unittest.TestCase):
    PAGE = "https://mirror.sjtu.edu.cn/pypi/web/simple/uv/"

    HTML = (
        '<a href="../../packages/uv-0.5.9-py3-none-win_amd64.whl#sha256=abc">uv-0.5.9-py3-none-win_amd64.whl</a><br/>'
        '<a href="https://files.example.org/uv-0.5.11-py3-none-manylinux.whl">uv-0.5.11-py3-none-manylinux.whl</a><br/>'
        '<a href="../../packages/uv-0.5.11-py3-none-win_amd64.whl#sha256=def">uv-0.5.11-py3-none-win_amd64.whl</a><br/>'
        '<a href="../../packages/uv-0.5.10.tar.gz">uv-0.5.10.tar.gz</a>'
    )

    def test_picks_newest_win_wheel(self):
        self.assertEqual(
            _pick_win_wheel_from_page(self.HTML, self.PAGE),
            ("https://mirror.sjtu.edu.cn/pypi/web/packages/uv-0.5.11-py3-none-win_amd64.whl", "def"))

    def test_pre_release_skipped(self):
        html = ('<a href="h#sha256=1">uv-0.14.0rc1-py3-none-win_amd64.whl</a>'
                '<a href="g#sha256=2">uv-0.13.13-py3-none-win_amd64.whl</a>')
        self.assertEqual(
            _pick_win_wheel_from_page(html, self.PAGE),
            ("https://mirror.sjtu.edu.cn/pypi/web/simple/uv/g", "2"))

    def test_yanked_skipped(self):
        html = ('<a href="y#sha256=1" data-yanked="">uv-0.14.0-py3-none-win_amd64.whl</a>'
                '<a href="g#sha256=2">uv-0.13.13-py3-none-win_amd64.whl</a>')
        self.assertEqual(
            _pick_win_wheel_from_page(html, self.PAGE),
            ("https://mirror.sjtu.edu.cn/pypi/web/simple/uv/g", "2"))

    def test_no_match(self):
        self.assertIsNone(_pick_win_wheel_from_page(
            '<a href="x">uv-0.5.11-py3-none-manylinux.whl</a>', self.PAGE))
        self.assertIsNone(_pick_win_wheel_from_page("", self.PAGE))


if __name__ == "__main__":
    unittest.main()
