"""batch_rename.utils：OS 错误文案与 rename_file。"""
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import utils


class TestOsErrorText(unittest.TestCase):
    def test_winerror_format(self):
        e = OSError(None, "拒绝访问。", None, 5)
        self.assertEqual(utils.os_error_text(e), "拒绝访问。 (os error 5)")

    def test_rename_file_failure_returns_compact_text(self):
        e = OSError(None, "拒绝访问。", None, 5)
        with mock.patch.object(utils.os, "replace", side_effect=e):
            ok, err = utils.rename_file("C:/a.mp4", "C:/b.mp4")
        self.assertFalse(ok)
        self.assertEqual(err, "拒绝访问。 (os error 5)")
