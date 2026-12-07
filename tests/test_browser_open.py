"""打开浏览器失败时如实返回 ok:false。"""
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from gui_app.api_mixins.experimental import ExperimentalMixin
from gui_app.api_mixins.system import SystemMixin


class TestOpenBrowserFailure(unittest.TestCase):
    def test_bing(self):
        with mock.patch("webbrowser.open", return_value=False):
            r = SystemMixin().open_bing_search("x")
        self.assertEqual(r, {"ok": False, "error": "打开浏览器失败"})

    def test_llama_webui(self):
        with mock.patch("gui_app.llama_cpp.get_status",
                        return_value={"running": True, "port": 8080}), \
             mock.patch("gui_app.api_mixins.experimental.load_llama_config",
                        return_value={"host": "127.0.0.1"}), \
             mock.patch("webbrowser.open", return_value=False):
            r = ExperimentalMixin().open_llama_webui()
        self.assertEqual(r, {"ok": False, "error": "打开浏览器失败"})
