"""AI 连接检测错误分类：按 status_code 分类（覆盖 openai SDK 子类）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from gui_app.api_mixins.processing import _classify_conn_err

BASE = "http://127.0.0.1:8080/v1"


class _StatusError(Exception):
    def __init__(self, status_code):
        super().__init__("boom")
        self.status_code = status_code


class APIConnectionError(Exception):
    pass


class APITimeoutError(Exception):
    pass


class TestClassifyConnErr(unittest.TestCase):
    def test_auth(self):
        for sc in (401, 403):
            r = _classify_conn_err(_StatusError(sc), BASE)
            self.assertEqual(r["kind"], "auth")
            self.assertEqual(r["message"], f"认证失败 ({sc})，请检查 api_key")

    def test_not_found(self):
        r = _classify_conn_err(_StatusError(404), BASE)
        self.assertEqual(r["kind"], "url")
        self.assertEqual(r["message"], "端点不存在 (404)，请检查 base_url")

    def test_server(self):
        r = _classify_conn_err(_StatusError(503), BASE)
        self.assertEqual(r["kind"], "server")
        self.assertEqual(r["message"], "服务器错误 (503)")

    def test_other_status(self):
        r = _classify_conn_err(_StatusError(429), BASE)
        self.assertEqual(r["kind"], "api")
        self.assertEqual(r["message"], "API 错误 (429)")

    def test_connection(self):
        r = _classify_conn_err(APIConnectionError("conn"), BASE)
        self.assertEqual(r["kind"], "conn")
        self.assertEqual(r["message"], f"无法连接服务器: {BASE}")

    def test_timeout(self):
        r = _classify_conn_err(APITimeoutError("timeout"), BASE)
        self.assertEqual(r["kind"], "timeout")
        self.assertEqual(r["message"], "连接超时")

    def test_other_truncated(self):
        r = _classify_conn_err(RuntimeError("x" * 200), BASE)
        self.assertEqual(r["kind"], "other")
        self.assertEqual(len(r["message"]), 120)
