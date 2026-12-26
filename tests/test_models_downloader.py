import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx

from gui_app import models_downloader as md


def _resp(status=200, body=b"x" * 100, cl=None):
    r = mock.MagicMock()
    r.status = status
    r.headers = {"Content-Length": str(cl if cl is not None else len(body))}
    r.read.side_effect = [body, b""]
    r.__enter__.return_value = r
    r.__exit__.return_value = False
    return r


def _json_resp(data, headers=None):
    r = mock.MagicMock()
    r.headers = headers or {}
    r.read.return_value = json.dumps(data).encode("utf-8")
    r.__enter__.return_value = r
    r.__exit__.return_value = False
    return r


class _SliceResp:
    """按字节切片流式吐数的伪 HTTP 响应。"""

    def __init__(self, data, start, end, step, status):
        self._data = data
        self._pos = start
        self._end = end
        self._step = step
        self.status = status
        self.headers = {"Content-Length": str(end - start + 1)}

    def read(self, n=-1):
        if self._pos > self._end:
            return b""
        size = self._step if self._step else (n if n and n > 0 else self._end - self._pos + 1)
        b = self._data[self._pos:min(self._pos + size, self._end + 1)]
        self._pos += len(b)
        return b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestApiLayer(unittest.TestCase):
    def test_get_json_retry_then_success(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=[OSError("reset"), _json_resp([1, 2])]), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            self.assertEqual(md.get_json("http://x/api", params={"a": "b"}), [1, 2])

    def test_get_json_gives_up_after_retries(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("reset")) as m, \
             mock.patch("gui_app.models_downloader.time.sleep"):
            with self.assertRaises(md.HttpError):
                md.get_json("http://x/api")
        self.assertEqual(m.call_count, 3)

    def test_get_json_4xx_no_retry_but_429_retries(self):
        err404 = urllib.error.HTTPError("http://x/api", 404, "Not Found", {}, io.BytesIO(b""))
        with mock.patch("urllib.request.urlopen", side_effect=err404) as m, \
             mock.patch("gui_app.models_downloader.time.sleep"):
            with self.assertRaises(md.HttpError):
                md.get_json("http://x/api")
        self.assertEqual(m.call_count, 1)

        err429 = urllib.error.HTTPError("http://x/api", 429, "Too Many Requests", {}, io.BytesIO(b""))
        with mock.patch("urllib.request.urlopen", side_effect=[err429, _json_resp([1])]), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            self.assertEqual(md.get_json("http://x/api"), [1])

    def test_search_models_params_and_cursor(self):
        link = ('<https://huggingface.co/api/models?search=gguf&sort=trendingScore'
                '&cursor=abc%3D%3D>; rel="next"')
        with mock.patch("urllib.request.urlopen",
                        return_value=_json_resp([{"id": "a/gguf"}], headers={"Link": link})), \
             mock.patch("urllib.request.Request", wraps=urllib.request.Request) as req:
            data, cur = md.api_search_models("hf", "gguf", sort="downloads", limit=10, cursor="xyz=")
        self.assertEqual([m["id"] for m in data], ["a/gguf"])
        self.assertEqual(cur, "abc==")
        url = req.call_args.args[0]
        for part in ("/api/models", "search=gguf", "sort=downloads", "direction=-1",
                     "limit=10", "lastModified", "cursor=xyz%3D"):
            self.assertIn(part, url)
        self.assertNotIn("offset", url)

        with mock.patch("urllib.request.urlopen",
                        return_value=_json_resp([], headers={"Link": '<http://x>; rel="prev"'})):
            self.assertEqual(md.api_search_models("hf", "gguf"), ([], None))


class TestModelScopeSource(unittest.TestCase):
    def test_ms_search_normalize_and_cursor(self):
        data = {"Code": 200, "Data": {"Model": {
            "TotalCount": 25,
            "Models": [
                {"Path": "unsloth", "Name": "Qwen3-GGUF", "Downloads": 111,
                 "Stars": 7, "LastUpdatedTime": 1749401232},
                {"Path": "", "Name": "bad"}, {},
            ],
        }}}
        with mock.patch("gui_app.models_downloader.put_json", return_value=data) as pj:
            entries, cur = md.api_search_models("ms", "qwen", sort="downloads", limit=20)
        self.assertEqual(len(entries), 1)
        e = entries[0]
        self.assertEqual((e["id"], e["downloads"], e["likes"]), ("unsloth/Qwen3-GGUF", 111, 7))
        self.assertTrue(e["lastModified"].startswith("2025-06-08T") and e["lastModified"].endswith("Z"))
        self.assertEqual(cur, "2")
        self.assertEqual(pj.call_args.args[1]["SortBy"], "DownloadsCount")

    def test_ms_search_edge_cases(self):
        with mock.patch("gui_app.models_downloader.put_json",
                        return_value={"Code": 200, "Data": {"Model": {"TotalCount": 20, "Models": [{"Path": "a", "Name": "b"}]}}}):
            entries, cur = md.api_search_models("ms", "q", limit=20)
        self.assertEqual((len(entries), cur), (1, None))

        with mock.patch("gui_app.models_downloader.put_json",
                        return_value={"Code": 200, "Data": {"Model": {"TotalCount": 100, "Models": []}}}) as pj:
            _, cur = md.api_search_models("ms", "q", sort="lastModified", limit=20, cursor="abc")
        self.assertEqual(pj.call_args.args[1]["PageNumber"], 1)
        self.assertEqual(pj.call_args.args[1]["SortBy"], "Default")
        self.assertEqual(cur, "2")

        with mock.patch("gui_app.models_downloader.put_json",
                        return_value={"Code": 10010202002, "Message": "参数错误", "Success": False}):
            with self.assertRaises(md.HttpError):
                md.api_search_models("ms", "q")

    def test_ms_list_files_normalized_and_cached(self):
        data = {"Code": 200, "Data": {"Files": [
            {"Path": "sub", "Type": "tree", "Size": 0},
            {"Path": "m.gguf", "Type": "blob", "Size": 5},
        ]}}
        with mock.patch("gui_app.models_downloader.get_json", return_value=data) as gj:
            files = md.api_list_files("ms", "org/repo")
            files_again = md.api_list_files("ms", "org/repo")
        self.assertEqual(files, [{"path": "sub", "size": 0, "type": "directory"},
                                 {"path": "m.gguf", "size": 5, "type": "file"}])
        self.assertEqual(files_again, files)
        self.assertEqual(gj.call_count, 1)

    def test_ms_download_uses_master_url_and_layout(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        with mock.patch("urllib.request.urlopen", return_value=_resp(200, b"x" * 10, cl=10)), \
             mock.patch("urllib.request.Request", wraps=urllib.request.Request) as req, \
             mock.patch("gui_app.models_downloader.time.sleep"), \
             mock.patch("gui_app.models_downloader._fetch_sizes", return_value={"model.gguf": 10}):
            r = md.download_files("ms", "org/repo", ["model.gguf"], str(root))
        self.assertTrue(r["ok"])
        self.assertEqual((root / "org" / "repo" / "model.gguf").read_bytes(), b"x" * 10)
        self.assertIn(md.MS_ENDPOINT + "/models/org/repo/resolve/master/model.gguf",
                      req.call_args.args[0])

    def test_unknown_source_rejected(self):
        with self.assertRaises(md.HttpError):
            md.api_search_models("xx", "q")


class TestClassifyFiles(unittest.TestCase):
    def test_classify_including_case_insensitive_mmproj(self):
        files = [
            {"type": "file", "path": "README.md", "size": 100},
            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 1 << 20},
            {"type": "file", "path": "mmproj-Qwen-VL-f16.gguf", "size": 500},
            {"type": "file", "path": "MMPROJ-X.gguf"},
            {"type": "file", "path": "sub/dir/model.gguf", "size": 300},
            {"type": "directory", "path": "sub"},
        ]
        r = md.classify_files(files)
        self.assertEqual([f["name"] for f in r["gguf"]],
                         ["model-Q4_K_M.gguf", "sub/dir/model.gguf"])
        self.assertEqual([f["name"] for f in r["mmproj"]],
                         ["MMPROJ-X.gguf", "mmproj-Qwen-VL-f16.gguf"])
        self.assertEqual([f["name"] for f in r["other"]], ["README.md"])


class TestDownloadFile(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dest = Path(self._td.name) / "model.gguf"
        self.logs = []
        self.events = []

    def _run(self, urlopen_side_effect, prefill=0, cancel=None, expected_size=0):
        if prefill:
            self.dest.write_bytes(b"A" * prefill)
        with mock.patch("urllib.request.urlopen", side_effect=urlopen_side_effect) as m, \
             mock.patch("urllib.request.Request", wraps=urllib.request.Request) as req, \
             mock.patch("gui_app.models_downloader.time.sleep"):
            md._download_file("http://x/model.gguf", str(self.dest),
                              "model.gguf", self.logs.append,
                              self.events.append, cancel,
                              expected_size=expected_size)
        return m, req

    def test_fresh_and_skip_complete(self):
        m, req = self._run([_resp(200, b"x" * 100, cl=100)], expected_size=100)
        self.assertEqual(self.dest.read_bytes(), b"x" * 100)
        self.assertNotIn("Range", req.call_args.kwargs["headers"])
        self.assertEqual(self.events[-1]["type"], "file_done")
        self.assertTrue(any(e["type"] == "progress" and e["pct"] == 1.0 for e in self.events))

        self.events.clear()
        m2, _ = self._run([_resp(200, b"z" * 100, cl=100)], prefill=100, expected_size=100)
        self.assertEqual(m2.call_count, 0)
        self.assertEqual(self.events[0]["type"], "file_skip")

    def test_resume_206_and_range_ignored_restart(self):
        _, req = self._run([_resp(206, b"B" * 50, cl=50)], prefill=50, expected_size=100)
        self.assertEqual(self.dest.read_bytes(), b"A" * 50 + b"B" * 50)
        self.assertEqual(req.call_args.kwargs["headers"]["Range"], "bytes=50-")

        self._run([_resp(200, b"C" * 100, cl=100)], prefill=50, expected_size=100)
        self.assertEqual(self.dest.read_bytes(), b"C" * 100)

    def test_416_handling(self):
        err = urllib.error.HTTPError("http://x", 416, "Range Not Satisfiable", {}, io.BytesIO(b""))
        with mock.patch("urllib.request.urlopen", side_effect=err), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            md._download_file("http://x/model.gguf", str(self.dest),
                              "model.gguf", self.logs.append, expected_size=0)

        self.dest.write_bytes(b"A" * 50)
        with mock.patch("urllib.request.urlopen",
                        side_effect=[err, _resp(200, b"x" * 100, cl=100)]), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            md._download_file("http://x/model.gguf", str(self.dest),
                              "model.gguf", self.logs.append, expected_size=100)
        self.assertEqual(self.dest.read_bytes(), b"x" * 100)

    def test_verify_fail_redownloads(self):
        m, _ = self._run([_resp(200, b"x" * 90, cl=90), _resp(200, b"x" * 100, cl=100)],
                         expected_size=100)
        self.assertEqual((self.dest.read_bytes(), m.call_count), (b"x" * 100, 2))

    def test_failure_keeps_partial_and_4xx_no_retry(self):
        def _mk():
            r = mock.MagicMock()
            r.status = 200
            r.headers = {"Content-Length": "100"}
            r.read.side_effect = [b"x" * 50, OSError("reset")]
            r.__enter__.return_value = r
            r.__exit__.return_value = False
            return r

        with mock.patch("urllib.request.urlopen", side_effect=[_mk(), _mk(), _mk()]), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            with self.assertRaises(md.HttpError):
                md._download_file("http://x/model.gguf", str(self.dest),
                                  "model.gguf", self.logs.append, expected_size=100)
        self.assertEqual(self.dest.read_bytes(), b"x" * 50)

        err = urllib.error.HTTPError("http://x", 404, "Not Found", {}, io.BytesIO(b""))
        with mock.patch("urllib.request.urlopen", side_effect=err) as m, \
             mock.patch("gui_app.models_downloader.time.sleep"):
            with self.assertRaises(md.HttpError):
                md._download_file("http://x/model.gguf", str(self.dest),
                                  "model.gguf", self.logs.append)
        self.assertEqual(m.call_count, 1)

    def test_cancel_midway_deletes_partial(self):
        ev = threading.Event()
        r = mock.MagicMock()
        r.status = 200
        r.headers = {"Content-Length": "1000000"}
        r.read.side_effect = lambda _n: (ev.set(), b"z" * 256)[1]
        r.__enter__.return_value = r
        r.__exit__.return_value = False

        with mock.patch("urllib.request.urlopen", return_value=r), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            with self.assertRaises(md.DownloadCancelled):
                md._download_file("http://x/model.gguf", str(self.dest),
                                  "model.gguf", self.logs.append, None, ev,
                                  expected_size=1000000)
        self.assertFalse(self.dest.exists())

    def test_slow_connection_kicked_then_final_trickles(self):
        clock = {"t": 0.0}
        data = b"abcdef" * 8
        calls = []

        def fake_monotonic():
            clock["t"] += 10.0
            return clock["t"]

        def _open(req, timeout=None):
            rng = req.headers.get("Range")
            s, status = (int(re.match(r"bytes=(\d+)-", rng).group(1)), 206) if rng else (0, 200)
            calls.append(s)
            return _SliceResp(data, s, len(data) - 1, step=1, status=status)

        with mock.patch("urllib.request.urlopen", side_effect=_open), \
             mock.patch("gui_app.models_downloader.time.sleep"), \
             mock.patch("gui_app.models_downloader.time.monotonic", fake_monotonic):
            md._download_file("http://x/model.gguf", str(self.dest),
                              "model.gguf", self.logs.append, None, None,
                              expected_size=len(data))
        self.assertEqual((self.dest.read_bytes(), calls), (data, [0, 2, 4]))

    def test_complete_file_not_kicked_for_low_speed(self):
        clock = {"t": 0.0}
        data = b"a" * (md.DOWNLOAD_CHUNK * 2)
        calls = []

        def fake_monotonic():
            clock["t"] += 10.0
            return clock["t"]

        def _open(req, timeout=None):
            rng = req.headers.get("Range")
            s = int(re.match(r"bytes=(\d+)-", rng).group(1)) if rng else 0
            calls.append(s)
            return _SliceResp(data, s, len(data) - 1, step=0, status=200 if s == 0 else 206)

        with mock.patch("urllib.request.urlopen", side_effect=_open), \
             mock.patch("gui_app.models_downloader.time.monotonic", fake_monotonic):
            md._download_once("http://x/model.gguf", str(self.dest), "model.gguf",
                              self.logs.append, None, None, len(data),
                              md.DEFAULT_TIMEOUT, slow_kick=True)
        self.assertEqual((self.dest.read_bytes(), calls), (data, [0]))


class TestChunkedDownload(unittest.TestCase):
    SIZE = 2048

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dest = Path(self._td.name) / "model.gguf"
        self.logs = []
        self.events = []
        self.data = bytes(range(256)) * 8
        for name, val in (
            ("CHUNK_MIN_SIZE", 1024),
            ("CHUNK_SEG_SIZE", 512),
            ("CHUNK_MIN_SPLIT", 128),
            ("CHUNK_WORKERS", 3),
            ("PROGRESS_INTERVAL", 0.0),
        ):
            p = mock.patch.object(md, name, val)
            p.start()
            self.addCleanup(p.stop)

    def _mock_client(self, handler):
        transport = httpx.MockTransport(handler)
        return mock.patch.object(
            md, "_make_chunk_client",
            side_effect=lambda timeout, connect_timeout=0: httpx.Client(
                transport=transport, follow_redirects=True, headers=md._headers()),
        )

    def _range_handler(self, etag='"v1"', breaker=None, ignore_range=False):
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            rng = request.headers.get("range")
            if ignore_range or not rng:
                calls.append(("full", str(request.url)))
                return httpx.Response(200, content=self.data,
                                      headers={"Content-Length": str(self.SIZE)})
            m = re.match(r"bytes=(\d+)-(\d+)", rng)
            s, e = int(m.group(1)), int(m.group(2))
            calls.append(((s, e), str(request.url)))
            body = self.data[s:e + 1]
            if breaker and breaker(s, e):
                body = body[:len(body) // 2]
            return httpx.Response(
                206,
                content=body,
                headers={
                    "Content-Range": f"bytes {s}-{e}/{self.SIZE}",
                    "Content-Length": str(len(body)),
                    "ETag": etag,
                },
            )

        handler.calls = calls
        return handler

    def _temps(self):
        return [p for p in self.dest.parent.iterdir()
                if ".downloading" in p.name or ".part" in p.name]

    def _chunked(self, handler, cancel=None):
        with self._mock_client(handler), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            md._download_file_chunked(
                "http://origin/model.gguf", str(self.dest), "model.gguf",
                self.logs.append, self.events.append, cancel,
                expected_size=self.SIZE)

    def test_full_single_file_download_and_monotonic_progress(self):
        h = self._range_handler()
        self._chunked(h)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self._temps(), [])
        self.assertEqual(self.events[-1]["type"], "file_done")
        progs = [e["done"] for e in self.events if e["type"] == "progress"]
        self.assertEqual(progs, sorted(progs))
        self.assertEqual(progs[-1], self.SIZE)

    def test_resume_from_meta_and_etag_reset(self):
        tmp, meta = md._chunk_temp_paths(str(self.dest))
        with open(tmp, "wb") as fh:
            fh.write(self.data[:768] + b"\x00" * (self.SIZE - 768))
        md._save_chunk_meta(meta, self.SIZE, '"v1"',
                            [[0, 512, 512], [512, 1024, 256], [1024, 1536, 0], [1536, 2048, 0]])
        h = self._range_handler(etag='"v1"')
        self._chunked(h)
        self.assertEqual(self.dest.read_bytes(), self.data)
        rngs = [r for r, _ in h.calls if r != (0, 0)]
        self.assertIn((768, 1023), rngs)
        self.assertNotIn((0, 511), rngs)

        # ETag 变更时丢弃旧进度重下
        self.dest.unlink()
        with open(tmp, "wb") as fh:
            fh.write(b"\xff" * self.SIZE)
        md._save_chunk_meta(meta, self.SIZE, '"old"',
                            [[0, 512, 512], [512, 1024, 512], [1024, 1536, 0], [1536, 2048, 0]])
        h2 = self._range_handler(etag='"new"')
        self._chunked(h2)
        self.assertEqual(self.dest.read_bytes(), self.data)
        rngs2 = [r for r, _ in h2.calls if r != (0, 0)]
        self.assertIn((0, 511), rngs2)

    def test_fail_fast_raises_and_preserves_meta(self):
        tmp, meta = md._chunk_temp_paths(str(self.dest))
        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            rng = request.headers.get("range", "")
            calls.append(rng)
            if rng == "bytes=0-0":
                return httpx.Response(
                    206, content=self.data[:1],
                    headers={"Content-Range": f"bytes 0-0/{self.SIZE}", "ETag": '"v1"'},
                )
            return httpx.Response(503)

        with self._mock_client(handler), \
             mock.patch.object(md, "_download_file") as single_mock, \
             mock.patch("gui_app.models_downloader.time.sleep"):
            with self.assertRaises(md.HttpError):
                md._download_file_chunked("http://origin/f.zip", str(self.dest), "f.zip",
                                          lambda _s: None, None, None,
                                          expected_size=self.SIZE, fail_fast=True)
        single_mock.assert_not_called()
        self.assertTrue(os.path.exists(tmp))
        self.assertTrue(os.path.exists(meta))

    def test_load_chunk_meta_resumes_when_saved_etag_empty(self):
        tmp, meta = md._chunk_temp_paths(str(self.dest))
        with open(tmp, "wb") as fh:
            fh.write(b"\x00" * self.SIZE)
        md._save_chunk_meta(meta, self.SIZE, "", [[0, 1024, 512], [1024, self.SIZE, 0]])
        segs = md._load_chunk_meta(meta, tmp, self.SIZE, '"v1"')
        self.assertIsNotNone(segs)
        self.assertEqual(segs[0].committed, 512)
        md._save_chunk_meta(meta, self.SIZE, '"v2"', [[0, 1024, 512], [1024, self.SIZE, 0]])
        self.assertIsNone(md._load_chunk_meta(meta, tmp, self.SIZE, '"v1"'))

    def test_redirect_cached_and_403_refreshes_url(self):
        calls = []
        cdn_ver = [1]

        def handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            rng = request.headers.get("range", "")
            calls.append((u, rng))
            if u == "http://origin/model.gguf":
                return httpx.Response(302, headers={"Location": f"http://cdn/v{cdn_ver[0]}/model.gguf"})
            if u == "http://cdn/v1/model.gguf" and rng != "bytes=0-0":
                cdn_ver[0] = 2
                return httpx.Response(403)
            m = re.match(r"bytes=(\d+)-(\d+)", rng)
            s, e = int(m.group(1)), int(m.group(2))
            body = self.data[s:e + 1]
            return httpx.Response(
                206, content=body,
                headers={"Content-Range": f"bytes {s}-{e}/{self.SIZE}", "ETag": '"v1"'},
            )

        self._chunked(handler)
        self.assertEqual(self.dest.read_bytes(), self.data)
        origin_hits = [c for c in calls if c[0] == "http://origin/model.gguf"]
        self.assertEqual(len(origin_hits), 2)  # 初次探测 + 403 后刷新一次
        self.assertTrue(any(c[0] == "http://cdn/v2/model.gguf" for c in calls))

    def test_range_ignored_falls_back_on_probe_only(self):
        h = self._range_handler(ignore_range=True)
        with self._mock_client(h), \
             mock.patch("urllib.request.urlopen",
                        side_effect=lambda req, timeout=None: _resp(200, self.data, cl=self.SIZE)), \
             mock.patch("gui_app.models_downloader.time.sleep"), \
             mock.patch("gui_app.models_downloader._fetch_sizes",
                        return_value={"model.gguf": self.SIZE}):
            r = md.download_files("hf", "unsloth/Qwen-GGUF", ["model.gguf"],
                                  str(self.dest.parent), log_fn=self.logs.append)
        self.assertTrue(r["ok"])
        self.assertEqual(len(h.calls), 1)
        self.assertEqual((self.dest.parent / "unsloth" / "Qwen-GGUF" / "model.gguf").read_bytes(),
                         self.data)

    def test_non_retriable_404_and_416_no_fallback(self):
        for code in (404, 416):
            def handler(_req, c=code):
                return httpx.Response(c)
            with self._mock_client(handler), \
                 mock.patch.object(md, "_download_file") as df, \
                 mock.patch("gui_app.models_downloader.time.sleep"):
                with self.assertRaises(md.HttpError):
                    md._download_file_chunked(
                        "http://origin/model.gguf", str(self.dest), "model.gguf",
                        self.logs.append, self.events.append, None, expected_size=self.SIZE)
            df.assert_not_called()

    def test_interrupted_segment_retries_from_offset(self):
        broken = set()

        def breaker(s, _e):
            if s == 1024 and s not in broken:
                broken.add(s)
                return True
            return False

        h = self._range_handler(breaker=breaker)
        self._chunked(h)
        self.assertEqual(self.dest.read_bytes(), self.data)
        rngs = [r for r, _ in h.calls if r != (0, 0)]
        self.assertIn((1280, 1535), rngs)

    def test_dynamic_split_steals_slow_segment(self):
        gate = threading.Event()
        first_part_done = threading.Event()

        class SlowStream(httpx.SyncByteStream):
            def __init__(self, data, s, e):
                self._data = data[s:e + 1]
                self._s = s

            def __iter__(self):
                if self._s == 0:
                    yield self._data[:256]
                    first_part_done.set()
                    gate.wait(5)
                    yield self._data[256:]
                else:
                    yield self._data
                    if self._s > 0:
                        gate.set()

        def handler(request: httpx.Request) -> httpx.Response:
            rng = request.headers.get("range", "")
            m = re.match(r"bytes=(\d+)-(\d+)", rng)
            s, e = int(m.group(1)), int(m.group(2))
            if rng == "bytes=0-0":
                return httpx.Response(206, content=self.data[:1],
                                      headers={"Content-Range": f"bytes 0-0/{self.SIZE}", "ETag": '"v1"'})
            return httpx.Response(
                206,
                stream=SlowStream(self.data, s, e),
                headers={"Content-Range": f"bytes {s}-{e}/{self.SIZE}", "ETag": '"v1"'},
            )

        with mock.patch.object(md, "CHUNK_SEG_SIZE", self.SIZE), \
             mock.patch.object(md, "CHUNK_MIN_SPLIT", 256), \
             mock.patch.object(md, "CHUNK_WORKERS", 2), \
             mock.patch.object(md, "DOWNLOAD_CHUNK", 256):
            self._chunked(handler)
        self.assertTrue(first_part_done.is_set())
        self.assertTrue(gate.is_set())
        self.assertEqual(self.dest.read_bytes(), self.data)

    def test_retriable_failure_degrades_with_prefix_handoff(self):
        tmp, meta = md._chunk_temp_paths(str(self.dest))
        with open(tmp, "wb") as fh:
            fh.write(self.data[:512] + b"\x00" * (self.SIZE - 512))
        md._save_chunk_meta(meta, self.SIZE, '"v1"',
                            [[0, 512, 512], [512, 1024, 0], [1024, 1536, 0], [1536, 2048, 0]])

        def handler(request: httpx.Request) -> httpx.Response:
            if request.headers.get("range") == "bytes=0-0":
                return httpx.Response(206, content=self.data[:1],
                                      headers={"Content-Range": f"bytes 0-0/{self.SIZE}", "ETag": '"v1"'})
            raise httpx.ConnectError("reset")

        with self._mock_client(handler), \
             mock.patch("gui_app.models_downloader.time.sleep"), \
             mock.patch.object(md, "_download_file") as df:
            md._download_file_chunked(
                "http://origin/model.gguf", str(self.dest), "model.gguf",
                self.logs.append, self.events.append, None, expected_size=self.SIZE)
        df.assert_called_once()
        self.assertEqual(self.dest.read_bytes(), self.data[:512])
        self.assertEqual(self._temps(), [])

    def test_cancel_cleans_temp_and_unblocks_connect(self):
        ev = threading.Event()
        started = threading.Event()
        blocker = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            if request.headers.get("range") == "bytes=0-0":
                started.set()
                blocker.wait(10)
            return httpx.Response(206, content=self.data[:1],
                                  headers={"Content-Range": f"bytes 0-0/{self.SIZE}"})

        box = {}

        def run():
            try:
                self._chunked(handler, cancel=ev)
            except BaseException as e:
                box["e"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.assertTrue(started.wait(3))
        t0 = time.time()
        ev.set()
        t.join(3)
        self.assertFalse(t.is_alive())
        self.assertLess(time.time() - t0, 1.5)
        self.assertIsInstance(box.get("e"), md.DownloadCancelled)
        self.assertEqual(self._temps(), [])
        blocker.set()

    def test_small_file_uses_single_stream(self):
        with mock.patch("urllib.request.urlopen",
                        side_effect=lambda req, timeout=None: _resp(200, self.data[:512], cl=512)), \
             mock.patch("gui_app.models_downloader._fetch_sizes",
                        return_value={"model.gguf": 512}), \
             mock.patch.object(md, "_download_file_chunked") as chunked:
            r = md.download_files("hf", "unsloth/Qwen-GGUF", ["model.gguf"],
                                  str(self.dest.parent), log_fn=self.logs.append)
        self.assertTrue(r["ok"])
        chunked.assert_not_called()


class TestDownloadFiles(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name) / "models"
        self.logs = []

    def _run(self, urlopen_side_effect, files=("model.gguf", "mmproj-x.gguf"),
             cancel=None, cleanup=False, progress_cb=None):
        sizes = {f: 10 for f in files}
        with mock.patch("urllib.request.urlopen", side_effect=urlopen_side_effect), \
             mock.patch("gui_app.models_downloader.time.sleep"), \
             mock.patch("gui_app.models_downloader._fetch_sizes", return_value=sizes):
            return md.download_files(
                "hf", "unsloth/Qwen-GGUF", list(files), str(self.root),
                log_fn=self.logs.append, progress_cb=progress_cb,
                cancel_event=cancel, cleanup_on_cancel=cleanup)

    def test_two_level_layout_and_progress_order(self):
        events = []
        r = self._run([_resp(200, b"a" * 10, cl=10), _resp(200, b"b" * 10, cl=10)],
                      progress_cb=events.append)
        self.assertTrue(r["ok"])
        self.assertEqual(r["downloaded"], 2)
        self.assertEqual((self.root / "unsloth" / "Qwen-GGUF" / "model.gguf").read_bytes(), b"a" * 10)
        self.assertEqual((self.root / "unsloth" / "Qwen-GGUF" / "mmproj-x.gguf").read_bytes(), b"b" * 10)
        self.assertTrue(r["dir"].endswith(os.path.join("unsloth", "Qwen-GGUF")))
        self.assertEqual([e["file"] for e in events if e["type"] == "file_start"],
                         ["model.gguf", "mmproj-x.gguf"])
        self.assertEqual(events[-1]["type"], "file_done")

    def test_failure_continues_next(self):
        boom = OSError("reset")
        r = self._run([boom, boom, boom, _resp(200, b"b" * 10, cl=10)])
        self.assertFalse(r["ok"])
        self.assertEqual(r["downloaded"], 1)
        self.assertEqual(r["failed"][0]["file"], "model.gguf")
        self.assertTrue((self.root / "unsloth" / "Qwen-GGUF" / "mmproj-x.gguf").exists())

    def test_cancel_and_cleanup(self):
        ev = threading.Event()
        ev.set()
        r = self._run([_resp(200, b"a" * 10, cl=10)], cancel=ev)
        self.assertTrue(r["cancelled"])
        self.assertTrue((self.root / "unsloth" / "Qwen-GGUF").exists())
        self.assertFalse((self.root / "unsloth" / "Qwen-GGUF" / "model.gguf").exists())

        r2 = self._run([_resp(200, b"a" * 10, cl=10)], cancel=ev, cleanup=True)
        self.assertTrue(r2["cancelled"])
        self.assertFalse((self.root / "unsloth" / "Qwen-GGUF").exists())

    def test_invalid_path_rejected_without_download(self):
        r = self._run([_resp(200, b"a" * 10, cl=10)], files=("../escape.gguf", "ok.gguf"))
        self.assertFalse(r["ok"])
        self.assertEqual((r["failed"][0]["file"], r["failed"][0]["error"]),
                         ("../escape.gguf", "路径不合法"))
        self.assertTrue((self.root / "unsloth" / "Qwen-GGUF" / "ok.gguf").exists())


class TestDownloadUrls(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = Path(self._td.name)

    def _items(self):
        return [{"url": "u1", "filename": "a.zip", "size": 100, "label": "预编译"},
                {"url": "u2", "filename": "b.zip", "size": 200, "label": "cudart"}]

    def test_combined_progress_and_chunked(self):
        events, single_calls, chunk_calls = [], [], []
        big = md.CHUNK_MIN_SIZE

        def fake_df(url, dest, filename, log_fn, progress_cb=None, cancel_event=None,
                    expected_size=0, timeout=30, fail_fast=False, **_):
            single_calls.append((filename, fail_fast))
            for done in (expected_size // 2, expected_size):
                if progress_cb:
                    progress_cb({"type": "progress", "file": filename,
                                 "done": done, "total": expected_size,
                                 "pct": done / expected_size})
            Path(dest).write_bytes(b"x" * min(expected_size, 16))
            if progress_cb:
                progress_cb({"type": "file_done", "file": filename, "size": expected_size})

        def fake_chunk(url, dest, filename, log_fn, progress_cb=None, cancel_event=None,
                       expected_size=0, timeout=30, fail_fast=False, **_):
            chunk_calls.append((filename, fail_fast))
            for done in (expected_size // 2, expected_size):
                if progress_cb:
                    progress_cb({"type": "progress", "file": filename,
                                 "done": done, "total": expected_size,
                                 "pct": done / expected_size})
            Path(dest).write_bytes(b"x" * 16)
            if progress_cb:
                progress_cb({"type": "file_done", "file": filename, "size": expected_size})

        items = [{"url": "u1", "filename": "small.zip", "size": 100, "label": "预编译"},
                 {"url": "u2", "filename": "big.zip", "size": big, "label": "cudart"}]
        with mock.patch.object(md, "_download_file", side_effect=fake_df), \
             mock.patch.object(md, "_download_file_chunked", side_effect=fake_chunk), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            r = md.download_urls(items, str(self.root), progress_cb=events.append, fail_fast=True)
        self.assertTrue(r["ok"])
        self.assertEqual(r["downloaded"], 2)
        self.assertEqual(single_calls, [("预编译", True)])
        self.assertEqual(chunk_calls, [("cudart", True)])
        progress = [e for e in events if e["type"] == "progress"]
        total = 100 + big
        self.assertTrue(progress and all(p["total"] == total for p in progress))
        self.assertEqual([p["done"] for p in progress], sorted(p["done"] for p in progress))
        self.assertEqual(progress[-1]["done"], total)

    def test_fail_fast_stops_remaining_files(self):
        calls = []

        def fake_df(url, dest, filename, *_a, **_k):
            calls.append(filename)
            raise md.HttpError("boom")

        with mock.patch.object(md, "_download_file", side_effect=fake_df), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            r = md.download_urls(self._items(), str(self.root), fail_fast=True)
        self.assertFalse(r["ok"])
        self.assertEqual(calls, ["预编译"])
        self.assertEqual([f["file"] for f in r["failed"]], ["预编译", "cudart"])

    def test_cancel_keeps_completed_cleans_partial(self):
        ev = threading.Event()

        def fake_df(url, dest, filename, log_fn, progress_cb=None, cancel_event=None,
                    expected_size=0, timeout=30, **_):
            if filename == "预编译":
                Path(dest).write_bytes(b"x" * expected_size)
                return
            Path(dest).write_bytes(b"partial")
            ev.set()
            raise md.DownloadCancelled()

        with mock.patch.object(md, "_download_file", side_effect=fake_df), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            r = md.download_urls(self._items(), str(self.root), cancel_event=ev)
        self.assertFalse(r["ok"])
        self.assertTrue(r["cancelled"])
        self.assertTrue((self.root / "a.zip").exists())
        self.assertFalse((self.root / "b.zip").exists())

    def test_cancel_unblocks_stalled_read(self):
        ev = threading.Event()
        release = threading.Event()
        started = threading.Event()
        result = {}

        class StalledResp:
            status = 200
            headers = {"Content-Length": "100"}

            def read(self, n=-1):
                started.set()
                release.wait(10)
                raise OSError("connection closed")

            def close(self):
                release.set()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def _run():
            result["r"] = md.download_urls(
                [{"url": "http://x/pkg.zip", "filename": "pkg.zip", "size": 100, "label": "预编译"}],
                str(self.root), cancel_event=ev)

        with mock.patch("urllib.request.urlopen", return_value=StalledResp()), \
             mock.patch("gui_app.models_downloader.time.sleep"):
            t = threading.Thread(target=_run)
            t.start()
            self.assertTrue(started.wait(3))
            t0 = time.time()
            ev.set()
            t.join(5)
        self.assertFalse(t.is_alive())
        self.assertLess(time.time() - t0, 2.0)
        self.assertTrue(result["r"]["cancelled"])
        self.assertFalse((self.root / "pkg.zip").exists())

    def test_disk_shortage_and_invalid_filename_rejected(self):
        with mock.patch("gui_app.models_downloader.shutil.disk_usage") as du, \
             mock.patch("gui_app.models_downloader.os.makedirs"):
            du.return_value.free = 5
            r = md.download_urls(
                [{"url": "http://x/a.bin", "filename": "a.bin", "size": 10 ** 9}],
                str(self.root))
        self.assertFalse(r["ok"])
        self.assertIn("磁盘空间不足", r["error"])

        r2 = md.download_urls(
            [{"url": "http://x/a", "filename": "../a", "size": 10}], str(self.root))
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["failed"][0]["error"], "文件名不合法")


class TestConcurrencyGuard(unittest.TestCase):
    def test_begin_twice_rejected(self):
        self.assertTrue(md.begin_download())
        try:
            self.assertFalse(md.begin_download())
        finally:
            md.end_download()
        self.assertTrue(md.begin_download())
        md.end_download()


class TestModelDownloadMixin(unittest.TestCase):
    def setUp(self):
        from gui_app.api_mixins.models import ModelDownloadMixin
        self.api = ModelDownloadMixin()

    def test_open_repo_rejects_bad_id(self):
        with mock.patch("webbrowser.open") as mo:
            r = self.api.model_open_repo("hf", "../etc/passwd")
        self.assertFalse(r["ok"])
        mo.assert_not_called()

    def test_download_models_pushes_progress_and_done(self):
        def _fake_download(source, repo_id, files, dest_root, log_fn=None,
                           progress_cb=None, cancel_event=None, revision="",
                           cleanup_on_cancel=False):
            log_fn("开始下载")
            progress_cb({"type": "file_start", "file": "model.gguf", "idx": 1, "count": 1})
            progress_cb({"type": "file_done", "file": "model.gguf", "size": 100})
            return {"ok": True, "downloaded": 1, "failed": [], "cancelled": False,
                    "dir": "M:/models/u/q"}

        with mock.patch("gui_app.models_downloader.begin_download", return_value=True) as begin, \
             mock.patch("gui_app.models_downloader.download_files", side_effect=_fake_download), \
             mock.patch("gui_app.models_downloader.end_download") as end, \
             mock.patch("gui_app.llama_cpp.get_models_dir", return_value=Path("M:/models")), \
             mock.patch("gui_app.api_mixins.models.js_pusher") as pusher:
            r = self.api.model_download("hf", "u/q", ["model.gguf"])

        self.assertTrue(r["ok"])
        begin.assert_called_once_with()
        end.assert_called_once_with()
        pushed = [c.args[0] for c in pusher.push.call_args_list]
        self.assertIn("hfDownloadProgress", pushed)
        done = [c.args[1] for c in pusher.push.call_args_list if c.args[0] == "hfDownloadDone"]
        self.assertEqual(len(done), 1)
        self.assertEqual(done[0]["downloaded"], 1)

    def test_download_rejected_when_busy(self):
        with mock.patch("gui_app.models_downloader.begin_download", return_value=False), \
             mock.patch("gui_app.models_downloader.download_files") as dl:
            r = self.api.model_download("hf", "u/q", ["model.gguf"])
        self.assertFalse(r["ok"])
        dl.assert_not_called()

    def test_download_exception_still_pushes_done(self):
        with mock.patch("gui_app.models_downloader.begin_download", return_value=True), \
             mock.patch("gui_app.models_downloader.download_files", side_effect=RuntimeError("boom")), \
             mock.patch("gui_app.models_downloader.end_download"), \
             mock.patch("gui_app.llama_cpp.get_models_dir", return_value=Path("M:/models")), \
             mock.patch("gui_app.api_mixins.models.js_pusher") as pusher:
            r = self.api.model_download("hf", "u/q", ["model.gguf"])
        self.assertFalse(r["ok"])
        done = [c.args[1] for c in pusher.push.call_args_list if c.args[0] == "hfDownloadDone"]
        self.assertEqual(len(done), 1)
        self.assertIn("boom", done[0]["error"])


if __name__ == "__main__":
    unittest.main()
