import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app import llama_cpp, llama_install


class _InstallEnv:
    PROBE_RANK = ()

    def _fake_build(self):
        return {"type": "cuda", "ver": "13", "key": "cuda-13",
                "precompiled_url": "http://x/pre.zip", "precompiled_size": 100,
                "cudart_url": "http://x/cudart.zip", "cudart_size": 100}

    def _patch_env(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        llama_dir = Path(td.name) / "llama.cpp"
        for p in (
            mock.patch.object(llama_cpp, "LLAMA_DIR", llama_dir),
            mock.patch("gui_app.llama_install.get_latest_release_assets",
                       return_value={"ok": True, "channels": [
                           {"id": "pre", "tag": "b123", "builds": [self._fake_build()]}]}),
            mock.patch.object(llama_install, "_STABLE_BUILDS", [self._fake_build()]),
            mock.patch("gui_app.llama_install._fetch_stable_build_from_api", return_value=None),
            mock.patch.object(llama_install, "_rank_proxies", return_value=list(self.PROBE_RANK)),
        ):
            p.start()
            self.addCleanup(p.stop)
        return llama_dir

    def _capture_llama_config(self):
        writes = []

        def _fake_update(mutator):
            cfg = {"enabled": False, "integrate": False}
            mutator(cfg)
            writes.append(dict(cfg))

        return mock.patch("gui_app.config_store.update_llama_config",
                          side_effect=_fake_update), writes


class TestInstallLifecycle(unittest.TestCase, _InstallEnv):
    @staticmethod
    def _fake_dl(items, dest_root, status="fail", cancel_event=None):
        for it in items:
            dest = Path(dest_root) / it["filename"]
            if status == "zip":
                with zipfile.ZipFile(dest, "w") as z:
                    z.writestr("llama-server.exe", "MZ")
            elif status == "readme_zip":
                with zipfile.ZipFile(dest, "w") as z:
                    z.writestr("readme.txt", "hi")
            else:
                dest.write_bytes(b"partial")
        if status == "cancel":
            if cancel_event is not None:
                cancel_event.set()
            return {"ok": False, "cancelled": True, "downloaded": 0, "failed": [], "dir": dest_root}
        if status == "fail":
            return {"ok": False, "cancelled": False, "downloaded": 0,
                    "failed": [{"file": "预编译", "error": "connection reset"}], "dir": dest_root}
        return {"ok": True, "cancelled": False, "downloaded": len(items), "failed": [], "dir": dest_root}

    def test_failed_and_bad_zip_clean_partial(self):
        llama_dir = self._patch_env()
        pre_zip = llama_dir / "_pre_cuda-13.zip"
        for status in ("fail", "readme_zip"):
            with mock.patch("gui_app.models_downloader.download_urls_parallel",
                            side_effect=lambda items, d, s=status, **_: self._fake_dl(items, d, s)):
                r = llama_cpp.install("cuda-13")
            self.assertFalse(r["ok"])
            self.assertFalse(pre_zip.exists())

    def test_cancel_mid_and_before_start(self):
        llama_dir = self._patch_env()
        pre_zip = llama_dir / "_pre_cuda-13.zip"
        ev = threading.Event()
        seen = {}

        def _cancel_dl(items, dest_root, cancel_event=None, **_):
            seen["ev"] = cancel_event
            return self._fake_dl(items, dest_root, "cancel", cancel_event)

        with mock.patch("gui_app.models_downloader.download_urls_parallel", side_effect=_cancel_dl):
            r = llama_cpp.install("cuda-13", stop_event=ev)
        self.assertTrue(not r["ok"] and r["cancelled"] and seen["ev"] is ev)
        self.assertFalse(pre_zip.exists())

        ev2 = threading.Event()
        ev2.set()
        r2 = llama_cpp.install("cuda-13", stop_event=ev2)
        self.assertTrue(not r2["ok"] and r2["cancelled"])
        self.assertFalse(pre_zip.exists())

    def test_unknown_channel_fails(self):
        self._patch_env()
        r = llama_cpp.install("cuda-13", channel="beta")
        self.assertFalse(r["ok"])
        self.assertIn("未找到版本渠道", r["error"])

    def test_install_auto_and_manual_enable_switches(self):
        llama_dir = self._patch_env()
        p, writes = self._capture_llama_config()
        with p, mock.patch("gui_app.models_downloader.download_urls_parallel",
                           side_effect=lambda items, d, **_: self._fake_dl(items, d, "zip")):
            r = llama_cpp.install("cuda-13")
        self.assertTrue(r["ok"])
        self.assertEqual(writes[-1], {"enabled": True, "integrate": True})
        self.assertFalse((llama_dir / "_pre_cuda-13.zip").exists())

        with p:
            r2 = llama_cpp.install("manual")
        self.assertTrue(r2["ok"] and r2["manual"])
        self.assertEqual(writes[-1], {"enabled": True, "integrate": True})

    def test_remove_success_disables_and_failure_keeps_switches(self):
        with tempfile.TemporaryDirectory() as td:
            llama_dir = Path(td) / "llama.cpp"
            llama_dir.mkdir(parents=True)
            (llama_dir / "llama-server.exe").write_bytes(b"MZ")
            with mock.patch.object(llama_cpp, "LLAMA_DIR", llama_dir), \
                 mock.patch("gui_app.llama_cpp.stop"), \
                 mock.patch("gui_app.llama_install.shutil.rmtree", side_effect=OSError("拒绝访问")), \
                 mock.patch("gui_app.config_store.update_llama_config") as upd:
                self.assertFalse(llama_cpp.remove()["ok"])
                upd.assert_not_called()

            p, writes = self._capture_llama_config()
            with mock.patch.object(llama_cpp, "LLAMA_DIR", llama_dir), \
                 mock.patch("gui_app.llama_cpp.stop"), p:
                self.assertTrue(llama_cpp.remove()["ok"])
            self.assertEqual(writes[-1], {"enabled": False, "integrate": False})
            self.assertFalse(llama_dir.exists())


def _fake_release(tag="b123", prerelease=False):
    rel = {"tag_name": tag,
           "assets": [{"name": f"llama-{tag}-bin-win-cpu-x64.zip",
                       "browser_download_url": "http://x/cpu.zip", "size": 1}]}
    if prerelease:
        rel["prerelease"] = True
    return rel


class TestReleaseCache(unittest.TestCase):
    def setUp(self):
        llama_install._cached_release = None
        llama_install._cached_release_at = 0.0
        llama_install._release_fetching = False
        self.addCleanup(setattr, llama_install, "_cached_release", None)
        self.addCleanup(setattr, llama_install, "_cached_release_at", 0.0)
        self.addCleanup(setattr, llama_install, "_release_fetching", False)

    def _gpu(self):
        return mock.patch.object(llama_install, "detect_gpu_cached",
                                 return_value={"cuda_max": "", "gpu_name": "x"})

    def test_waiter_rejects_stale_cache_and_refetches(self):
        llama_install._cached_release = {"ok": True, "stale": True}
        llama_install._cached_release_at = time.time() - 10 * llama_install._CACHE_TTL
        calls = []

        def fetch(*a, **k):
            calls.append(1)
            time.sleep(0.4)
            raise RuntimeError("network down")

        with mock.patch.object(llama_install, "_fetch_json", side_effect=fetch), self._gpu():
            def _run_a():
                try:
                    llama_cpp.get_latest_release_assets()
                except RuntimeError:
                    pass
            ta = threading.Thread(target=_run_a)
            ta.start()
            time.sleep(0.1)
            with self.assertRaises(RuntimeError):
                llama_cpp.get_latest_release_assets()
            ta.join()
        self.assertEqual(len(calls), 2)

    def test_waiter_gets_fresh_cache_after_success(self):
        result, calls = {}, []

        def fetch(*a, **k):
            calls.append(1)
            time.sleep(0.3)
            return [_fake_release()]

        with mock.patch.object(llama_install, "_fetch_json", side_effect=fetch), self._gpu():
            ta = threading.Thread(target=lambda: result.update(r=llama_cpp.get_latest_release_assets()))
            ta.start()
            time.sleep(0.1)
            rb = llama_cpp.get_latest_release_assets()
            ta.join()
        self.assertIs(result["r"], rb)
        self.assertEqual(len(calls), 1)

    def test_cache_timestamp_set_after_fetch(self):
        calls = []

        def slow_fetch(*a, **k):
            calls.append(1)
            time.sleep(0.35)
            return [_fake_release()]

        with mock.patch.object(llama_install, "_CACHE_TTL", 0.2), \
             mock.patch.object(llama_install, "_fetch_json", side_effect=slow_fetch), self._gpu():
            r1 = llama_cpp.get_latest_release_assets()
            r2 = llama_cpp.get_latest_release_assets()
        self.assertIs(r2, r1)
        self.assertEqual(len(calls), 1)


class TestReleaseChannels(unittest.TestCase):
    def setUp(self):
        llama_install._cached_release = None
        llama_install._cached_release_at = 0.0
        llama_install._release_fetching = False
        self.addCleanup(setattr, llama_install, "_cached_release", None)
        self.addCleanup(setattr, llama_install, "_cached_release_at", 0.0)
        self.addCleanup(setattr, llama_install, "_release_fetching", False)

    def test_pre_channel_and_empty_raises(self):
        with mock.patch.object(llama_install, "_fetch_json", return_value=[_fake_release("b2000", prerelease=True)]), \
             mock.patch.object(llama_install, "detect_gpu_cached", return_value={"cuda_max": "", "gpu_name": "x"}):
            r = llama_cpp.get_latest_release_assets()
        self.assertEqual(([c["id"] for c in r["channels"]], r["channels"][0]["tag"]), (["pre"], "b2000"))

        llama_install._cached_release = None
        with mock.patch.object(llama_install, "_fetch_json", return_value=[{"tag_name": "x", "assets": []}]), \
             mock.patch.object(llama_install, "detect_gpu_cached", return_value={"cuda_max": "", "gpu_name": "x"}):
            with self.assertRaises(RuntimeError):
                llama_cpp.get_latest_release_assets()


class TestInstallAutoSources(unittest.TestCase, _InstallEnv):
    ACC = tuple(f"https://acc{i}" for i in range(1, 6))
    PROBE_RANK = ACC

    def setUp(self):
        p = mock.patch.object(llama_install, "_AUTO_PROXIES", self.ACC)
        p.start()
        self.addCleanup(p.stop)
        self.calls = []

    def _install(self, proxy: str = "", failed_urls=frozenset()):
        self._patch_env()
        p, _ = self._capture_llama_config()

        def _dl(items, dest_root, fail_fast=False, **_):
            self.calls.append(([it["url"] for it in items], fail_fast))
            failed = [it for it in items if it["url"] in failed_urls]
            for it in items:
                dest = Path(dest_root) / it["filename"]
                if it["url"] in failed_urls:
                    dest.write_bytes(b"partial")
                else:
                    with zipfile.ZipFile(dest, "w") as z:
                        z.writestr("llama-server.exe", "MZ")
            return {"ok": not failed, "cancelled": False,
                    "downloaded": len(items) - len(failed),
                    "failed": [{"file": it["label"], "error": "reset"} for it in failed],
                    "dir": dest_root}

        with p, mock.patch("gui_app.models_downloader.download_urls_parallel", side_effect=_dl):
            return llama_cpp.install("cuda-13", log_fn=lambda _s: None, proxy=proxy)

    def test_direct_success_single_pass(self):
        self.assertTrue(self._install()["ok"])
        self.assertEqual(self.calls, [(["http://x/pre.zip", "http://x/cudart.zip"], True)])

    def test_only_failed_archive_retried_across_accelerators(self):
        r = self._install(failed_urls={"http://x/cudart.zip", "https://acc1/http://x/cudart.zip"})
        self.assertTrue(r["ok"])
        self.assertEqual([batch for batch, _ in self.calls], [
            ["http://x/pre.zip", "http://x/cudart.zip"],
            ["https://acc1/http://x/cudart.zip"],
            ["https://acc2/http://x/cudart.zip"],
        ])
        self.assertTrue(all(ff for _, ff in self.calls))

    def test_all_sources_fail_in_order(self):
        direct = ["http://x/pre.zip", "http://x/cudart.zip"]
        failed = set(direct) | {f"{acc}/{u}" for acc in self.ACC for u in direct}
        r = self._install(failed_urls=failed)
        self.assertFalse(r["ok"])
        tried = [batch[0].rpartition("http://x/")[0].rstrip("/") for batch, _ in self.calls]
        self.assertEqual(tried, ["", *self.ACC])

    def test_non_source_error_stops_switching(self):
        self._patch_env()
        p, _ = self._capture_llama_config()
        calls = []

        def _dl(*_, **__):
            calls.append(1)
            return {"ok": False, "error": "磁盘空间不足：约需 1 GB，剩余 1 MB",
                    "downloaded": 0, "failed": [], "cancelled": False, "dir": ""}

        with p, mock.patch("gui_app.models_downloader.download_urls_parallel", side_effect=_dl):
            r = llama_cpp.install("cuda-13", log_fn=lambda _s: None)
        self.assertEqual(len(calls), 1)
        self.assertIn("磁盘空间不足", r["error"])

    def test_manual_proxy_single_pass_without_fail_fast(self):
        r = self._install(proxy="https://p", failed_urls={
            "https://p/http://x/pre.zip", "https://p/http://x/cudart.zip"})
        self.assertFalse(r["ok"])
        self.assertEqual(self.calls, [([f"https://p/http://x/{n}.zip" for n in ("pre", "cudart")], False)])


if __name__ == "__main__":
    unittest.main()
