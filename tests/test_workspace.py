"""workspace_store / workspace_service 核心存储、按路径清理与缓存清除单测。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app import discovery, workspace_store as ws
from gui_app.sqlite_util import CACHE_SCHEMA, connect_db
from gui_app.workspace_service import clear_workspace_cache, remove_history_for_path


class _WorkspaceTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cache_db = self.root / "cache.db"
        self.ws_db = self.root / "workspace.db"
        for target, val in [
            ("gui_app.workspace_service.THUMB_DIR", self.root / "thumbnails"),
            ("gui_app.workspace_service.CACHE_DB_FILE", self.cache_db),
            ("gui_app.workspace_service.WORKSPACE_DB_FILE", self.ws_db),
            ("gui_app.workspace_store.WORKSPACE_DB_FILE", self.ws_db),
            ("gui_app.discovery.CACHE_DB_FILE", self.cache_db),
        ]:
            p = mock.patch(target, val)
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self._tmp.cleanup)


class TestWorkspaceStore(_WorkspaceTestBase):
    def test_append_dedup_and_remove(self):
        ws.append_history_entry({"id": "a1", "original_path": "/v/1.mp4",
                                 "status": "ok", "title": "old", "tags": ["t1", "t2"]})
        ws.append_history_entry({"id": "a1", "original_path": "/v/1.mp4",
                                 "status": "ok", "title": "new", "tags": ["y"]})
        ws.append_history_entry({"id": "a2", "original_path": "/v/1.mp4", "status": "ok"})
        entries = ws.load_history()["entries"]
        self.assertEqual(len(entries), 2)
        got = ws.get_history_by_id("a1")
        self.assertEqual((got["title"], got["tags"]), ("new", ["y"]))
        ws.remove_history_by_id("a1")
        self.assertEqual([e["id"] for e in ws.load_history()["entries"]], ["a2"])


class TestRemoveHistoryForPath(_WorkspaceTestBase):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(discovery, "invalidate_thumbnail")
        p.start()
        self.addCleanup(p.stop)

    def test_matches_new_path_and_skipped_only(self):
        ws.append_history_entry(
            {"id": "vid1", "original_path": r"E:\lib\orig.mp4", "new_path": r"E:\lib\new.mp4", "status": "ok"}
        )
        self.assertFalse(remove_history_for_path(r"E:\lib\orig.mp4"))
        self.assertFalse(remove_history_for_path(r"E:\elsewhere\x.mp4"))
        discovery.invalidate_thumbnail.assert_not_called()

        self.assertTrue(remove_history_for_path(r"E:\lib\new.mp4"))
        self.assertEqual(ws.load_history()["entries"], [])
        discovery.invalidate_thumbnail.assert_called_once_with("vid1")

        ws.append_history_entry(
            {"id": "vid2", "original_path": r"E:\lib\same.mp4", "new_path": r"E:\lib\same.mp4", "status": "skipped"}
        )
        self.assertTrue(remove_history_for_path(r"E:\lib\same.mp4"))
        self.assertEqual(ws.load_history()["entries"], [])


class TestClearWorkspaceCache(_WorkspaceTestBase):
    def _seed_caches(self):
        with connect_db(self.cache_db, CACHE_SCHEMA, cache=True) as conn:
            conn.execute("INSERT INTO probe_cache VALUES ('k', 1, 2, 10, '', '', '', 0)")
            conn.execute("INSERT INTO similar_cache VALUES ('k', 'fast', 1, 2, '{}')")
        ws.append_history_entry({"id": "h1", "original_path": "/v/1.mp4", "status": "ok"})

    def test_clear_all_and_default_flags(self):
        self._seed_caches()
        r_keep = clear_workspace_cache(clear_history=False, clear_thumbs=False)
        self.assertFalse(r_keep["cleared"]["probe"])
        self.assertFalse(r_keep["cleared"]["similar"])
        with connect_db(self.cache_db, CACHE_SCHEMA, cache=True) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM probe_cache").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM similar_cache").fetchone()[0], 1)

        r = clear_workspace_cache(clear_probe=True, clear_similar=True)
        self.assertTrue(r["ok"] and r["cleared"]["probe"] and r["cleared"]["similar"])
        self.assertEqual(r["cleared"]["history"], 1)
        self.assertFalse(self.cache_db.exists())
        self.assertEqual(ws.load_history()["entries"], [])


if __name__ == "__main__":
    unittest.main()
