"""clear_workspace_cache 单测：「清除全部」须一并清掉探针缓存与去重指纹缓存。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gui_app import workspace_store
from gui_app.sqlite_util import CACHE_SCHEMA, connect_db
from gui_app.workspace_service import clear_workspace_cache


class _ClearTestBase(unittest.TestCase):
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

    def _seed_caches(self):
        with connect_db(self.cache_db, CACHE_SCHEMA, cache=True) as conn:
            conn.execute(
                "INSERT INTO probe_cache VALUES ('k', 1, 2, 10, '', '', '', 0)"
            )
            conn.execute(
                "INSERT INTO similar_cache VALUES ('k', 'fast', 1, 2, '{}')"
            )
        workspace_store.append_history_entry(
            {"id": "h1", "original_path": "/v/1.mp4", "status": "ok"}
        )


class TestClearWorkspaceCache(_ClearTestBase):
    def test_clear_all_clears_probe_and_similar_cache(self):
        self._seed_caches()
        r = clear_workspace_cache(clear_probe=True, clear_similar=True)
        self.assertTrue(r["ok"])
        self.assertTrue(r["cleared"]["probe"])
        self.assertTrue(r["cleared"]["similar"])
        self.assertEqual(r["cleared"]["history"], 1)
        self.assertFalse(self.cache_db.exists())
        self.assertEqual(workspace_store.load_history()["entries"], [])

    def test_default_flags_keep_probe_and_similar_cache(self):
        self._seed_caches()
        r = clear_workspace_cache(clear_history=False, clear_thumbs=False)
        self.assertFalse(r["cleared"]["probe"])
        self.assertFalse(r["cleared"]["similar"])
        self.assertTrue(self.cache_db.exists())
        with connect_db(self.cache_db, CACHE_SCHEMA, cache=True) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM probe_cache").fetchone()[0], 1)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM similar_cache").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
