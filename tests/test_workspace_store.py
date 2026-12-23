import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tempfile
import unittest
from unittest.mock import patch


class TestWorkspaceStore(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws_dir = Path(self._tmp.name)
        self.db_file = self.ws_dir / "workspace.db"
        self._patches = [
            patch("gui_app.workspace_store.WORKSPACE_DB_FILE", self.db_file),
        ]
        for p in self._patches:
            p.start()
        import gui_app.workspace_store as ws
        self.ws = ws

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def test_append_and_load(self):
        self.ws.append_history_entry({"id": "a1", "original_path": "/v/1.mp4",
                                      "status": "ok", "tags": ["t1", "t2"]})
        h = self.ws.load_history()
        self.assertEqual(len(h["entries"]), 1)
        self.assertEqual(h["entries"][0]["id"], "a1")
        self.assertEqual(h["entries"][0]["tags"], ["t1", "t2"])

    def test_dedup_same_id_and_path(self):
        self.ws.append_history_entry({"id": "a1", "original_path": "/v/1.mp4",
                                      "status": "ok", "title": "old", "tags": ["x"]})
        self.ws.append_history_entry({"id": "a1", "original_path": "/v/1.mp4",
                                      "status": "ok", "title": "new", "tags": ["y"]})
        h = self.ws.load_history()
        self.assertEqual(len(h["entries"]), 1)
        self.assertEqual(h["entries"][0]["title"], "new")
        self.assertEqual(h["entries"][0]["tags"], ["y"])

    def test_different_id_not_deduped(self):
        self.ws.append_history_entry({"id": "a1", "original_path": "/v/1.mp4",
                                      "status": "ok"})
        self.ws.append_history_entry({"id": "a2", "original_path": "/v/1.mp4",
                                      "status": "ok"})
        h = self.ws.load_history()
        self.assertEqual(len(h["entries"]), 2)

    def test_get_and_remove_history_by_id(self):
        self.ws.append_history_entry({"id": "r1", "original_path": "/v/1.mp4",
                                      "status": "ok", "tags": ["a"]})
        got = self.ws.get_history_by_id("r1")
        self.assertIsNotNone(got)
        self.assertEqual(got["tags"], ["a"])
        self.ws.remove_history_by_id("r1")
        h = self.ws.load_history()
        self.assertEqual(len(h["entries"]), 0)


if __name__ == "__main__":
    unittest.main()
