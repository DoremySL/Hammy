import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import tempfile
import unittest
from unittest import mock

from gui_app import tagger, term_store
from gui_app.term_store import (
    add_term,
    delete_terms,
    get_tagger_term,
    import_terms,
    load_term_library,
    normalize_disabled_groups,
    normalize_term_library_items,
    set_term_library_disabled_groups,
    set_term_library_mode,
    update_term,
)
from gui_app.sqlite_util import WORKSPACE_SCHEMA, connect_db


def _strip_ids(items):
    return [{k: v for k, v in it.items() if k != "id"} for it in items]


class TestNormalizeTagLibraryItems(unittest.TestCase):
    def test_filter_and_strip(self):
        items = [
            {"keyword": " a ", "description": " d ", "related": " r1 ", "group": " g "},
            {"keyword": ""},
            "x",
            {"description": "no kw"},
        ]
        self.assertEqual(normalize_term_library_items(items),
                         [{"keyword": "a", "description": "d", "related": "r1", "group": "g"}])

    def test_missing_fields_default_empty(self):
        self.assertEqual(normalize_term_library_items([{"keyword": "k"}]),
                         [{"keyword": "k", "description": "", "related": "", "group": ""}])

    def test_non_list(self):
        self.assertEqual(normalize_term_library_items("nope"), [])


class TestNormalizeDisabledGroups(unittest.TestCase):
    def test_dedup_and_strip(self):
        self.assertEqual(normalize_disabled_groups([" a ", "a", "", None, "b"]),
                         ["a", "", "b"])

    def test_non_list(self):
        self.assertEqual(normalize_disabled_groups("a"), [])
        self.assertEqual(normalize_disabled_groups(None), [])


class TestDisabledGroupsRoundtrip(unittest.TestCase):
    def _save_and_load(self, items, disabled):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_file = Path(tmp.name) / "workspace.db"
        with mock.patch.object(term_store, "WORKSPACE_DB_FILE", db_file):
            import_terms(items)
            set_term_library_mode("enhanced")
            if disabled is not None:
                set_term_library_disabled_groups(disabled)
            return load_term_library()

    def test_roundtrip_keeps_live_groups(self):
        items = [{"keyword": "a", "group": "画质"}, {"keyword": "b", "group": ""}]
        loaded = self._save_and_load(items, ["画质", ""])
        self.assertEqual(loaded["disabled_groups"], ["画质", ""])

    def test_stale_groups_pruned_on_save(self):
        items = [{"keyword": "a", "group": "画质"}]
        loaded = self._save_and_load(items, ["画质", "已删组", ""])
        self.assertEqual(loaded["disabled_groups"], ["画质"])

    def test_default_param_empty(self):
        loaded = self._save_and_load([{"keyword": "a", "group": ""}], None)
        self.assertEqual(loaded["disabled_groups"], [])


class TestLoadTermLibraryMap(unittest.TestCase):
    def _load(self, items):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_file = Path(tmp.name) / "workspace.db"
        tagger._lib_cache = {"sig": None, "map": None}
        self.addCleanup(setattr, tagger, "_lib_cache", {"sig": None, "map": None})
        with connect_db(db_file, WORKSPACE_SCHEMA) as conn:
            conn.executemany(
                "INSERT INTO term_items (keyword, description, related, group_name, sort_order) "
                "VALUES (?, ?, ?, ?, ?)",
                [(it.get("keyword", ""), it.get("description", ""),
                  it.get("related", ""), it.get("group", ""), i)
                 for i, it in enumerate(items)],
            )
        with mock.patch("gui_app.workspace_paths.WORKSPACE_DB_FILE", db_file), \
             mock.patch.object(term_store, "WORKSPACE_DB_FILE", db_file):
            return tagger.load_term_library_map()

    def test_duplicate_warns_in_ui(self):
        items = [
            {"related": "hero", "keyword": "英雄", "group": tagger.GROUP_CHAR_IP},
            {"related": "hero", "keyword": "主角", "group": tagger.GROUP_CHAR_IP},
        ]
        with mock.patch.object(tagger.js_pusher, "push") as push:
            lib = self._load(items)
        self.assertEqual(lib["hero"]["zh"], "英雄")
        push.assert_called_once()
        method, msg, level = push.call_args[0]
        self.assertEqual(method, "appendLog")
        self.assertIn("重复英文名", msg)
        self.assertIn("hero", msg)
        self.assertEqual(level, "info")


class TestSaveLoadRoundtrip(unittest.TestCase):
    def _roundtrip(self, mode):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_file = Path(tmp.name) / "workspace.db"
        items = [{"keyword": "海边", "description": "海边的场景"}]
        with mock.patch.object(term_store, "WORKSPACE_DB_FILE", db_file):
            import_terms(items)
            set_term_library_mode(mode)
            loaded = load_term_library()
        return loaded

    def test_roundtrip_modes(self):
        for raw, expected in (("on", "on"), ("enhanced", "enhanced"),
                              ("off", "off"), ("bogus", "off")):
            loaded = self._roundtrip(raw)
            self.assertEqual(loaded["mode"], expected)
            self.assertEqual(_strip_ids(loaded["items"]),
                             [{"keyword": "海边", "description": "海边的场景",
                               "related": "", "group": ""}])

    def test_roundtrip_new_fields(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_file = Path(tmp.name) / "workspace.db"
        items = [{"keyword": "4K", "description": "高分辨率",
                  "related": "2160p UHD", "group": "画质"}]
        with mock.patch.object(term_store, "WORKSPACE_DB_FILE", db_file):
            import_terms(items)
            set_term_library_mode("enhanced")
            loaded = load_term_library()
        self.assertEqual(_strip_ids(loaded["items"]), items)

    def test_missing_db_defaults_off(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with mock.patch.object(term_store, "WORKSPACE_DB_FILE", Path(tmp.name) / "absent.db"):
            self.assertEqual(load_term_library(),
                             {"mode": "off", "disabled_groups": [], "items": []})


class TestIncrementalTermCrud(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_file = Path(self._tmp.name) / "workspace.db"
        self._patch = mock.patch.object(term_store, "WORKSPACE_DB_FILE", self.db_file)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_add_update_delete_and_prefs(self):
        r1 = add_term({"keyword": "灵梦", "description": "巫女", "related": "hakurei_reimu", "group": "Hammy-tagger"})
        self.assertTrue(r1["ok"])
        tid = r1["item"]["id"]
        self.assertIsNotNone(get_tagger_term("hakurei_reimu"))
        dup = add_term({"keyword": "灵梦", "group": "其他"})
        self.assertFalse(dup["ok"])
        dup_rel = add_term({"keyword": "博丽灵梦", "related": "HAKUREI_REIMU", "group": "Hammy-tagger-G"})
        self.assertFalse(dup_rel["ok"])

        self.assertEqual(set_term_library_mode("enhanced")["mode"], "enhanced")
        self.assertEqual(set_term_library_disabled_groups(["Hammy-tagger", "不存在"])["disabled_groups"],
                         ["Hammy-tagger"])

        up = update_term(tid, {"keyword": "博丽灵梦", "description": "红白", "related": "hakurei_reimu", "group": "其他"})
        self.assertTrue(up["ok"])
        self.assertEqual(up["disabled_groups"], [])

        d = delete_terms([tid])
        self.assertEqual(d["deleted"], 1)
        self.assertEqual(load_term_library()["items"], [])


class TestImportPresetTags(unittest.TestCase):
    def _run(self, preset, existing=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        repo = Path(tmp.name) / "repo"
        repo.mkdir()
        db_file = Path(tmp.name) / "workspace.db"
        (repo / "preset_terms.json").write_text(
            json.dumps(preset, ensure_ascii=False), encoding="utf-8")
        with mock.patch.object(tagger, "_repo_dir", lambda: repo), \
             mock.patch.object(term_store, "WORKSPACE_DB_FILE", db_file):
            if existing is not None:
                import_terms(existing["items"])
                set_term_library_mode(existing["mode"])
                if existing.get("disabled_groups"):
                    set_term_library_disabled_groups(existing["disabled_groups"])
            r = tagger.import_preset_terms()
            loaded = load_term_library()
        return r, loaded

    def test_off_mode_imports_keeps_off(self):
        preset = [{"keyword": "博丽灵梦", "description": "", "related": "hakurei_reimu",
                   "group": "Hammy-tagger"}]
        r, disk = self._run(preset)
        self.assertEqual(r["imported"], 1)
        self.assertEqual(r["mode"], "off")
        self.assertEqual(disk["mode"], "off")
        self.assertEqual(disk["items"][0]["keyword"], "博丽灵梦")
        self.assertEqual(disk["items"][0]["group"], "Hammy-tagger")

    def test_idempotent_and_on_keeps_mode(self):
        preset = [{"keyword": "博丽灵梦", "description": "", "related": "hakurei_reimu",
                   "group": "Hammy-tagger"}]
        existing = {"mode": "on", "disabled_groups": [],
                    "items": [{"keyword": "博丽灵梦", "description": "旧",
                               "related": "hakurei_reimu", "group": "Hammy-tagger"}]}
        r, disk = self._run(preset, existing)
        self.assertEqual(r["imported"], 0)
        self.assertEqual(r["skipped"], 1)
        self.assertEqual(r["mode"], "on")
        self.assertEqual(disk["items"][0]["description"], "旧")

    def test_keyword_conflict_skipped(self):
        preset = [{"keyword": "水手服", "description": "", "related": "sailor_fuku",
                   "group": "Hammy-tagger"}]
        existing = {"mode": "enhanced", "disabled_groups": [],
                    "items": [{"keyword": "水手服", "description": "自建",
                               "related": "", "group": "服装"}]}
        r, disk = self._run(preset, existing)
        self.assertEqual(r["imported"], 0)
        self.assertEqual(r["skipped"], 1)
        self.assertEqual(r["mode"], "enhanced")
        self.assertEqual(len(disk["items"]), 1)

    def test_off_mode_duplicate_no_save(self):
        preset = [{"keyword": "博丽灵梦", "description": "", "related": "hakurei_reimu",
                   "group": "Hammy-tagger"}]
        existing = {"mode": "off", "disabled_groups": [],
                    "items": [{"keyword": "博丽灵梦", "description": "d",
                               "related": "hakurei_reimu", "group": "Hammy-tagger"}]}
        r, disk = self._run(preset, existing)
        self.assertEqual(r["imported"], 0)
        self.assertEqual(r["mode"], "off")
        self.assertEqual(disk["mode"], "off")


class TestTaggerInjection(unittest.TestCase):
    LIB = {"hakurei_reimu": {"zh": "灵梦", "desc": "红白", "group": "Hammy-tagger"},
           "touhou": {"zh": "东方", "desc": "", "group": "Hammy-tagger"},
           "school_uniform": {"zh": "制服", "desc": "", "group": "Hammy-tagger-G"},
           "unknown_tag": {"zh": "库外有词条但输出未含", "desc": "", "group": "Hammy-tagger-G"}}
    ENTRY = {"character_tags": [{"name": "hakurei_reimu", "score": 0.9}],
             "ip_tags": [{"name": "touhou", "score": 0.8}],
             "general_tags": [{"name": "school_uniform", "score": 0.7},
                               {"name": "not_in_lib", "score": 0.6}]}

    def test_injection_split(self):
        hits, gen_hits = tagger.tagger_injection(self.ENTRY, self.LIB, 15)
        self.assertEqual([h["keyword"] for h in hits], ["灵梦", "东方"])
        self.assertEqual([g["keyword"] for g in gen_hits], ["制服"])

    def test_injection_c_truncated_after_filter(self):
        hits, gen_hits = tagger.tagger_injection(self.ENTRY, self.LIB, 0)
        self.assertEqual(gen_hits, [])
        self.assertEqual(len(hits), 2)

    def test_injection_disabled_groups(self):
        hits, gen_hits = tagger.tagger_injection(
            self.ENTRY, self.LIB, 15, disabled_groups={"Hammy-tagger"})
        self.assertEqual(hits, [])
        self.assertEqual([g["keyword"] for g in gen_hits], ["制服"])
        hits2, gen_hits2 = tagger.tagger_injection(
            self.ENTRY, self.LIB, 15, disabled_groups={"Hammy-tagger-G"})
        self.assertEqual([h["keyword"] for h in hits2], ["灵梦", "东方"])
        self.assertEqual(gen_hits2, [])

    def test_injection_lib_none_empty(self):
        hits, gen_hits = tagger.tagger_injection(self.ENTRY, None, 15)
        self.assertEqual(hits, [])
        self.assertEqual(gen_hits, [])


if __name__ == "__main__":
    unittest.main()
