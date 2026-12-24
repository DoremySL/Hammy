"""媒体业务服务：NFO 导出、海报生成、标记已处理、目录导出、排除移回/回收站与手动重命名。"""
from __future__ import annotations

import errno
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import discovery
from .constants import PROBE_POOL_WORKERS
from .workspace_paths import THUMB_DIR, TRANSCRIBE_SRT_DIR, stable_id
from .workspace_store import (
    append_history_entry,
    get_history_by_id,
    get_history_export_info,
    get_history_nfo,
    remove_adhoc,
    update_adhoc_path,
)
from batch_rename.dedup import DUPLICATES_DIR
from batch_rename.env import FAILED_DIR


def _safe_scan() -> Dict[str, Any]:
    try:
        return discovery.scan_all()
    except Exception as e:
        return {"error": str(e)}


def _move_file_safe(src: str, dst: str) -> None:
    """长路径移动文件，跨盘符自动回退复制+删除。"""
    from batch_rename.utils import to_long_path
    src_l, dst_l = to_long_path(src), to_long_path(dst)
    try:
        os.replace(src_l, dst_l)
    except OSError as e:
        if e.errno != errno.EXDEV and getattr(e, "winerror", None) != 17:
            raise
        shutil.copy2(src_l, dst_l)
        os.remove(src_l)


def _write_poster_file(video_path: str, vid: str, target: Path) -> bool:
    from batch_rename.utils import to_long_path
    data = discovery.generate_poster(video_path, vid)
    if not data:
        return False
    tmp_l = to_long_path(str(target.with_suffix(".jpg.tmp")))
    try:
        with open(tmp_l, "wb") as f:
            f.write(data)
        os.replace(tmp_l, to_long_path(str(target)))
        return True
    except OSError:
        try:
            os.unlink(tmp_l)
        except OSError:
            pass
        raise


def _probe_nfo_info(video_path: str) -> Dict[str, Any]:
    from batch_rename.dependencies import DependencyError, ffmpeg_tools
    from batch_rename.video import probe_meta
    if not ffmpeg_tools.ffprobe:
        try:
            ffmpeg_tools.locate()
        except DependencyError:
            return {}
    return probe_meta(video_path, threading.Event())


def _record_manual_processed(vid: str, old_path: str, new_path: str,
                             info: Optional[Dict[str, Any]] = None) -> None:
    """写入 history 与初始 NFO（跳过 LLM，保留原 id 供缓存/还原使用）。"""
    from batch_rename.nfo import build_nfo_xml
    from batch_rename.utils import path_stat

    if info is None:
        info = _probe_nfo_info(new_path)
    video_info = info.get("video") or {}
    w, h = video_info.get("width"), video_info.get("height")
    size = int(info.get("size") or 0)
    if not size:
        try:
            size = path_stat(new_path).st_size
        except OSError:
            size = 0
    title = Path(new_path).stem
    orig_name = Path(old_path).name
    append_history_entry({
        "id": vid or stable_id(old_path),
        "original_path": old_path,
        "new_path": new_path,
        "original_name": orig_name,
        "new_name": Path(new_path).name,
        "status": "ok",
        "title": title,
        "plot": "",
        "tags": [],
        "info": {
            "duration": info.get("duration", 0),
            "size": size,
            "resolution": f"{w}x{h}" if w and h else "",
            "codec": video_info.get("codec", ""),
        },
        "processed_at": time.time(),
        "nfo_xml": build_nfo_xml(title, "", [], info, orig_name, "ok"),
    })


def _sync_after_manual_rename(vid: str, old_path: str, new_path: str,
                              mark_processed: bool = False) -> None:
    """手动重命名后同步 manifest、history 与缓存 id。"""
    update_adhoc_path(old_path, new_path)
    hist = get_history_by_id(vid) if vid else None
    old_vid = (hist or {}).get("id") or vid or stable_id(old_path)
    if hist:
        hist["new_path"] = new_path
        hist["new_name"] = Path(new_path).name
        append_history_entry(hist)
        return
    if mark_processed:
        _record_manual_processed(old_vid, old_path, new_path)
        return
    new_vid = stable_id(new_path)
    if old_vid == new_vid:
        return
    tp = THUMB_DIR / f"{old_vid}.jpg"
    if tp.exists():
        try:
            os.replace(tp, THUMB_DIR / f"{new_vid}.jpg")
        except OSError as e:
            sys.stderr.write(f"[media] 迁移缩略图失败 ({old_vid}): {e}\n")
    srt = TRANSCRIBE_SRT_DIR / f"{old_vid}.srt"
    if srt.exists():
        try:
            os.replace(srt, TRANSCRIBE_SRT_DIR / f"{new_vid}.srt")
        except OSError as e:
            sys.stderr.write(f"[media] 迁移 SRT 失败 ({old_vid}): {e}\n")
    from .tagger import rename_tagger_vid
    from .transcribe_cpp import rename_transcript_vid
    rename_transcript_vid(old_vid, new_vid)
    rename_tagger_vid(old_vid, new_vid)


def _recycle_files(paths: List[str]) -> Tuple[List[str], List[str]]:
    """移入系统回收站（SHFileOperationW），返回 (成功路径, 错误列表)。"""
    errors: List[str] = []
    targets: List[str] = []
    for p in paths:
        if Path(p).is_file():
            targets.append(p)
        else:
            errors.append(f"{Path(p).name}: 文件不存在")
    if not targets:
        return [], errors

    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND), ("wFunc", ctypes.c_uint),
            ("pFrom", ctypes.c_wchar_p), ("pTo", ctypes.c_wchar_p),
            ("fFlags", ctypes.c_ushort), ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", ctypes.c_wchar_p),
        ]

    buf = ctypes.create_unicode_buffer("\u0000".join(targets) + "\u0000\u0000")
    op = SHFILEOPSTRUCTW()
    op.wFunc = 3
    op.pFrom = ctypes.cast(buf, ctypes.c_wchar_p)
    op.fFlags = 0x40 | 0x10 | 0x4 | 0x400
    res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    moved = [p for p in targets if not Path(p).exists()]
    if res != 0 or op.fAnyOperationsAborted:
        errors += [f"{Path(p).name}: 移入回收站失败" for p in targets if Path(p).exists()]
    return moved, errors


# ── NFO 导出 ──


def _export_nfo_one(vid: str, tagger_items: Optional[List[Any]] = None) -> Dict[str, Any]:
    from batch_rename.nfo import add_nfo_tags, write_nfo_xml
    from batch_rename.utils import os_error_text, path_exists
    row = get_history_export_info(vid)
    if not row:
        return {"ok": False, "message": "未找到已处理记录"}
    orig_path, new_path, xml = row
    target_video = new_path or orig_path
    if not target_video or not path_exists(target_video):
        return {"ok": False, "message": f"视频文件不存在: {target_video}"}
    if not xml:
        return {"ok": False, "message": "数据库中无 NFO 数据"}
    if tagger_items:
        xml = add_nfo_tags(xml, tagger_items)
    target = Path(target_video).with_suffix(".nfo")
    try:
        write_nfo_xml(str(target), xml)
    except OSError as e:
        return {"ok": False, "message": f"写入失败: {os_error_text(e)}"}
    return {"ok": True, "message": f"已导出到: {target.name}", "target_path": str(target)}


def export_nfo(vid: str, with_tagger: bool = False) -> Dict[str, Any]:
    """将数据库中的 NFO 导出到视频目录 <新名>.nfo。"""
    tagger_items = None
    if with_tagger:
        from .tagger import load_processed_tagger_map
        tagger_items = load_processed_tagger_map([vid]).get(str(vid))
    return _export_nfo_one(vid, tagger_items)


def export_nfo_batch(vids: List[str], with_tagger: bool = False) -> Dict[str, Any]:
    """批量导出 NFO。"""
    items_map: Dict[str, List[Any]] = {}
    if with_tagger and vids:
        from .tagger import load_processed_tagger_map
        items_map = load_processed_tagger_map(vids)
    ok = failed = 0
    errors = []
    for vid in vids:
        r = _export_nfo_one(vid, items_map.get(str(vid)))
        if r.get("ok"):
            ok += 1
        else:
            failed += 1
            errors.append(r.get("message", "未知错误"))
    return {"ok": failed == 0, "ok_count": ok, "failed_count": failed, "errors": errors[:10]}


# ── 海报 / 标记已处理 / 排除移回 / 回收站 ──


def generate_posters(vids: List[str]) -> Dict[str, Any]:
    """按 history thumb_time 生成 <视频名>-poster.jpg。"""
    ok_count, errors = 0, []
    for vid in vids:
        try:
            p = (get_history_by_id(vid) or {}).get("new_path", "")
            if not p or not Path(p).is_file():
                errors.append(f"{Path(p).name if p else vid}: 视频不存在")
                continue
            target = Path(p).with_name(f"{Path(p).stem}-poster.jpg")
            if not _write_poster_file(p, vid, target):
                errors.append(f"{Path(p).name}: 抽帧失败")
                continue
            ok_count += 1
        except Exception as e:
            errors.append(f"{vid}: {e}")
    return {"ok": True, "ok_count": ok_count, "failed_count": len(errors), "errors": errors}


def mark_processed(items: List[Dict[str, str]]) -> Dict[str, Any]:
    """不改名直接将待处理视频移入已处理。"""
    if not isinstance(items, list) or not items:
        return {"ok": False, "error": "没有选中文件"}
    targets: List[Tuple[str, str]] = []
    errors: List[str] = []
    for item in items:
        fp = item.get("path", "")
        vid = item.get("id", "") or stable_id(fp)
        if not fp or not Path(fp).is_file():
            errors.append(f"{Path(fp).name if fp else vid}: 文件不存在")
            continue
        if get_history_by_id(vid):
            continue
        targets.append((vid, fp))
    count = 0
    if targets:
        from batch_rename.dependencies import DependencyError, ffmpeg_tools
        if not ffmpeg_tools.ffprobe:
            try:
                ffmpeg_tools.locate()
            except DependencyError:
                pass
        infos: Dict[str, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=min(PROBE_POOL_WORKERS, len(targets))) as ex:
            for fp, info in zip((fp for _, fp in targets), ex.map(_probe_nfo_info, (fp for _, fp in targets))):
                infos[fp] = info
        for vid, fp in targets:
            _record_manual_processed(vid, fp, fp, info=infos.get(fp))
            count += 1
    return {"ok": True, "count": count, "errors": errors, "scan": _safe_scan()}


def move_failed_out(paths: List[str]) -> Dict[str, Any]:
    """把排除视频移出 _failed/_duplicates 目录回到上级目录。"""
    from batch_rename.naming import resolve_collision
    from batch_rename.utils import rename_file, to_long_path
    moved, errors, old_dirs = 0, [], []
    for fp in paths:
        try:
            p = Path(fp)
            if not p.is_file():
                errors.append(f"{p.name}: 文件不存在")
                continue
            if p.parent.name.lower() not in (FAILED_DIR, DUPLICATES_DIR):
                errors.append(f"{p.name}: 不在排除目录中")
                continue
            dest_dir = p.parent.parent
            src_long = to_long_path(str(p))
            dest, status = resolve_collision(dest_dir, p.stem, p.suffix, src_long)
            if status == "error":
                errors.append(f"{p.name}: 上级目录存在同名冲突")
                continue
            if status == "skipped":
                continue
            ok, err = rename_file(src_long, to_long_path(str(dest)))
            if not ok:
                errors.append(f"{p.name}: {err}")
                continue
            moved += 1
            old_dirs.append(str(p.parent))
        except Exception as e:
            errors.append(f"{Path(fp).name}: {e}")
    discovery.prune_excluded_dirs(old_dirs)
    return {"ok": True, "moved": moved, "errors": errors, "scan": _safe_scan()}


def move_to_recycle(paths: List[str]) -> Dict[str, Any]:
    """把排除视频移入系统回收站。"""
    moved, errors = _recycle_files(paths)
    discovery.prune_excluded_dirs([str(Path(fp).parent) for fp in moved])
    return {"ok": True, "moved": len(moved), "errors": errors, "scan": _safe_scan()}


# ── 导出到文件夹 ──


def export_to_folder(items: List[Dict[str, str]], dest: str,
                     with_nfo: bool = False,
                     with_tagger: bool = False,
                     with_poster: bool = False,
                     with_sub: bool = False) -> Dict[str, Any]:
    """将视频及关联 NFO/字幕/海报移动到目标文件夹。"""
    from batch_rename.naming import resolve_collision
    from batch_rename.nfo import add_nfo_tags, write_nfo_xml
    from batch_rename.utils import os_error_text, to_long_path

    dest_dir = Path(dest)
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return {"ok": False, "error": f"无法创建目标目录: {os_error_text(e)}"}

    tagger_map: Dict[str, List[Any]] = {}
    if with_nfo and with_tagger:
        from .tagger import load_processed_tagger_map
        vids = [it.get("id", "") for it in items if it.get("id")]
        tagger_map = load_processed_tagger_map(vids)

    moved = nfo_count = sub_count = poster_count = 0
    errors: List[str] = []
    exported_paths: List[str] = []

    for item in items:
        vid = item.get("id", "")
        fp = item.get("path", "")
        try:
            p = Path(fp)
            src_long = to_long_path(str(p))
            if not os.path.isfile(src_long):
                errors.append(f"{p.name}: 文件不存在")
                continue
            target, status = resolve_collision(dest_dir, p.stem, p.suffix, src_long)
            if status == "error":
                errors.append(f"{p.name}: 目标目录存在同名冲突")
                continue
            if status == "skipped":
                continue
            try:
                _move_file_safe(str(p), str(target))
            except OSError as e:
                errors.append(f"{p.name}: {os_error_text(e)}")
                continue
            moved += 1
            exported_paths.append(fp)

            if with_nfo:
                nfo_done = False
                t_items = tagger_map.get(str(vid)) if with_tagger and vid else None
                sibling = p.with_suffix(".nfo")
                nfo_target = target.with_suffix(".nfo")
                if os.path.isfile(to_long_path(str(sibling))):
                    try:
                        if t_items:
                            orig_xml = Path(to_long_path(str(sibling))).read_text(encoding="utf-8")
                            merged = add_nfo_tags(orig_xml, t_items)
                            if merged != orig_xml:
                                write_nfo_xml(str(nfo_target), merged)
                                os.remove(to_long_path(str(sibling)))
                            else:
                                _move_file_safe(str(sibling), str(nfo_target))
                        else:
                            _move_file_safe(str(sibling), str(nfo_target))
                        nfo_done = True
                    except (OSError, UnicodeDecodeError) as e:
                        errors.append(f"{sibling.name}: {os_error_text(e) if isinstance(e, OSError) else e}")
                if not nfo_done and vid:
                    xml = get_history_nfo(vid)
                    if xml:
                        if t_items:
                            xml = add_nfo_tags(xml, t_items)
                        try:
                            write_nfo_xml(str(nfo_target), xml)
                            nfo_done = True
                        except OSError as e:
                            errors.append(f"{nfo_target.name}: {os_error_text(e)}")
                if nfo_done:
                    nfo_count += 1

            if with_sub:
                for suf in (".srt", ".zh.srt"):
                    sub = p.with_suffix(suf)
                    if os.path.isfile(to_long_path(str(sub))):
                        try:
                            _move_file_safe(str(sub), str(target.with_suffix(suf)))
                            sub_count += 1
                        except OSError as e:
                            errors.append(f"{sub.name}: {os_error_text(e)}")

            if with_poster:
                poster = p.with_name(f"{p.stem}-poster.jpg")
                poster_target = target.with_name(f"{target.stem}-poster.jpg")
                if os.path.isfile(to_long_path(str(poster))):
                    try:
                        _move_file_safe(str(poster), str(poster_target))
                        poster_count += 1
                    except OSError as e:
                        errors.append(f"{poster.name}: {os_error_text(e)}")
                elif vid and _write_poster_file(str(target), vid, poster_target):
                    poster_count += 1
        except Exception as e:
            errors.append(f"{Path(fp).name}: {e}")

    for fp in exported_paths:
        try:
            remove_adhoc(fp)
        except Exception as e:
            sys.stderr.write(f"[media] remove_adhoc 失败 ({fp}): {e}\n")

    return {"ok": True, "moved": moved, "nfo_count": nfo_count,
            "sub_count": sub_count, "poster_count": poster_count,
            "errors": errors, "scan": _safe_scan()}


# ── 手动重命名 ──


def manual_rename(items: List[Dict[str, str]], mode: str, text: str,
                  text2: str = "", dry_run: bool = True,
                  use_regex: bool = False, match_all: bool = True,
                  case_mode: str = "", match_subtitles: bool = False,
                  mark_processed_flag: bool = False) -> Dict[str, Any]:
    """手动批量重命名视频（预览 / 执行）。"""
    from batch_rename.naming import (
        MAX_COLLISION_SUFFIX, apply_manual_transform,
        match_subtitle_files, rename_video, resolve_collision,
    )
    from batch_rename.utils import os_error_text, path_exists, to_long_path

    if not isinstance(items, list) or not items:
        return {"ok": False, "error": "没有选中文件"}
    if mode == "remove" and not text.strip():
        return {"ok": False, "error": "请输入要删除的文本"}
    if use_regex and mode in ("remove", "replace") and text.strip():
        try:
            re.compile(text)
        except re.error as e:
            return {"ok": False, "error": f"正则表达式错误: {e}"}

    previews: List[Dict[str, Any]] = []
    errors: List[str] = []
    renamed = skipped = sub_renamed = 0
    counter = 0
    planned: Dict[str, set] = {}
    sub_map: Dict[int, List[Tuple[str, str]]] = {}
    if match_subtitles:
        dirs = {os.path.normcase(os.path.dirname(it.get("path", ""))) for it in items}
        if len(dirs) == 1 and dirs != {os.path.normcase("")}:
            d = Path(items[0]["path"]).parent
            sub_paths = [str(p) for p in d.glob("*.ass") if p.is_file()]
            for vi, sl in match_subtitle_files([it.get("path", "") for it in items], sub_paths):
                sub_map[vi] = sl

    for idx, item in enumerate(items):
        fp = item.get("path", "")
        vid = item.get("id", "")
        p = Path(fp)
        if not p.is_file():
            errors.append(f"{p.name}: 文件不存在")
            continue
        if mode == "replace" and "${" in text2:
            new_stem, err = apply_manual_transform(
                p.stem, mode, text, text2, use_regex, None, match_all, case_mode)
            if not err and new_stem != p.stem:
                counter += 1
                new_stem, err = apply_manual_transform(
                    p.stem, mode, text, text2, use_regex, counter, match_all, case_mode)
        else:
            new_stem, err = apply_manual_transform(
                p.stem, mode, text, text2, use_regex, None, match_all, case_mode)
        if err:
            if dry_run:
                previews.append({"id": vid, "path": fp, "name": p.name,
                                 "new_name": p.name, "changed": False, "note": err})
            else:
                errors.append(f"{p.name}: {err}")
            continue
        if new_stem == p.stem:
            skipped += 1
            previews.append({"id": vid, "path": fp, "name": p.name,
                             "new_name": p.name, "changed": False, "note": ""})
            for sp, _ in sub_map.get(idx, []):
                sub_path = Path(sp)
                previews.append({"id": "", "path": sp, "name": sub_path.name,
                                 "new_name": sub_path.name, "changed": False,
                                 "note": "", "kind": "sub"})
            continue
        if dry_run:
            target, status = resolve_collision(p.parent, new_stem, p.suffix, to_long_path(str(p)))
            if status == "error":
                previews.append({"id": vid, "path": fp, "name": p.name,
                                 "new_name": p.name, "changed": False, "note": "同名冲突过多"})
                continue
            if status == "skipped":
                previews.append({"id": vid, "path": fp, "name": p.name,
                                 "new_name": p.name, "changed": False, "note": "仅大小写变化无法重命名"})
                continue
            reserved = planned.setdefault(os.path.normcase(str(p.parent)), set())
            if target.name.lower() in reserved:
                bumped = None
                for bump_i in range(1, MAX_COLLISION_SUFFIX + 1):
                    cand = p.parent / f"{new_stem}_{bump_i}{p.suffix}"
                    if cand.name.lower() not in reserved and not path_exists(cand):
                        bumped = cand
                        break
                if bumped is None:
                    previews.append({"id": vid, "path": fp, "name": p.name,
                                     "new_name": p.name, "changed": False, "note": "同名冲突过多"})
                    continue
                target = bumped
            reserved.add(target.name.lower())
            previews.append({
                "id": vid, "path": fp, "name": p.name,
                "new_name": target.name, "changed": True,
                "note": "" if target.name == f"{new_stem}{p.suffix}" else f"同名，将重命名为 {target.name}",
            })
            for sp, lang in sub_map.get(idx, []):
                sub_path = Path(sp)
                sub_name = f"{target.stem}.{lang}.ass" if lang else f"{target.stem}.ass"
                if sub_path.name.lower() == sub_name.lower():
                    continue
                note = "目标已存在，将跳过" if path_exists(sub_path.parent / sub_name) else ""
                previews.append({"id": "", "path": sp, "name": sub_path.name,
                                 "new_name": sub_name, "changed": True,
                                 "note": note, "kind": "sub"})
            continue

        errs: List[str] = []
        new_path, rstatus = rename_video(str(p), new_stem, errs)
        if rstatus == "skipped":
            skipped += 1
            continue
        if rstatus != "ok":
            errors.append(f"{p.name}: {errs[-1] if errs else '重命名失败'}")
            continue
        renamed += 1
        _sync_after_manual_rename(vid, fp, new_path, mark_processed=mark_processed_flag)
        for sp, lang in sub_map.get(idx, []):
            sub_path = Path(sp)
            sub_name = f"{Path(new_path).stem}.{lang}.ass" if lang else f"{Path(new_path).stem}.ass"
            if sub_path.name.lower() == sub_name.lower():
                continue
            if path_exists(sub_path.parent / sub_name):
                errors.append(f"{sub_path.name}: 目标 {sub_name} 已存在，字幕未改名")
                continue
            try:
                os.replace(to_long_path(str(sub_path)),
                           to_long_path(str(sub_path.parent / sub_name)))
            except OSError as e:
                errors.append(f"{sub_path.name}: {os_error_text(e)}")
                continue
            sub_renamed += 1

    if dry_run:
        return {"ok": True, "items": previews, "errors": errors,
                "sub_total": sum(len(sl) for sl in sub_map.values())}
    return {"ok": renamed > 0, "renamed": renamed, "skipped": skipped,
            "sub_renamed": sub_renamed,
            "sub_total": sum(len(sl) for sl in sub_map.values()),
            "errors": errors, "scan": _safe_scan()}
