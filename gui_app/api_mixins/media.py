"""视频探针、缩略图、NFO 导出、还原与排除文件操作（薄适配层）。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import discovery, media_service
from ..workspace_service import restore_video, restore_videos
from ..workspace_store import delete_history_tag


class MediaMixin:
    """媒体资源相关 API。"""

    def get_probe(self, path: str, vid: str) -> Dict[str, Any]:
        return {"id": vid, "path": path, "info": discovery.probe_video(path)}

    def get_thumb(self, path: str, vid: str) -> Optional[str]:
        return discovery.generate_thumbnail(path, vid)

    def export_nfo(self, vid: str, with_tagger: bool = False) -> Dict[str, Any]:
        return media_service.export_nfo(vid, with_tagger=with_tagger)

    def export_nfo_batch(self, vids: List[str], with_tagger: bool = False) -> Dict[str, Any]:
        return media_service.export_nfo_batch(vids, with_tagger=with_tagger)

    def delete_history_tag(self, vid: str, tag: str) -> Dict[str, Any]:
        if not delete_history_tag(vid, tag):
            return {"ok": False, "error": "未找到对应记录或标签"}
        return {"ok": True}

    def generate_posters(self, vids: List[str]) -> Dict[str, Any]:
        return media_service.generate_posters(vids)

    def restore(self, vid: str) -> Dict[str, Any]:
        return restore_video(vid)

    def restore_batch(self, vids: List[str]) -> Dict[str, Any]:
        return restore_videos(vids)

    def mark_processed(self, items: List[Dict[str, str]]) -> Dict[str, Any]:
        return media_service.mark_processed(items)

    def move_failed_out(self, paths: List[str]) -> Dict[str, Any]:
        return media_service.move_failed_out(paths)

    def move_to_recycle(self, paths: List[str]) -> Dict[str, Any]:
        return media_service.move_to_recycle(paths)

    def play_video(self, path: str) -> Dict[str, Any]:
        try:
            if not Path(path).is_file():
                return {"ok": False, "error": "文件不存在"}
            os.startfile(path)
            return {"ok": True}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def export_to_folder(self, items: List[Dict[str, str]], dest: str,
                         with_nfo: bool = False,
                         with_tagger: bool = False,
                         with_poster: bool = False,
                         with_sub: bool = False) -> Dict[str, Any]:
        return media_service.export_to_folder(
            items, dest, with_nfo=with_nfo, with_tagger=with_tagger,
            with_poster=with_poster, with_sub=with_sub)

    def manual_rename(self, items: List[Dict[str, str]], mode: str, text: str,
                      text2: str = "", dry_run: bool = True,
                      use_regex: bool = False, match_all: bool = True,
                      case_mode: str = "", match_subtitles: bool = False,
                      mark_processed: bool = False) -> Dict[str, Any]:
        return media_service.manual_rename(
            items, mode, text, text2=text2, dry_run=dry_run,
            use_regex=use_regex, match_all=match_all, case_mode=case_mode,
            match_subtitles=match_subtitles, mark_processed_flag=mark_processed)
