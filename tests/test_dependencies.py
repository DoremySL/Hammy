"""find_tool：WinGet portable 包归档布局定位。"""
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import unittest

from batch_rename import dependencies


class TestFindToolWingetPackages(unittest.TestCase):
    def test_packages_layout(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = (Path(td) / "Microsoft" / "WinGet" / "Packages"
                       / "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
                       / "ffmpeg-7.1-full_build" / "bin")
            bin_dir.mkdir(parents=True)
            exe = bin_dir / "ffmpeg.exe"
            exe.write_bytes(b"")
            with mock.patch.dict(os.environ, {"LOCALAPPDATA": td}), \
                 mock.patch("platform.system", return_value="Windows"), \
                 mock.patch("shutil.which", return_value=None):
                self.assertEqual(dependencies.find_tool("ffmpeg"), str(exe))
