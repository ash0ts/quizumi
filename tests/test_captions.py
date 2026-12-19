import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.captions import MAX_SOURCE_BYTES, practice_file, save_practice


class CaptionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.jp = root / "private.srt"
        self.en = root / "private.ass"
        self.output = root / "window.captions.json"
        self.jp.write_text(
            "1\n00:00:00,000 --> 00:00:02,000\nBEFORE\n\n"
            "2\n00:00:01,000 --> 00:00:04,000\n<b>駅で</b>\n\n"
            "3\n00:00:13,000 --> 00:00:15,000\n<i>猫は</i>\n\n"
            "4\n00:00:14,000 --> 00:00:16,000\nAFTER\n",
            encoding="utf-8-sig",
        )
        self.en.write_text(
            "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Comment: 0,0:00:01.00,0:00:04.00,Default,,0,0,0,,COMMENT\n"
            "Dialogue: 0,0:00:01.00,0:00:02.50,Default,,0,0,0,,Smaller overlap\n"
            "Dialogue: 0,0:00:02.50,0:00:04.00,Default,,0,0,0,,{\\i1}At the\\Nstation.\n"
            "Dialogue: 0,0:00:13.00,0:00:15.00,Default,,0,0,0,,The cat…\n",
            encoding="utf-8",
        )
        self.expected = {
            "format": "quizumi.captions.v1",
            "cues": [
                {"startMs": 0, "endMs": 2000, "ja": "駅で", "en": "At the station."},
                {"startMs": 11000, "endMs": 12000, "ja": "猫は", "en": "The cat…"},
            ],
        }

    def test_cli_exports_only_plain_text_and_relative_offsets(self):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.captions",
                str(self.jp),
                str(self.en),
                "--at-ms",
                "14000",
                "--out",
                str(self.output),
            ],
            check=True,
            env={},
        )
        self.assertEqual(json.loads(self.output.read_bytes()), self.expected)
        if os.name == "posix":
            self.assertEqual(self.output.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            save_practice(self.output, self.jp, self.en, 14000)
        self.assertEqual(json.loads(self.output.read_bytes()), self.expected)

    def test_never_pairs_nonoverlapping_lines(self):
        self.jp.write_text("1\n00:00:04,000 --> 00:00:13,000\nえき\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overlap"):
            save_practice(self.output, self.jp, self.en, 14000)
        self.assertFalse(self.output.exists())

    def test_untrusted_input_is_rejected_before_saving(self):
        for body in (
            "あ" * 241,
            "駅\u202eで",
            "😅" * 121,
            "a" * (MAX_SOURCE_BYTES + 1),
        ):
            self.jp.write_text(
                "1\n00:00:02,000 --> 00:00:03,000\n" + body + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                save_practice(self.output, self.jp, self.en, 14000)
            self.assertFalse(self.output.exists())

    def test_window_cannot_grow_unbounded(self):
        self.jp.write_text(
            "".join(
                f"{i}\n00:00:02,000 --> 00:00:03,000\nこんにちは\n\n"
                for i in range(1, 34)
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Too many"):
            practice_file(self.jp, self.en, 14000)
