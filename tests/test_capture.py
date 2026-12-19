import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.capture import capture, ffmpeg, subtitles


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "Install FFmpeg"
)
class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.video = folder / "test.mp4"
        self.ja = folder / "test.srt"
        self.en = folder / "test.ass"
        self.ja.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nBEFORE\n\n"
            "2\n00:00:01,000 --> 00:00:04,000\nどこで\n\n"
            "3\n00:00:13,000 --> 00:00:15,000\nえきで\n\n"
            "4\n00:00:15,000 --> 00:00:17,000\nAFTER\n",
            encoding="utf-8",
        )
        self.en.write_text(
            "[Script Info]\nScriptType: v4.00+\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Comment: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,COMMENT\n"
            "Dialogue: 0,0:00:03.00,0:00:04.00,Default,,0,0,0,,Where?\n"
            "Dialogue: 0,0:00:13.00,0:00:15.00,Default,,0,0,0,,At the station.\n",
            encoding="utf-8",
        )

    def test_real_bounded_media_and_caption_window(self):
        ffmpeg(
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=12:duration=15",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=sample_rate=44100:channel_layout=mono:d=15",
            "-metadata",
            "title=Do not retain",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            self.video,
        )
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            capture(self.video, self.ja, self.en, 14000) as out,
        ):
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-loglevel",
                    "error",
                    "-show_format",
                    "-show_streams",
                    "-of",
                    "json",
                    out / "video_segment.mp4",
                ],
                capture_output=True,
                check=True,
            )
            info = json.loads(probe.stdout)
            self.assertAlmostEqual(float(info["format"]["duration"]), 12, delta=0.1)
            self.assertNotIn("Do not retain", str(info))
            self.assertEqual(
                {stream["codec_type"] for stream in info["streams"]}, {"video", "audio"}
            )
            self.assertTrue(
                (out / "temp_frame.png").read_bytes().startswith(b"\x89PNG")
            )
            self.assertEqual(
                list(subtitles(out / "jp_segment.srt")),
                [(0, 2000, "どこで"), (11000, 12000, "えきで")],
            )
            self.assertEqual(
                list(subtitles(out / "en_segment.srt")),
                [(1000, 2000, "Where?"), (11000, 12000, "At the station.")],
            )
            raise RuntimeError("interrupted")
        self.assertFalse(out.exists())

    def test_invalid_time_or_missing_dialogue_never_runs_ffmpeg(self):
        with patch("src.capture.ffmpeg") as render:
            for pos in (0, 500, 30000):
                with (
                    self.assertRaises(ValueError),
                    capture(self.video, self.ja, self.en, pos),
                ):
                    self.fail("invalid capture was exposed")
            render.assert_not_called()

    def test_failed_encoder_never_yields_a_capture(self):
        with (
            self.assertRaises(subprocess.CalledProcessError),
            capture(self.video, self.ja, self.en, 14000),
        ):
            self.fail("missing video was accepted")
