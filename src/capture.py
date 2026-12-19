"""Build a bounded, synchronized quiz input using local files only."""

import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .captions import WINDOW_MS, subtitles, write_window

__all__ = ["capture", "ffmpeg", "subtitles", "write_window"]


def ffmpeg(*args):
    """Run an unattended local media operation with a deadline."""
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", *map(str, args)],
        capture_output=True,
        timeout=45,
        check=True,
    )


@contextmanager
def capture(video, japanese, english, position_ms):
    """Offer only validated files and remove all captures on every exit path."""
    if position_ms <= 0:
        raise ValueError("Play part of the video before starting a quiz.")
    start = max(0, position_ms - WINDOW_MS)
    length = (position_ms - start) / 1000
    with TemporaryDirectory(prefix="quizumi-") as folder:
        directory = Path(folder)
        write_window(japanese, directory / "jp_segment.srt", start, position_ms)
        write_window(english, directory / "en_segment.srt", start, position_ms)
        clip = directory / "video_segment.mp4"
        frame = directory / "temp_frame.png"
        # Re-encode for frame-accurate seeking and strip chapters, metadata and
        # unrelated tracks. Only the first video and optional first audio remain.
        ffmpeg(
            "-ss",
            start / 1000,
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            video,
            "-t",
            length,
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-vf",
            "scale='min(960,iw)':-2",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            clip,
        )
        ffmpeg("-sseof", "-0.25", "-i", clip, "-frames:v", "1", frame)
        if not all(p.is_file() and p.stat().st_size > 0 for p in (frame, clip)):
            raise ValueError("No usable video frame was captured.")
        yield directory
