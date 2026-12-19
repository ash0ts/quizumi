"""Build a bounded, synchronized quiz input using local files only."""

import re
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import ass
import pysrt

WINDOW_MS = 12_000


def subtitles(source: Path):
    if source.suffix.lower() == ".srt":
        for cue in pysrt.open(str(source), encoding="utf-8-sig"):
            yield cue.start.ordinal, cue.end.ordinal, cue.text
    elif source.suffix.lower() == ".ass":
        with source.open(encoding="utf-8-sig") as file:
            for cue in ass.parse(file).events:
                if isinstance(cue, ass.Dialogue):
                    text = re.sub(r"\{[^}]*\}", "", cue.text)
                    yield (
                        round(cue.start.total_seconds() * 1000),
                        round(cue.end.total_seconds() * 1000),
                        text.replace(r"\N", "\n").replace(r"\n", "\n"),
                    )
    else:
        raise ValueError("Choose an SRT or ASS subtitle file.")


def write_window(source, output, start, stop):
    selected = pysrt.SubRipFile()
    for begin, end, text in subtitles(Path(source)):
        begin, end = max(begin, start), min(end, stop)
        if begin < end and text.strip():
            selected.append(
                pysrt.SubRipItem(
                    index=len(selected) + 1,
                    start=pysrt.SubRipTime.from_ordinal(begin - start),
                    end=pysrt.SubRipTime.from_ordinal(end - start),
                    text=text.strip(),
                )
            )
    if not selected:
        raise ValueError("No subtitles overlap the selected clip in both languages.")
    selected.save(str(output), encoding="utf-8")


def ffmpeg(*args):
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
