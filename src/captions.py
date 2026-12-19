"""Share one subtitle parser and time base between the player and the offline exporter."""

import argparse
import io
import json
import os
import re
from pathlib import Path
from unicodedata import normalize

import ass  # type: ignore[import-untyped]
import pysrt  # type: ignore[import-untyped]

WINDOW_MS = 12_000
MAX_SOURCE_BYTES = 2 * 1024 * 1024
MAX_CUES = 32
MAX_TEXT = 240
MAX_EXPORT_BYTES = 65_536


def subtitles(source: Path):
    """Yield dialogue in milliseconds, skipping non-dialogue ASS records."""
    if not source.is_file():
        raise ValueError("Choose a local subtitle file.")
    with source.open("rb") as stream:
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Each subtitle track must fit within 2 MiB.")
    text = raw.decode("utf-8-sig")
    if source.suffix.lower() == ".srt":
        for cue in pysrt.from_string(text, error_handling=pysrt.ERROR_RAISE):
            yield cue.start.ordinal, cue.end.ordinal, cue.text
    elif source.suffix.lower() == ".ass":
        for event in ass.parse(io.StringIO(text)).events:
            if isinstance(event, ass.Dialogue):
                plain = re.sub(r"\{[^}]*\}", "", event.text)
                yield (
                    round(event.start.total_seconds() * 1000),
                    round(event.end.total_seconds() * 1000),
                    plain.replace(r"\N", "\n").replace(r"\n", "\n"),
                )
    else:
        raise ValueError("Choose an SRT or ASS subtitle file.")


def window(source, start, stop):
    """Clip to the half-open selection and return relative millisecond offsets."""
    if not 0 < stop - start <= WINDOW_MS or start < 0:
        raise ValueError("Play part of the video first.")
    selected = []
    for begin, end, text in subtitles(Path(source)):
        begin, end = max(begin, start), min(end, stop)
        if begin < end and text.strip():
            if len(selected) >= MAX_CUES or len(text) > 2048:
                raise ValueError("Too many captions in this selection.")
            selected.append((begin - start, end - start, text.strip()))
    if not selected:
        raise ValueError("No subtitles overlap the selected clip in both languages.")
    return sorted(selected, key=lambda cue: cue[0])


def write_window(source, output, start, stop):
    """Rebase a clip into a standalone SRT track for the online quiz."""
    selected = pysrt.SubRipFile()
    for begin, end, text in window(source, start, stop):
        selected.append(
            pysrt.SubRipItem(
                index=len(selected) + 1,
                start=pysrt.SubRipTime.from_ordinal(begin),
                end=pysrt.SubRipTime.from_ordinal(end),
                text=text,
            )
        )
    selected.save(str(output), encoding="utf-8")


def _plain(text):
    line = normalize("NFC", " ".join(re.sub(r"<[^>]*>", "", text).split()))
    if (
        not line
        or len(line.encode("utf-16-le")) > 2 * MAX_TEXT
        or re.search(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", line)
    ):
        raise ValueError("Choose shorter, plain-text dialogue.")
    return line


def practice_file(japanese, english, position_ms):
    """Pair by time only. Never include filenames, absolute playhead, media or credentials."""
    start = max(0, position_ms - WINDOW_MS)
    ja = window(japanese, start, position_ms)
    en = window(english, start, position_ms)
    cues = []
    for begin, end, text in ja:
        overlap, hint = max(
            ((min(end, b) - max(begin, a), line) for a, b, line in en),
            key=lambda pair: pair[0],
        )
        if overlap <= 0:
            continue
        cues.append(
            {"startMs": begin, "endMs": end, "ja": _plain(text), "en": _plain(hint)}
        )
    if not cues:
        raise ValueError("Choose a moment when both subtitle tracks overlap.")
    data = json.dumps(
        {"format": "quizumi.captions.v1", "cues": cues}, ensure_ascii=False
    ).encode("utf-8")
    if len(data) > MAX_EXPORT_BYTES:
        raise ValueError("Choose a shorter selection.")
    return data


def save_practice(destination, japanese, english, position_ms):
    """Create the caption window once with owner-only permissions on POSIX."""
    data = practice_file(japanese, english, position_ms)
    path = Path(destination)
    if path.suffix.lower() != ".json":
        raise ValueError("Choose a new .json file.")
    # Only a new file can be created, even if a picker races another writer.
    with open(path, "xb", opener=lambda p, f: os.open(p, f, 0o600)) as file:
        file.write(data)


def main():
    """Offer the same export without launching PyQt or requiring VLC."""
    parser = argparse.ArgumentParser(
        description="Save up to 12 seconds of paired captions locally."
    )
    parser.add_argument("japanese", type=Path)
    parser.add_argument("english", type=Path)
    parser.add_argument(
        "--at-ms", type=int, required=True, help="selection end in milliseconds"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new private .json file"
    )
    args = parser.parse_args()
    try:
        save_practice(args.out, args.japanese, args.english, args.at_ms)
    except FileExistsError:
        parser.error("Choose a new output file.")
    # Parser errors may include private text or paths.
    except Exception:  # noqa: BLE001  # pylint: disable=broad-exception-caught
        parser.error(
            "Check both subtitle tracks, time range, UTF-8 encoding and output path."
        )


if __name__ == "__main__":
    main()
