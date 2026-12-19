"""Keep each acknowledged Gemini upload alive only for the current quiz."""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager, suppress
from pathlib import Path
from threading import Event

PROCESSING_SECONDS = 60
REQUEST_SECONDS = 5


class MediaCancelled(Exception):
    """The user stopped preparing a quiz."""


def _delete(client, name):
    # Only this best-effort request may fail without replacing the quiz outcome.
    with suppress(Exception):
        client.delete_file(name=name, retry=None, timeout=REQUEST_SECONDS)
        return
    logging.getLogger(__name__).warning(
        "Could not confirm removal of uploaded quiz media."
    )


def _prepare(upload, client, directory, stop, cleanup):
    def check_cancelled():
        if stop.is_set():
            raise MediaCancelled

    ready = []
    for filename in ("temp_frame.png", "video_segment.mp4"):
        check_cancelled()
        media = upload(Path(directory) / filename)
        name = media.name
        if not name:
            raise ValueError("Upload returned no file reference.")
        cleanup.callback(_delete, client, name)
        deadline = time.monotonic() + PROCESSING_SECONDS
        while media.state.name == "PROCESSING":
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Quiz media processing timed out.")
            if stop.wait(min(1, remaining)):
                raise MediaCancelled
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Quiz media processing timed out.")
            media = client.get_file(
                name=name, retry=None, timeout=min(REQUEST_SECONDS, remaining)
            )
        check_cancelled()
        if media.state.name != "ACTIVE" or media.name != name:
            raise ValueError("Quiz media was not ready.")
        ready.append(media)
    return tuple(ready)


@asynccontextmanager
async def prepared_media(upload, client, directory, *, cancelled, cleaning):
    """Keep Qt responsive while the synchronous SDK prepares and deletes files."""
    if cancelled():
        raise MediaCancelled
    stop = Event()
    cleanup = ExitStack()
    with ThreadPoolExecutor(max_workers=1) as worker:
        preparation = worker.submit(_prepare, upload, client, directory, stop, cleanup)
        try:
            while not preparation.done():
                await asyncio.sleep(0.1)
                if cancelled():
                    raise MediaCancelled
            yield preparation.result()
        finally:
            stop.set()
            # Queue behind any in-flight upload so even a late response is reclaimed.
            deletion = worker.submit(cleanup.close)
            while not deletion.done():
                await asyncio.sleep(0.1)
                if not deletion.done():
                    cleaning()
            deletion.result()
