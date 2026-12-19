import asyncio
import unittest
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from src.remote_media import MediaCancelled, prepared_media


def media(name, state="ACTIVE"):
    return SimpleNamespace(name=name, state=SimpleNamespace(name=state))


class MediaTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.client = Mock()
        self.upload = Mock(side_effect=[media("frame-id"), media("video-id")])

    def prepare(self, cancelled=lambda: False):
        return prepared_media(
            self.upload,
            self.client,
            "fixture",
            cancelled=cancelled,
            cleaning=lambda: None,
        )

    def assert_deleted(self, *names):
        self.assertEqual(
            self.client.delete_file.call_args_list,
            [call(name=name, retry=None, timeout=5) for name in names],
        )

    async def test_files_survive_until_quiz_exits(self):
        self.upload.side_effect = [media("frame-id"), media("video-id", "PROCESSING")]
        self.client.get_file.return_value = media("video-id")
        cleaned_on = []
        self.client.delete_file.side_effect = lambda **kw: cleaned_on.append(
            get_ident()
        )
        async with self.prepare() as (frame, video):
            self.assertEqual(frame.name, "frame-id")
            self.assertEqual(video.state.name, "ACTIVE")
            self.client.delete_file.assert_not_called()
        self.assertNotIn(get_ident(), cleaned_on)
        self.client.get_file.assert_called_once_with(
            name="video-id", timeout=5, retry=None
        )
        self.assert_deleted("video-id", "frame-id")

    async def test_second_upload_failure_cleans_first_file(self):
        self.upload.side_effect = [media("frame-id"), RuntimeError("upload failed")]
        with self.assertRaisesRegex(RuntimeError, "upload failed"):
            async with self.prepare():
                self.fail("No quiz with incomplete media")
        self.assert_deleted("frame-id")

    async def test_unknown_or_failed_processing_never_starts_quiz(self):
        for state in ("FAILED", "STATE_UNSPECIFIED"):
            with self.subTest(state=state):
                self.client.reset_mock()
                self.upload.side_effect = [media("frame-id"), media("video-id", state)]
                with self.assertRaises(ValueError):
                    async with self.prepare():
                        self.fail("Unconfirmed file accepted")
                self.assert_deleted("video-id", "frame-id")

    async def test_timeout_prevents_next_upload(self):
        self.upload.side_effect = [media("frame-id", "PROCESSING")]
        with (
            patch("src.remote_media.PROCESSING_SECONDS", 0.02),
            self.assertRaises(TimeoutError),
        ):
            async with self.prepare():
                self.fail("Stuck file accepted")
        self.assertEqual(self.upload.call_count, 1)
        self.client.get_file.assert_not_called()
        self.assert_deleted("frame-id")

    async def test_cancel_before_upload_and_during_processing(self):
        with self.assertRaises(MediaCancelled):
            async with self.prepare(cancelled=lambda: True):
                self.fail("Cancelled quiz started")
        self.upload.assert_not_called()
        self.assert_deleted()
        self.upload.side_effect = [media("frame-id", "PROCESSING")]
        with self.assertRaises(MediaCancelled):
            async with self.prepare(cancelled=lambda: self.upload.called):
                self.fail("Cancelled quiz started")
        self.assertEqual(self.upload.call_count, 1)
        self.assert_deleted("frame-id")

    async def test_task_cancelled_during_upload_reclaims_late_response(self):
        started, finish = Event(), Event()

        def upload(_path):
            started.set()
            self.assertTrue(finish.wait(3))
            return media("frame-id", "PROCESSING")

        self.upload.side_effect = upload

        async def run():
            async with self.prepare():
                self.fail("Cancelled quiz started")

        task = asyncio.create_task(run())
        self.assertTrue(await asyncio.to_thread(started.wait, 3))
        task.cancel()
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_deleted("frame-id")

    async def test_cleanup_failure_preserves_success_and_hides_provider_details(self):
        self.client.delete_file.side_effect = [OSError("private video-id"), None]
        with self.assertLogs("src.remote_media", level="WARNING") as logs:
            async with self.prepare():
                pass
        self.assert_deleted("video-id", "frame-id")
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn("video-id", logs.output[0])
        self.assertIsNone(logs.records[0].exc_info)

    async def test_cleanup_failure_cannot_replace_original_quiz_error(self):
        self.client.delete_file.side_effect = RuntimeError("delete failed")
        with (
            self.assertLogs("src.remote_media", level="WARNING"),
            self.assertRaisesRegex(ValueError, "quiz failed"),
        ):
            async with self.prepare():
                raise ValueError("quiz failed")
        self.assert_deleted("video-id", "frame-id")
