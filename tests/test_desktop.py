import os
import sys
import unittest
from unittest.mock import Mock, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication, QFileDialog, QLabel, QMessageBox, QPushButton

from quizumi import choose_files
from src.run_quiz_agent import ask_question, show_feedback
from src.session import dispatch_quiz
from src.video_player import CustomVideoPlayer


class DesktopTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_file_picker_cancels_before_player_construction(self):
        with patch.object(
            QFileDialog, "getOpenFileName", side_effect=[("sample.mp4", ""), ("", "")]
        ):
            self.assertIsNone(choose_files())

    def test_cancel_restores_playback_before_capture(self):
        player = Mock()
        player.player.get_time.return_value = 17500
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.No),
            patch("src.video_player.capture") as clip,
        ):
            CustomVideoPlayer.start_quiz(player)
            clip.assert_not_called()
            player.player.set_pause.assert_called_once_with(1)
            player.player.play.assert_called_once()

    def test_capture_error_cannot_start_remote_quiz(self):
        player = Mock()
        player.player.get_time.return_value = 17500
        with (
            patch.object(QMessageBox, "question", return_value=QMessageBox.Yes),
            patch.dict(
                os.environ,
                {"GOOGLE_API_KEY": "fixture", "WANDB_API_KEY": "fixture"},
                clear=True,
            ),
            patch("src.video_player.capture", side_effect=ValueError()),
            patch.object(QMessageBox, "warning") as warning,
            patch("src.run_quiz_agent.run_quiz_agent") as run,
        ):
            CustomVideoPlayer.start_quiz(player)
            run.assert_not_called()
            self.assertIn("Nothing was uploaded", warning.call_args.args[-1])

    async def test_real_qt_dialog_submit_feedback_and_cancel(self):
        observed = []

        async def quiz():
            data = {"question": "Choose a particle", "choices": ["を", "で"]}
            answer = yield "wait_for_answer", data, "grammar"
            observed.append(answer)
            yield "show_feedback", answer == "B", "Place of action"
            yield "wait_for_answer", data, "grammar"
            observed.append("unexpected grade")

        def answer():
            dialog = self.app.activeModalWidget()
            submit = dialog.findChild(QPushButton)
            observed.append(submit.isEnabled())
            dialog.button_group.button(1).click()
            observed.append(submit.isEnabled())
            QTimer.singleShot(0, feedback)
            submit.click()

        def feedback():
            dialog = self.app.activeModalWidget()
            observed.extend(label.text() for label in dialog.findChildren(QLabel))
            QTimer.singleShot(0, cancel)
            dialog.accept()

        def cancel():
            self.app.activeModalWidget().reject()

        QTimer.singleShot(0, answer)
        self.assertFalse(await dispatch_quiz(quiz(), ask_question, show_feedback))
        self.assertEqual(
            observed, [False, True, "B", "✓ Correct!", "Feedback: Place of action"]
        )
        self.assertNotIn("weave", sys.modules)
        self.assertNotIn("google.generativeai", sys.modules)

    def test_subtitles_follow_actual_track_ids_and_ignore_late_metadata(self):
        window = Mock(
            jp_sub_path="owned/japanese.srt",
            en_sub_path="owned/english.ass",
            track_attempts=0,
            jp_track_id=None,
            en_track_id=None,
        )
        window.player.video_get_spu_description.side_effect = [
            [(-1, b"Disable"), (7, None)],
            [(31, b"japanese.srt"), (13, b"english.ass")],
        ]
        CustomVideoPlayer.initialize_subtitle_tracks(window)
        window.track_timer.stop.assert_not_called()
        CustomVideoPlayer.initialize_subtitle_tracks(window)
        window.track_timer.stop.assert_called_once()
        window.player.video_get_spu.side_effect = [-1, 31, 13]
        window.player.video_set_spu.return_value = 0
        for language, expected in [("ja", 31), ("en", 13), ("en", -1)]:
            CustomVideoPlayer.toggle_subtitles(window, language)
            window.player.video_set_spu.assert_called_with(expected)
            self.assertEqual(window.japanese_sub_enabled, expected == 31)
            self.assertEqual(window.english_sub_enabled, expected == 13)
