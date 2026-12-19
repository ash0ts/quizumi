import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QMainWindow, QMessageBox, QVBoxLayout, QWidget
from rich.console import Console
from rich.logging import RichHandler

from .capture import WINDOW_MS, capture


class CustomVideoPlayer(QMainWindow):
    def __init__(self, video_path, jp_sub_path=None, en_sub_path=None, app=None):
        super().__init__()
        self.app = app
        self.setWindowTitle("Intelligent Japanese Learning Player")

        # Set up rich logging with a more appropriate level
        logging.basicConfig(
            level=logging.INFO,  # Changed from DEBUG to INFO
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True)],
        )
        self.log = logging.getLogger("video_player")
        self.console = Console()

        # Create a central widget and layout
        central_widget = QWidget(self)
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # Create a widget to hold the VLC player
        self.video_widget = QWidget(self)
        layout.addWidget(self.video_widget)

        # Create VLC instance with basic subtitle options
        subtitle_options = [
            "--freetype-rel-fontsize=20",  # Relative font size (16=normal, 20=larger)
            "--freetype-bold",  # Make subtitles bold
            "--no-sub-autodetect-file",
            "--sub-margin=25",  # Reduced margin to move subtitles closer to bottom
        ]

        try:
            import vlc

            self.instance = vlc.Instance(*subtitle_options)
        except (ImportError, OSError, NameError) as exc:
            raise RuntimeError("Install VLC to play local video.") from exc
        if self.instance is None:
            raise RuntimeError("VLC could not start. Check your VLC installation.")
        self.player = self.instance.media_player_new()
        self.media = self.instance.media_new(video_path)

        # Register both external subtitle sources separately. Repeated
        # :sub-file arguments can override one another on some VLC builds.
        for path in (jp_sub_path, en_sub_path):
            if (
                path
                and self.media.slaves_add(
                    vlc.MediaSlaveType.subtitle, 3, Path(path).resolve().as_uri()
                )
                != 0
            ):
                raise RuntimeError("VLC could not load a selected subtitle file.")

        self.player.set_media(self.media)

        # Set the window ID where VLC will render the video
        if sys.platform.startswith("darwin"):  # macOS
            self.player.set_nsobject(int(self.video_widget.winId()))
        elif sys.platform.startswith("linux"):  # Linux
            self.player.set_xwindow(self.video_widget.winId())
        elif sys.platform.startswith("win"):  # Windows
            self.player.set_hwnd(self.video_widget.winId())

        # Set fullscreen mode
        self.showFullScreen()

        # Initialize subtitle states
        self.japanese_sub_enabled = False
        self.english_sub_enabled = False

        # Store subtitle track IDs (will be set after media starts playing)
        self.jp_track_id = None
        self.en_track_id = None

        # Update control print statements with rich formatting
        self.console.print(
            "\n[bold cyan]Welcome to the Intelligent Japanese Learning Player![/]\n"
        )
        self.console.print("[yellow]Controls:[/]")
        self.console.print("  [green]p[/] - Play/pause video")
        self.console.print("  [green]j[/] - Toggle Japanese subtitles")
        self.console.print("  [green]e[/] - Toggle English subtitles")
        self.console.print("  [green]k[/] - Start quiz for current segment")
        self.console.print("  [green]←/→[/] - Seek backward/forward 5 seconds")
        self.console.print("  [green]q[/] - Quit player\n")

        # Store the original video path
        self.video_path = video_path

        # Add new variables for scrubbing
        self.scrub_timer = QTimer(self)
        self.scrub_timer.setSingleShot(True)
        self.scrub_timer.timeout.connect(self.handle_scrub_end)
        self.SCRUB_BUFFER_MS = 2000  # Wait 2 second after last scrub
        self.log.info(
            f"Initialized scrubbing buffer timer with {self.SCRUB_BUFFER_MS}ms delay"
        )

        self.jp_sub_path = jp_sub_path
        self.en_sub_path = en_sub_path

    def play(self):
        self.player.play()
        self.track_attempts = 0
        self.track_timer = QTimer(self)
        self.track_timer.timeout.connect(self.initialize_subtitle_tracks)
        self.track_timer.start(250)

    def pause(self):
        """Toggle play/pause state"""
        if self.player.is_playing():
            self.player.pause()
        else:
            self.player.play()

    def initialize_subtitle_tracks(self):
        """Initialize subtitle tracks after media starts playing"""

        self.track_attempts += 1
        tracks = self.player.video_get_spu_description() or []
        for track_id, name in tracks:
            if track_id < 0 or not name:
                continue
            label = (
                name.decode("utf-8", errors="replace")
                if isinstance(name, bytes)
                else name
            )
            if (
                self.jp_sub_path
                and Path(self.jp_sub_path).name.casefold() in label.casefold()
            ):
                self.jp_track_id = track_id
            elif (
                self.en_sub_path
                and Path(self.en_sub_path).name.casefold() in label.casefold()
            ):
                self.en_track_id = track_id

        if self.track_attempts == 1:
            self.player.video_set_spu(-1)
        if (
            self.jp_track_id is not None and self.en_track_id is not None
        ) or self.track_attempts >= 20:
            self.track_timer.stop()

    def toggle_subtitles(self, language):
        japanese = language == "ja"
        track = self.jp_track_id if japanese else self.en_track_id
        if track is None:
            self.log.warning("The requested subtitle track is unavailable")
            return
        selected = -1 if self.player.video_get_spu() == track else track
        if self.player.video_set_spu(selected) != 0:
            self.log.warning("VLC rejected the subtitle change")
            return
        self.japanese_sub_enabled = selected >= 0 and japanese
        self.english_sub_enabled = selected >= 0 and not japanese

    def start_quiz(self):
        was_playing = bool(self.player.is_playing())
        if was_playing:
            self.player.set_pause(1)
        position = self.player.get_time()
        if position <= 0:
            QMessageBox.warning(
                self, "Quiz unavailable", "Play part of the video first."
            )
            if was_playing:
                self.player.play()
            return
        seconds = min(position, WINDOW_MS) / 1000
        confirm = QMessageBox.question(
            self,
            "Start an online quiz?",
            f"Send the last {seconds:g} seconds of video and audio, a frame and both "
            "subtitle tracks to Gemini for a quiz with Weave tracing? "
            "Only continue with material you have permission to share.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            if was_playing:
                self.player.play()
            return
        if not all(os.environ.get(key) for key in ("GOOGLE_API_KEY", "WANDB_API_KEY")):
            QMessageBox.warning(
                self,
                "Quiz unavailable",
                "Online quiz credentials are missing. Nothing was uploaded.",
            )
            return
        sending = False
        try:
            with capture(
                self.video_path, self.jp_sub_path, self.en_sub_path, position
            ) as path:
                from .run_quiz_agent import run_quiz_agent

                sending = True
                asyncio.run(run_quiz_agent(str(path)))
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            RuntimeError,
            ImportError,
        ):
            message = (
                "Online quiz interrupted. The clip may have been sent."
                if sending
                else "Could not prepare the clip. Nothing was uploaded."
            )
            QMessageBox.warning(self, "Quiz unavailable", message)
        except Exception:  # noqa: BLE001 - isolate Qt from provider and parser exceptions
            QMessageBox.warning(
                self,
                "Quiz interrupted",
                "The clip may have been sent." if sending else "Nothing was uploaded.",
            )

    def handle_scrub_end(self):
        """Called when scrubbing ends after buffer time"""
        self.log.debug("Scrub buffer time elapsed, handling end of scrub")
        current_time = self.player.get_time()
        self.log.debug(f"Current video position: {current_time}ms")

        # Always keep video paused after scrubbing
        self.log.debug("Keeping video paused after scrub")
        self.player.set_pause(1)

    def keyPressEvent(self, event):
        """Handle keyboard input"""
        if event.key() == Qt.Key_P:
            self.pause()
        elif event.key() == Qt.Key_K:
            if not event.isAutoRepeat():
                self.start_quiz()
        elif event.key() in (Qt.Key_Left, Qt.Key_Right):
            # Store playing state and pause if playing
            if not self.scrub_timer.isActive() and self.player.is_playing():
                self.log.debug("Pausing video for scrubbing")
                self.player.pause()

            # Handle the seek
            current_time = self.player.get_time()
            direction = "backward" if event.key() == Qt.Key_Left else "forward"
            self.log.debug(f"Scrubbing {direction} from position {current_time}ms")

            if event.key() == Qt.Key_Left:
                new_time = max(0, current_time - 5000)
                self.player.set_time(new_time)
            else:  # Right key
                new_time = current_time + 5000
                self.player.set_time(new_time)

            self.log.debug(f"New position after scrub: {new_time}ms")

            # Reset the scrub timer
            if self.scrub_timer.isActive():
                self.log.debug("Resetting scrub buffer timer")
            else:
                self.log.debug("Starting scrub buffer timer")
            self.scrub_timer.start(self.SCRUB_BUFFER_MS)

        elif event.key() == Qt.Key_J:
            self.toggle_subtitles("ja")
        elif event.key() == Qt.Key_E:
            self.toggle_subtitles("en")
        elif event.key() == Qt.Key_Q:
            self.close()
            self.app.quit()

    def run(self):
        """Start the video player"""
        self.show()
        self.play()

    def closeEvent(self, event):
        self.scrub_timer.stop()
        if hasattr(self, "track_timer"):
            self.track_timer.stop()
        self.player.stop()
        super().closeEvent(event)
