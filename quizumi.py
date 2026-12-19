"""Launch the desktop player without initializing any online services."""

import sys

from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from src.video_player import CustomVideoPlayer


def choose_files():
    """Require a video and both subtitle tracks before opening the player."""
    paths = []
    for title, kind in [
        ("Choose your video", "Video (*.mp4 *.mkv *.mov *.webm)"),
        ("Choose Japanese subtitles", "Subtitles (*.srt *.ass)"),
        ("Choose English subtitles", "Subtitles (*.srt *.ass)"),
    ]:
        path, _ = QFileDialog.getOpenFileName(None, title, "", kind)
        if not path:
            return None
        paths.append(path)
    return paths


def main():
    """Run the Qt event loop after the local files are selected."""
    app = QApplication(sys.argv)
    paths = choose_files()
    if not paths:
        return
    try:
        player = CustomVideoPlayer(*paths, app=app)
    except RuntimeError as exc:
        QMessageBox.warning(None, "Playback unavailable", str(exc))
        return
    player.run()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
