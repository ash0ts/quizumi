"""Qt dialogs for the optional, user-approved quiz."""

import os

from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
)

from src.remote_media import MediaCancelled
from src.session import dispatch_quiz


class QuizDialog(QDialog):
    """Offer exactly one choice before a response can be submitted."""

    def __init__(self, question_data, question_type, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Quiz Question")
        self.setModal(True)
        self.setMinimumWidth(500)
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        type_label = QLabel(f"Question Type: {question_type}")
        type_label.setFont(QFont("Arial", 10, QFont.Bold))
        type_label.setStyleSheet("color: #666;")

        question_label = QLabel(question_data["question"])
        question_label.setTextFormat(Qt.PlainText)
        question_label.setFont(QFont("Arial", 12))
        question_label.setWordWrap(True)

        layout.addWidget(type_label)
        layout.addWidget(question_label)

        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("background-color: #ccc;")
        layout.addWidget(line)

        self.button_group = QButtonGroup()
        self.answers = []

        for i, choice in enumerate(question_data["choices"]):
            radio = QRadioButton(f"{chr(65 + i)}. {choice}")
            radio.setFont(QFont("Arial", 11))
            radio.setStyleSheet("""
                QRadioButton {
                    padding: 5px;
                }
                QRadioButton::indicator {
                    width: 13px;
                    height: 13px;
                }
                QRadioButton::indicator:unchecked {
                    border: 2px solid #999;
                    border-radius: 7px;
                    background-color: transparent;
                }
                QRadioButton::indicator:checked {
                    border: 2px solid #2196F3;
                    border-radius: 7px;
                    background-color: #2196F3;
                }
            """)
            self.answers.append(chr(65 + i))
            self.button_group.addButton(radio, i)
            layout.addWidget(radio)

        submit_btn = QPushButton("Submit")
        submit_btn.setFont(QFont("Arial", 11, QFont.Bold))
        submit_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
        """)
        submit_btn.setEnabled(False)
        self.button_group.buttonClicked.connect(lambda _: submit_btn.setEnabled(True))
        submit_btn.clicked.connect(self.accept)
        layout.addWidget(submit_btn)

        self.setLayout(layout)

    def get_answer(self):
        """Return the selected letter or None before the first selection."""
        selected_id = self.button_group.checkedId()
        return self.answers[selected_id] if selected_id >= 0 else None


def create_styled_dialog(title):
    """Share the same modal layout between feedback and final scores."""
    dialog = QDialog()
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(400)
    dialog.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)

    layout = QVBoxLayout()
    layout.setContentsMargins(20, 20, 20, 20)
    layout.setSpacing(15)
    return dialog, layout


def ask_question(question_data, question_type):
    """Return None on dismissal to cancel this quiz."""
    dialog = QuizDialog(question_data, question_type)
    if dialog.exec_() != QDialog.Accepted:
        return None
    return dialog.get_answer() or ""


def show_feedback(is_correct, feedback):
    """Render the original answer explanation as plain text."""
    feedback_dialog, layout = create_styled_dialog("Quiz Feedback")

    result_label = QLabel("✓ Correct!" if is_correct else "✗ Incorrect!")
    result_label.setFont(QFont("Arial", 14, QFont.Bold))
    result_label.setStyleSheet(f"color: {'#4CAF50' if is_correct else '#F44336'};")

    feedback_label = QLabel(f"Feedback: {feedback}")
    feedback_label.setTextFormat(Qt.PlainText)
    feedback_label.setFont(QFont("Arial", 11))
    feedback_label.setWordWrap(True)

    ok_btn = QPushButton("OK")
    ok_btn.setFont(QFont("Arial", 11))
    ok_btn.setStyleSheet("""
        QPushButton {
            background-color: #2196F3;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
        }
        QPushButton:hover {
            background-color: #1976D2;
        }
    """)
    ok_btn.clicked.connect(feedback_dialog.accept)

    layout.addWidget(result_label)
    layout.addWidget(feedback_label)
    layout.addWidget(ok_btn)
    feedback_dialog.setLayout(layout)
    feedback_dialog.exec_()


async def run_quiz_agent(directory):
    """Import the optional model client only after the user approves the quiz."""
    from src.quiz_agent import online_quiz  # pylint: disable=import-outside-toplevel

    progress = QtWidgets.QProgressDialog(
        "Preparing quiz media. Cancelling cannot undo an upload.", "Cancel", 0, 0
    )
    progress.setWindowModality(Qt.ApplicationModal)
    progress.show()

    def cancelled():
        # asyncio.run owns this thread until the next modal quiz dialog.
        QtWidgets.QApplication.processEvents()
        return progress.wasCanceled()

    def cleaning():
        if progress.labelText() != "Finishing media cleanup…":
            progress.setCancelButton(None)
            progress.setLabelText("Finishing media cleanup…")
            progress.show()
        QtWidgets.QApplication.processEvents()

    try:
        async with online_quiz(
            directory,
            os.getenv("GOOGLE_API_KEY"),
            cancelled=cancelled,
            cleaning=cleaning,
        ) as (quiz_agent, quiz_session):
            progress.close()
            if not await dispatch_quiz(quiz_session, ask_question, show_feedback):
                return
    except MediaCancelled:
        return
    finally:
        progress.close()

    score_dialog, layout = create_styled_dialog("Quiz Complete")
    score_label = QLabel(
        f"Final Score: {quiz_agent.current_score}/{quiz_agent.questions_asked}"
    )
    score_label.setFont(QFont("Arial", 14, QFont.Bold))

    ok_btn = QPushButton("OK")
    ok_btn.setFont(QFont("Arial", 11))
    ok_btn.setStyleSheet("""
        QPushButton {
            background-color: #2196F3;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
        }
        QPushButton:hover {
            background-color: #1976D2;
        }
    """)
    ok_btn.clicked.connect(score_dialog.accept)

    layout.addWidget(score_label)
    layout.addWidget(ok_btn)
    score_dialog.setLayout(layout)
    score_dialog.exec_()
