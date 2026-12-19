"""Exercise the agent and Qt integration with synthetic responses and no providers."""

import importlib
import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from src.run_quiz_agent import run_quiz_agent


def response(**data):
    part = SimpleNamespace(text=json.dumps(data))
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]))
    return SimpleNamespace(candidates=[candidate])


class FakeFile:
    def __init__(self, media):
        self.name = media.name


class AgentTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.generate = AsyncMock()
        self.files = Mock()
        client = SimpleNamespace(get_default_file_client=lambda: self.files)
        self.provider = SimpleNamespace(
            types=SimpleNamespace(File=FakeFile),
            client=client,
            configure=Mock(),
            upload_file=Mock(),
            GenerativeModel=Mock(
                return_value=SimpleNamespace(generate_content_async=self.generate)
            ),
            GenerationConfig=Mock(),
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "google": SimpleNamespace(generativeai=self.provider),
                    "google.generativeai": self.provider,
                    "google.generativeai.client": client,
                    "weave": SimpleNamespace(Model=object, op=lambda f: f, init=Mock()),
                },
            )
        )
        self.api = importlib.import_module("src.quiz_agent")
        self.agent = self.api.QuizAgent("fixture")
        self.context = self.api.QuizContext("At the station", "えきで")

    async def test_difficulty_accepts_name_and_value_and_preserves_last_valid_level(
        self,
    ):
        self.generate.side_effect = [
            response(new_difficulty=value) for value in ("N4_BASIC", "N4-2", "unknown")
        ]
        self.assertEqual(
            await self.agent._modify_difficulty(), self.api.Difficulty.N4_BASIC
        )
        self.assertEqual(
            await self.agent._modify_difficulty(), self.api.Difficulty.N4_INTERMEDIATE
        )
        self.assertEqual(
            await self.agent._modify_difficulty(), self.api.Difficulty.N4_INTERMEDIATE
        )

    async def test_wrong_answer_records_review_and_next_prompt_uses_history(self):
        self.generate.side_effect = [
            response(action="ask_question"),
            response(question_type="GRAMMAR"),
            response(concepts=["PARTICLES", self.api.Concept.KANA.value]),
            response(question="Which particle marks the location?"),
            response(choices=["を", "で", "の", "が"], correct_answer="B"),
            response(is_correct=False, reasoning="Place of action"),
            response(concepts_to_review=["PARTICLES"]),
            response(action="conclude_session"),
            response(continue_quiz=False),
        ]
        session = self.agent.run_quiz_session(self.context)
        action, options, kind = await anext(session)
        self.assertEqual(action, "wait_for_answer")
        self.assertIs(kind, self.api.QuestionType.GRAMMAR)
        self.assertIs(options["correct_answer"], self.api.QuestionChoice.B)
        self.assertEqual(
            await session.asend("A"), ("show_feedback", False, "Place of action")
        )
        self.assertIn("Correct Answer: B: で", self.generate.call_args.args[0])
        self.assertEqual(await anext(session), ("conclude_session", None))
        history = self.agent._format_learning_history()
        self.assertIn(self.api.Concept.PARTICLES.value, history)
        self.assertIn(self.api.Concept.KANA.value, history)
        self.assertNotIn("Concept.", history)
        await session.aclose()

    async def test_invalid_concepts_fall_back_and_invalid_answers_are_rejected(self):
        valid = ["a", "b", "c", "d"]
        self.generate.side_effect = [
            response(concepts=["unknown"]),
            response(choices=valid, correct_answer="E"),
            response(choices=valid[:3], correct_answer="D"),
            response(choices=["a", "a ", "b", "c"], correct_answer="A"),
        ]
        kind = self.api.QuestionType.GRAMMAR
        concepts = await self.agent.determine_concepts(self.context, kind)
        self.assertIn(self.api.Concept.KANA, concepts)
        for _ in range(3):
            with self.assertRaises(ValueError):
                await self.agent.generate_question_options(
                    self.context, "Question", kind, concepts
                )

    async def test_cancel_preparation_or_first_question_releases_only_uploaded_files(
        self,
    ):
        async def quiz(_self, _context):
            yield "wait_for_answer", {}, "grammar"
            raise AssertionError("Cancelled question was graded")

        with (
            patch.dict(os.environ, {"GOOGLE_API_KEY": "fixture"}),
            patch.object(self.api.QuizAgent, "run_quiz_session", quiz),
            patch.object(self.api.QuizContext, "from_files", return_value=self.context),
            patch("src.run_quiz_agent.ask_question", return_value=None) as ask,
        ):
            QTimer.singleShot(0, lambda: self.app.activeModalWidget().cancel())
            await run_quiz_agent("fixture")
            self.provider.upload_file.assert_not_called()
            self.files.delete_file.assert_not_called()
            self.provider.upload_file.side_effect = [
                SimpleNamespace(name=name, state=SimpleNamespace(name="ACTIVE"))
                for name in ("frame-id", "video-id")
            ]
            await run_quiz_agent("fixture")
            ask.assert_called_once()
            self.assertEqual(
                self.files.delete_file.call_args_list,
                [
                    call(name="video-id", retry=None, timeout=5),
                    call(name="frame-id", retry=None, timeout=5),
                ],
            )
