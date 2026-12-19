import unittest

from src.session import dispatch_quiz


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def run_session(self, answers):
        events = []
        choices = iter(answers)

        async def fake_session():
            try:
                for n in range(2):
                    answer = yield "wait_for_answer", n, "grammar"
                    events.append(("graded", answer))
                    yield "show_feedback", answer == "B", "explanation"
                yield "conclude_session", None
            finally:
                events.append("closed")

        def ask(number, kind):
            events.append(("question", number))
            return next(choices)

        def feedback(correct, explanation):
            events.append(("feedback", correct))

        completed = await dispatch_quiz(fake_session(), ask, feedback)
        return completed, events

    async def test_each_answer_shows_feedback_before_advancing(self):
        completed, events = await self.run_session(["B", "A"])
        self.assertTrue(completed)
        self.assertEqual(
            events,
            [
                ("question", 0),
                ("graded", "B"),
                ("feedback", True),
                ("question", 1),
                ("graded", "A"),
                ("feedback", False),
                "closed",
            ],
        )

    async def test_cancel_never_grades(self):
        completed, events = await self.run_session([None])
        self.assertFalse(completed)
        self.assertEqual(events, [("question", 0), "closed"])

    async def test_blank_repeats_without_grading(self):
        _, events = await self.run_session([" ", "B", None])
        self.assertEqual(
            events,
            [
                ("question", 0),
                ("question", 0),
                ("graded", "B"),
                ("feedback", True),
                ("question", 1),
                "closed",
            ],
        )

    async def test_adjustment_loop_is_bounded(self):
        steps = []

        async def adjust():
            while True:
                steps.append(1)
                yield "adjust_goal", "grammar"

        await dispatch_quiz(adjust(), None, None, max_steps=3)
        self.assertEqual(len(steps), 3)
