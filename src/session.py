"""Drive interactive quiz turns independently of Qt and the provider."""

from contextlib import aclosing


async def dispatch_quiz(session, ask, feedback, max_steps=6):
    """Drive an async quiz. None cancels and blank input reopens the same question."""
    steps = 0
    async with aclosing(session):
        try:
            event = await anext(session)
            while True:
                action, *payload = event
                if action == "wait_for_answer":
                    answer = ask(*payload)
                    if answer is None:
                        return False
                    if not answer.strip():
                        continue
                    # asend returns an event. Advancing again here would skip feedback.
                    event = await session.asend(answer)
                    continue
                if action == "show_feedback":
                    feedback(*payload)
                elif action == "conclude_session":
                    return True
                # Bound model decisions, including difficulty/goal changes.
                steps += 1
                if steps >= max_steps:
                    return True
                event = await anext(session)
        except StopAsyncIteration:
            return True
