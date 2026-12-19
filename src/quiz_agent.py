"""On-demand quiz generation, original answer keys and in-memory review history."""

import asyncio
import enum
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import weave  # type: ignore[import-untyped]
from google import generativeai as genai  # type: ignore[import-untyped]
from typing_extensions import TypedDict

from src.captions import subtitles
from src.remote_media import prepared_media


@dataclass
class QuizContext:
    """Represents the current quiz state and available media"""

    en_text: str
    jp_text: str
    frame: genai.types.File | None = None
    video: genai.types.File | None = None

    def content(self, template: str, **values):
        """Build a text prompt with exactly the media attached to this quiz."""
        media: dict[str, genai.types.File] = {}
        if self.frame:
            media["Static Frame"] = self.frame
        if self.video:
            media["Video Segment"] = self.video
        text = template.format(
            en_text=self.en_text,
            jp_text=self.jp_text,
            media_types=", ".join(media) or "Text Only",
            **values,
        )
        return [text, *media.values()]

    @classmethod
    def from_files(
        cls,
        jp_path: str,
        en_path: str,
        frame: genai.types.File | None = None,
        video: genai.types.File | None = None,
    ) -> "QuizContext":
        """Create QuizContext from file paths, supporting both .txt and .srt formats"""
        jp_text = cls._load_text_file(jp_path)
        en_text = cls._load_text_file(en_path)
        return cls(en_text=en_text, jp_text=jp_text, frame=frame, video=video)

    @staticmethod
    def _load_text_file(file_path: str) -> str:
        """Load text from either .txt or .srt files"""
        if file_path.lower().endswith(".srt"):
            return QuizContext._parse_srt_file(file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            return f.read().strip()

    @staticmethod
    def _parse_srt_file(srt_path: str) -> str:
        def stamp(ms):
            seconds, millis = divmod(ms, 1000)
            minutes, seconds = divmod(seconds, 60)
            hours, minutes = divmod(minutes, 60)
            return f"{hours:02}:{minutes:02}:{seconds:02},{millis:03}"

        return " ".join(
            f"[{stamp(start)} --> {stamp(stop)}] {' '.join(text.splitlines())}"
            for start, stop, text in subtitles(Path(srt_path))
        )


# Define enums for structured choices
class ModelLabel(enum.StrEnum):
    """The prompts show enum names while the provider schema emits their values."""

    @classmethod
    def _missing_(cls, value):
        return cls.__members__.get(value) if isinstance(value, str) else None


class QuestionType(ModelLabel):
    """Supported quiz formats grouped by language skill."""

    # Reading (文字・語彙・文法)
    KANJI_READING = "KANJI_READING"  # Kanji reading questions
    VOCABULARY = "VOCABULARY"  # Vocabulary usage and meaning
    GRAMMAR = "GRAMMAR"  # Grammar structure and usage

    # Listening (聴解)
    LISTENING_COMPREHENSION = (
        "LISTENING_COMPREHENSION"  # General listening comprehension
    )
    LISTENING_SUMMARY = "LISTENING_SUMMARY"  # Summary of longer passages
    LISTENING_CONTEXT = "LISTENING_CONTEXT"  # Understanding situational context

    # Reading Comprehension (読解)
    READING_SHORT = "READING_SHORT"  # Short passage comprehension
    READING_MEDIUM = "READING_MEDIUM"  # Medium passage comprehension
    READING_LONG = "READING_LONG"  # Long passage comprehension

    # Language Knowledge (言語知識)
    WORD_USAGE = "WORD_USAGE"  # Proper word usage in context
    GRAMMAR_PATTERN = "GRAMMAR_PATTERN"  # Specific grammar pattern usage
    TEXT_COMPLETION = "TEXT_COMPLETION"  # Fill in the blank questions

    # Integrated Skills (統合問題)
    INTEGRATED_COMPREHENSION = "INTEGRATED_COMPREHENSION"  # Combined reading/listening
    INTEGRATED_EXPRESSION = (
        "INTEGRATED_EXPRESSION"  # Information integration/expression
    )


class Difficulty(ModelLabel):
    """Prompt hints within each JLPT band, with no proficiency certification."""

    # N5 (Beginner)
    N5_BASIC = "N5-1"  # Complete beginner
    N5_INTERMEDIATE = "N5-2"  # Early beginner
    N5_ADVANCED = "N5-3"  # Confident beginner

    # N4 (Upper Beginner)
    N4_BASIC = "N4-1"  # Early upper beginner
    N4_INTERMEDIATE = "N4-2"  # Developing upper beginner
    N4_ADVANCED = "N4-3"  # Confident upper beginner

    # N3 (Intermediate)
    N3_BASIC = "N3-1"  # Early intermediate
    N3_INTERMEDIATE = "N3-2"  # Developing intermediate
    N3_ADVANCED = "N3-3"  # Confident intermediate

    # N2 (Upper Intermediate)
    N2_BASIC = "N2-1"  # Early upper intermediate
    N2_INTERMEDIATE = "N2-2"  # Developing upper intermediate
    N2_ADVANCED = "N2-3"  # Confident upper intermediate

    # N1 (Advanced)
    N1_BASIC = "N1-1"  # Early advanced
    N1_INTERMEDIATE = "N1-2"  # Developing advanced
    N1_ADVANCED = "N1-3"  # Confident advanced/Native-like


class Concept(ModelLabel):
    """Closed vocabulary for review topics."""

    # Core Language Elements
    KANA = "Hiragana and Katakana Usage"
    BASIC_KANJI = "Basic Kanji (JLPT N5-N4)"
    ADVANCED_KANJI = "Advanced Kanji (JLPT N3-N1)"

    # Grammar
    PARTICLES = "Particle Usage (Basic and Advanced)"
    VERB_CONJUGATION = "Verb Conjugation Patterns"
    ADJECTIVES = "Adjective Usage and Conjugation"
    TE_FORM = "て Form and Related Patterns"
    CONDITIONALS = "Conditional Forms (と、ば、たら、なら)"

    # Communication
    POLITE_SPEECH = "Polite Language (です・ます)"
    CASUAL_SPEECH = "Casual Language Patterns"
    HONORIFICS = "Honorific and Humble Language"
    GIVING_RECEIVING = "Giving and Receiving Expressions"

    # Vocabulary
    ESSENTIAL_VOCAB = "Core Vocabulary Usage"
    NUMBERS_TIME = "Numbers and Time Expressions"
    IDIOMATIC = "Idiomatic and Cultural Expressions"

    # Comprehension
    READING = "Reading Comprehension"
    LISTENING = "Listening Comprehension"
    CONTEXT = "Contextual Understanding"

    # Study Skills
    KANJI_STUDY = "Kanji Learning Strategies"
    ERROR_ANALYSIS = "Error Recognition and Correction"


# Define TypedDict classes for structured responses
class QuestionTypeResponse(TypedDict):
    """One proposed exercise format and its rationale."""

    question_type: QuestionType
    reasoning: str


class QuestionChoice(ModelLabel):
    """The letters correspond to the visible order of the four options."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"


class QuestionData(TypedDict):
    """Question text before the answer choices are generated."""

    question: str


class QuestionOptions(TypedDict):
    """Immutable grading inputs for a single displayed question."""

    choices: list[str]
    correct_answer: QuestionChoice
    explanation: str


@dataclass
class QuizMemory:
    """Represents a single question-answer interaction"""

    question_type: QuestionType
    question_data: QuestionData
    question_options: QuestionOptions
    user_answer: str
    is_correct: bool
    feedback: str
    concepts_covered: list[Concept]

    @property
    def concepts_to_review(self):
        """Only failed questions contribute topics to review."""
        return [] if self.is_correct else self.concepts_covered


class AgentAction(ModelLabel):
    """Available actions for the quiz agent"""

    ASK_QUESTION = "ask_question"
    ADJUST_DIFFICULTY = "adjust_difficulty"
    ADJUST_GOAL = "adjust_goal"
    CONCLUDE_SESSION = "conclude_session"


class ActionResponse(TypedDict):
    """Structured response for action decisions"""

    action: AgentAction
    reasoning: str


class ConceptSelectionResponse(TypedDict):
    """Response type for concept selection"""

    concepts: list[Concept]
    reasoning: str


class GoalAdjustmentResponse(TypedDict):
    """Response type for goal adjustment"""

    new_goal: str
    reasoning: str


class DifficultyAdjustmentResponse(TypedDict):
    """Response type for difficulty adjustment"""

    new_difficulty: Difficulty
    reasoning: str


class QuizAgent(weave.Model):
    """Generate exercises and retain the answer key for local scoring."""

    model: genai.GenerativeModel
    current_score: int = 0
    questions_asked: int = 0
    memory: list[QuizMemory]
    current_goal: str = "Assess initial student level"
    current_difficulty: Difficulty = Difficulty.N5_BASIC

    def __init__(
        self, api_key: str, initial_difficulty: Difficulty = Difficulty.N5_BASIC
    ):
        genai.configure(api_key=api_key)
        # Weave derives constructor parameters from these Pydantic fields at runtime.
        super().__init__(  # type: ignore[call-arg]
            model=genai.GenerativeModel(os.environ["QUIZUMI_MODEL"].strip()),
            memory=[],
            current_difficulty=initial_difficulty,
        )

    async def _generate(self, content, schema):
        """One bounded structured response for each model decision."""
        async with asyncio.timeout(45):
            response = await self.model.generate_content_async(
                content,
                generation_config=genai.GenerationConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    max_output_tokens=2048,
                ),
                request_options={"timeout": 40, "retry": None},
            )
        raw = response.candidates[0].content.parts[0].text
        if len(raw) > 16_384:
            raise ValueError("Quiz response exceeds the text limit.")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise TypeError("Quiz response must be an object.")
        return data

    @weave.op
    async def determine_question_type(self, context: QuizContext) -> QuestionType:
        """Determines best question type based on available media and learning history"""
        prompt = """Choose a Japanese question type for this context and learner.

Context:
- English Text: {en_text}
- Japanese Text: {jp_text}
- Available Media: {media_types}
- Current Difficulty: {difficulty}
- Current Learning Goal: {goal}

Available Question Types:
{question_types}

Learning History:
{learning_history}

Analyze the following aspects:
1. Previous question types and performance
2. Concepts that need reinforcement
3. Linguistic complexity of the Japanese text
4. Available visual/audio cues
5. Alignment with current difficulty level and learning goal

Select the most appropriate question type and relevant concepts to test.

Return a JSON response:
{{
    "question_type": "QUESTION_TYPE_ENUM",
    "reasoning": "Explain the fit to the current difficulty and goal."
}}"""

        # Format question types as a list
        question_types_text = "\n".join(
            [f"- {qt.name}: {qt.value}" for qt in QuestionType]
        )

        # Format learning history
        history_text = self._format_learning_history()

        content = context.content(
            prompt,
            difficulty=self.current_difficulty.value,
            goal=self.current_goal,
            learning_history=history_text,
            question_types=question_types_text,
        )

        response_data: QuestionTypeResponse = await self._generate(
            content,
            QuestionTypeResponse,
        )
        return QuestionType(response_data["question_type"])

    def _format_learning_history(self) -> str:
        """Formats the learning history for prompt inclusion"""
        if not self.memory:
            return "No previous questions asked."

        history = []
        for i, mem in enumerate(self.memory[-5:], 1):
            history.append(f"""Question {i}:
- Type: {mem.question_type}
- Question: {mem.question_data["question"]}
- Question Options: {mem.question_options["choices"]}
- Correct Answer: {mem.question_options["correct_answer"]}
- Student Answer: {mem.user_answer}
- Student Correct: {mem.is_correct}
- Concepts Covered: {", ".join(mem.concepts_covered)}
- Concepts Needing Review: {", ".join(mem.concepts_to_review)}
- Feedback: {mem.feedback[:100]}...""")  # Truncate feedback for brevity

        return "\n\n".join(history)

    @weave.op
    async def determine_concepts(
        self, context: QuizContext, question_type: QuestionType
    ) -> list[Concept]:
        """Determines appropriate concepts to test based on question type and learning history"""
        prompt = """Choose topics for this Japanese question type and learner.

Context:
- English Text: {en_text}
- Japanese Text: {jp_text}
- Question Type: {question_type}
- Available Media: {media_types}
- Current Difficulty: {difficulty}
- Current Learning Goal: {goal}

Learning History:
{learning_history}

Available Concepts:
{concepts}

Consider:
1. Previous concept performance
2. Concepts that align with the question type
3. Natural concept progression at current difficulty level
4. Available context and media
5. Alignment with current learning goal

Return a JSON response with 2-3 related concepts:
{{
    "concepts": ["CONCEPT_ENUM1", "CONCEPT_ENUM2", "CONCEPT_ENUM3"],
    "reasoning": "Explain the fit to the current difficulty and goal."
}}"""

        # Format concepts as a list
        concepts_text = "\n".join([f"- {c.name}: {c.value}" for c in Concept])

        content = context.content(
            prompt,
            question_type=question_type,
            difficulty=self.current_difficulty.value,
            goal=self.current_goal,
            learning_history=self._format_learning_history(),
            concepts=concepts_text,
        )

        response_data: ConceptSelectionResponse = await self._generate(
            content,
            ConceptSelectionResponse,
        )

        # Default to basic concepts if none provided or invalid
        default_concepts = [Concept.KANA, Concept.ESSENTIAL_VOCAB, Concept.PARTICLES]
        try:
            return [Concept(c) for c in response_data["concepts"]] or default_concepts
        except (KeyError, TypeError, ValueError):
            return default_concepts

    @weave.op
    async def generate_question(
        self, context: QuizContext, question_type: QuestionType, concepts: list[Concept]
    ) -> QuestionData:
        """Generates question using all available media and learning history"""
        prompt = """Write one short Japanese question using this context and history.

Learning Context:
- English: {en_text}
- Japanese: {jp_text}
- Question Focus: {q_type}
- Target Concepts: {concepts}
- Current Difficulty: {difficulty}
- Available Media: {media_types}

Previous Learning History:
{learning_history}

Requirements:
1. Question should directly test the specified concepts: {concepts}
2. Question type should be: {q_type}
3. Question difficulty should match: {difficulty}
4. Choices must be plausible but clearly distinguishable

Return a JSON response:
{{
    "question": "Clear, short, focused question text that matches the specified difficulty level",
}}"""
        # Format learning history
        history_text = self._format_learning_history()

        content = context.content(
            prompt,
            q_type=question_type,
            concepts=", ".join(concepts),
            difficulty=self.current_difficulty.value,
            learning_history=history_text,
        )

        response_data: QuestionData = await self._generate(
            content,
            QuestionData,
        )
        question = response_data.get("question")
        if (
            not isinstance(question, str)
            or not question.strip()
            or len(question) > 1000
        ):
            raise ValueError("Expected a short question.")
        return response_data

    def evaluate_answer(
        self,
        user_answer: str,
        question_data: QuestionData,
        question_options: QuestionOptions,
        question_type: QuestionType,
        concepts: list[Concept],
    ) -> tuple[bool, str]:
        """Score the displayed options against the original key, once, on this device."""
        selected = QuestionChoice(user_answer)
        key = question_options["correct_answer"]
        correct = selected == key
        answer = question_options["choices"][list(QuestionChoice).index(key)]
        feedback = f"{key.value} · {answer}. {question_options['explanation']}"
        self.questions_asked += 1
        self.current_score += int(correct)
        self.memory.append(
            QuizMemory(
                question_type=question_type,
                question_data=question_data,
                question_options=question_options,
                user_answer=user_answer,
                is_correct=correct,
                feedback=feedback,
                concepts_covered=concepts,
            )
        )
        return correct, feedback

    # Keep asend()/aclose() on the native generator. Individual agent operations remain traced.
    async def run_quiz_session(self, context: QuizContext):
        """Main agent loop - observe, think, act"""
        while True:
            # THINK - Determine next action
            next_action = await self._decide_next_action()

            # ACT - Execute chosen action
            if next_action == AgentAction.ASK_QUESTION:
                # First determine question type
                question_type = await self.determine_question_type(context)
                # Then determine appropriate concepts
                concepts = await self.determine_concepts(context, question_type)
                # Generate base question
                question_data = await self.generate_question(
                    context, question_type, concepts
                )
                # Generate options and correct answer
                question_options = await self.generate_question_options(
                    context, question_data["question"], question_type, concepts
                )

                # Combine question data with options
                full_question = {**question_data, **question_options}

                # Yield control to caller for user input
                user_answer = yield ("wait_for_answer", full_question, question_type)

                # Process user's answer
                is_correct, feedback = self.evaluate_answer(
                    user_answer,
                    question_data,
                    question_options,
                    question_type,
                    concepts,
                )
                yield ("show_feedback", is_correct, feedback)

            elif next_action == AgentAction.ADJUST_DIFFICULTY:
                new_difficulty = await self._modify_difficulty()
                yield ("adjust_difficulty", new_difficulty)

            elif next_action == AgentAction.ADJUST_GOAL:
                new_goal = await self._adjust_goal()
                yield ("adjust_goal", new_goal)

            elif next_action == AgentAction.CONCLUDE_SESSION:
                yield ("conclude_session", None)
                return

    @weave.op
    async def _decide_next_action(self) -> AgentAction:
        """Agent decides what action to take next using structured output"""
        prompt = """As a Japanese language tutor, decide the next best action.

Current Status:
- Learning Goal: {goal}
- Difficulty Level: {difficulty}
- Questions Asked: {questions}
- Current Score: {score}
- Success Rate: {success_rate}%

Student History:
{history}

Available Actions:
- ASK_QUESTION: Generate and ask a new question
- ADJUST_DIFFICULTY: Modify the current difficulty level
- ADJUST_GOAL: Update the learning goal based on performance
- CONCLUDE_SESSION: End the current learning session

Think through:
1. Current progress toward learning goal
2. Performance at current difficulty level
3. Need for goal or difficulty adjustment
4. Overall engagement and progress
5. Best action to optimize learning

Return a JSON response:
{{
    "action": "ASK_QUESTION|ADJUST_DIFFICULTY|ADJUST_GOAL|CONCLUDE_SESSION",
    "reasoning": "Detailed explanation of why this action was chosen"
}}"""

        # Calculate success rate
        if self.questions_asked > 0:
            success_rate = (self.current_score / self.questions_asked) * 100
        else:
            success_rate = 0

        result: ActionResponse = await self._generate(
            prompt.format(
                goal=self.current_goal,
                difficulty=self.current_difficulty.value,
                questions=self.questions_asked,
                score=self.current_score,
                success_rate=round(success_rate, 1),
                history=self._format_learning_history(),
            ),
            ActionResponse,
        )
        return AgentAction(result["action"])

    @weave.op
    async def _modify_difficulty(self) -> Difficulty:
        """Adjust difficulty based on performance and learning progression using LLM analysis"""
        prompt = """Choose a difficulty level using recent performance.

Current Status:
- Current Difficulty: {difficulty}
- Questions Asked: {total_questions}
- Overall Success Rate: {overall_rate}%
- Recent Performance: {recent_performance}
- Learning Goal: {goal}

Recent Learning History:
{history}

Available Difficulty Levels:
{difficulty_levels}

Consider:
1. Recent performance trend
2. Consistency at current level
3. Error patterns and types
4. Readiness for advancement
5. Appropriate challenge level
6. Minimum questions needed for assessment

You must choose a difficulty level different from the current one.

Return a JSON response:
{{
    "new_difficulty": "DIFFICULTY_ENUM",
    "reasoning": "Detailed explanation of why this difficulty level is appropriate"
}}"""

        recent = self.memory[-5:]
        total_recent = len(recent)
        recent_correct = sum(item.is_correct for item in recent)

        recent_rate = (recent_correct / total_recent) if total_recent > 0 else 0
        overall_rate = (
            (self.current_score / self.questions_asked)
            if self.questions_asked > 0
            else 0
        )

        # Format difficulty levels as a list with descriptions
        difficulty_levels = "\n".join([f"- {d.name}: {d.value}" for d in Difficulty])

        result: DifficultyAdjustmentResponse = await self._generate(
            prompt.format(
                difficulty=self.current_difficulty.value,
                total_questions=self.questions_asked,
                overall_rate=round(overall_rate * 100, 1),
                recent_performance=(
                    f"{recent_correct}/{total_recent} recent questions correct "
                    f"({recent_rate:.1%})"
                ),
                goal=self.current_goal,
                history=self._format_learning_history(),
                difficulty_levels=difficulty_levels,
            ),
            DifficultyAdjustmentResponse,
        )

        # Update the agent's current difficulty
        try:
            new_difficulty = Difficulty(result["new_difficulty"])
        except (KeyError, ValueError):
            return self.current_difficulty
        self.current_difficulty = new_difficulty
        return new_difficulty

    @weave.op
    async def _adjust_goal(self) -> str:
        """Determine and set a new learning goal based on performance analysis"""
        prompt = """Choose a goal using recent progress.

Current Status:
- Current Goal: {current_goal}
- Difficulty Level: {difficulty}
- Questions Asked: {total_questions}
- Current Score: {score}
- Success Rate: {success_rate}%

Recent Performance History:
{history}

Consider:
1. Overall performance trend
2. Consistency at current difficulty level
3. Areas of strength and weakness
4. Learning progression
5. Appropriate challenge level

Return a JSON response:
{{
    "new_goal": "Clear learning goal from the available types",
    "reasoning": "Detailed explanation of why this goal is appropriate given the current context"
}}"""

        # Calculate success rate
        if self.questions_asked > 0:
            success_rate = (self.current_score / self.questions_asked) * 100
        else:
            success_rate = 0

        result: GoalAdjustmentResponse = await self._generate(
            prompt.format(
                current_goal=self.current_goal,
                difficulty=self.current_difficulty.value,
                total_questions=self.questions_asked,
                score=self.current_score,
                success_rate=round(success_rate, 1),
                history=self._format_learning_history(),
            ),
            GoalAdjustmentResponse,
        )

        # Update the agent's goal
        object.__setattr__(self, "current_goal", result["new_goal"])
        return result["new_goal"]

    @weave.op
    async def generate_question_options(
        self,
        context: QuizContext,
        question: str,
        question_type: QuestionType,
        concepts: list[Concept],
    ) -> QuestionOptions:
        """Generates multiple choice options and correct answer for a given question"""
        prompt = """Generate multiple choice options for the following Japanese language question.

Question: {question}
Question Type: {q_type}
Target Concepts: {concepts}
Context:
- English: {en_text}
- Japanese: {jp_text}
- Available Media: {media_types}

Requirements:
1. Generate 4 distinct choices (A, B, C, D)
2. One choice must be clearly correct
3. Other choices should be plausible but clearly incorrect
4. Include brief explanation of why the correct answer is right

Return a JSON response:
{{
    "choices": ["Choice A text", "Choice B text", "Choice C text", "Choice D text"],
    "correct_answer": "A|B|C|D",
    "explanation": "Clear explanation of why the correct answer is right and common misconceptions"
}}"""

        content = context.content(
            prompt,
            question=question,
            q_type=question_type,
            concepts=", ".join(concepts),
        )

        question_options: QuestionOptions = await self._generate(
            content,
            QuestionOptions,
        )
        choices = question_options["choices"]
        if (
            not isinstance(choices, list)
            or len(choices) != len(QuestionChoice)
            or any(
                not isinstance(choice, str) or not choice.strip() or len(choice) > 500
                for choice in choices
            )
            or len({choice.strip() for choice in choices}) != len(QuestionChoice)
        ):
            raise ValueError("Expected four distinct answer choices.")
        question_options["correct_answer"] = QuestionChoice(
            question_options["correct_answer"]
        )
        explanation = question_options.get("explanation")
        if (
            not isinstance(explanation, str)
            or not explanation.strip()
            or len(explanation) > 2000
        ):
            raise ValueError("A quiz requires an explanation.")
        return question_options


@asynccontextmanager
async def online_quiz(directory, api_key, *, cancelled, cleaning):
    """Open the opted-in provider session for exactly the lifetime of the quiz."""
    weave.init("quiz-agent-test")
    agent = QuizAgent(api_key)
    # Only the underlying file service accepts read and deletion deadlines.
    async with prepared_media(
        genai.upload_file,
        import_module("google.generativeai.client").get_default_file_client(),
        directory,
        cancelled=cancelled,
        cleaning=cleaning,
    ) as (frame, video):
        context = QuizContext.from_files(
            jp_path=str(Path(directory) / "jp_segment.srt"),
            en_path=str(Path(directory) / "en_segment.srt"),
            frame=genai.types.File(frame),
            video=genai.types.File(video),
        )
        yield agent, agent.run_quiz_session(context)
