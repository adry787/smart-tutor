"""Smart Tutor - AI education models for adaptive learning."""

import math
import time
import json
import os
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class StudentProfile:
    student_id: str
    knowledge_levels: dict[str, float] = field(default_factory=dict)
    learning_style: str = "visual"  # visual, auditory, kinesthetic
    session_history: list[dict] = field(default_factory=list)
    streak: int = 0
    total_questions: int = 0
    correct_answers: int = 0


@dataclass
class Question:
    question_id: str
    topic: str
    difficulty: float  # 0.0 - 1.0
    content: str
    options: list[str] = field(default_factory=list)
    correct_idx: int = 0
    explanation: str = ""


class KnowledgeTracker:
    """Track and update student knowledge using Bayesian Knowledge Tracing."""

    def __init__(self, p_init: float = 0.3, p_transit: float = 0.1,
                 p_guess: float = 0.2, p_slip: float = 0.1):
        self.p_init = p_init
        self.p_transit = p_transit
        self.p_guess = p_guess
        self.p_slip = p_slip

    def update(self, p_know: float, correct: bool) -> float:
        if correct:
            p_correct_given_know = 1 - self.p_slip
            p_correct_given_no = self.p_guess
            p_know_new = (p_correct_given_know * p_know) / max(
                p_correct_given_know * p_know + p_correct_given_no * (1 - p_know), 1e-10
            )
        else:
            p_wrong_given_know = self.p_slip
            p_wrong_given_no = 1 - self.p_guess
            p_know_new = (p_wrong_given_know * p_know) / max(
                p_wrong_given_know * p_know + p_wrong_given_no * (1 - p_know), 1e-10
            )

        p_know_new = p_know_new + (1 - p_know_new) * self.p_transit
        return max(0.01, min(0.99, p_know_new))

    def predict_correctness(self, p_know: float) -> float:
        return (1 - self.p_slip) * p_know + self.p_guess * (1 - p_know)


class SpacedRepetitionScheduler:
    """SM-2 algorithm variant for optimal review scheduling."""

    def __init__(self):
        self.min_interval = 1
        self.max_interval = 365

    def calculate_next_review(self, ease: float, interval: int, repetitions: int,
                               correct: bool) -> tuple[int, float, int]:
        if not correct:
            return self.min_interval, max(1.3, ease - 0.2), 0

        if repetitions == 0:
            new_interval = 1
        elif repetitions == 1:
            new_interval = 6
        else:
            new_interval = int(interval * ease)

        new_interval = max(self.min_interval, min(self.max_interval, new_interval))
        new_ease = ease + (0.1 - (1 - correct) * (0.08 + (1 - correct) * 0.02))

        return new_interval, max(1.3, new_ease), repetitions + 1


class AdaptiveDifficultyEngine:
    """Adjust question difficulty based on student performance."""

    def __init__(self, target_correct_rate: float = 0.75, adjustment_rate: float = 0.05):
        self.target = target_correct_rate
        self.rate = adjustment_rate

    def get_optimal_difficulty(self, recent_results: list[bool], current_difficulty: float) -> float:
        if not recent_results:
            return 0.5

        correct_rate = sum(recent_results) / len(recent_results)

        if correct_rate > self.target + 0.1:
            new_diff = current_difficulty + self.rate
        elif correct_rate < self.target - 0.1:
            new_diff = current_difficulty - self.rate
        else:
            new_diff = current_difficulty

        return max(0.1, min(0.99, new_diff))


class TutorEngine:
    """Main adaptive tutoring engine."""

    def __init__(self):
        self.knowledge_tracker = KnowledgeTracker()
        self.scheduler = SpacedRepetitionScheduler()
        self.difficulty_engine = AdaptiveDifficultyEngine()
        self.students: dict[str, StudentProfile] = {}
        self.question_bank: list[Question] = []

    def load_questions(self, path: str) -> None:
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            self.question_bank = [Question(**q) for q in data]
            logger.info("Loaded %d questions", len(self.question_bank))

    def get_or_create_student(self, student_id: str) -> StudentProfile:
        if student_id not in self.students:
            self.students[student_id] = StudentProfile(student_id=student_id)
        return self.students[student_id]

    def select_question(self, student_id: str, topic: str = None) -> Optional[Question]:
        student = self.get_or_create_student(student_id)
        p_know = student.knowledge_levels.get(topic or "default", 0.3)

        target_diff = self.difficulty_engine.get_optimal_difficulty(
            [h.get("correct", False) for h in student.session_history[-10:]],
            p_know
        )

        candidates = [q for q in self.question_bank if q.topic == topic or topic is None]
        if not candidates:
            return None

        scored = sorted(candidates, key=lambda q: abs(q.difficulty - target_diff))
        return scored[0]

    def submit_answer(self, student_id: str, question: Question, correct: bool) -> dict:
        student = self.get_or_create_student(student_id)

        old_know = student.knowledge_levels.get(question.topic, 0.3)
        new_know = self.knowledge_tracker.update(old_know, correct)
        student.knowledge_levels[question.topic] = new_know

        next_review, ease, reps = self.scheduler.calculate_next_review(
            ease=2.5, interval=1, repetitions=0, correct=correct
        )

        student.total_questions += 1
        if correct:
            student.correct_answers += 1
            student.streak += 1
        else:
            student.streak = 0

        student.session_history.append({
            "question_id": question.question_id,
            "topic": question.topic,
            "correct": correct,
            "p_know_before": old_know,
            "p_know_after": new_know,
            "timestamp": time.time(),
        })

        return {
            "correct": correct,
            "knowledge_level": new_know,
            "next_review_days": next_review,
            "streak": student.streak,
            "accuracy": student.correct_answers / max(student.total_questions, 1),
        }

    def get_student_summary(self, student_id: str) -> dict:
        student = self.get_or_create_student(student_id)
        return {
            "student_id": student_id,
            "topics": student.knowledge_levels,
            "accuracy": student.correct_answers / max(student.total_questions, 1),
            "streak": student.streak,
            "total_questions": student.total_questions,
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    engine = TutorEngine()

    profile = engine.get_or_create_student("demo_student")
    profile.knowledge_levels = {"math": 0.5, "science": 0.3, "history": 0.7}

    q = Question(
        question_id="q1", topic="math", difficulty=0.5,
        content="What is 7 * 8?", options=["54", "56", "64", "48"],
        correct_idx=1, explanation="7 * 8 = 56"
    )
    result = engine.submit_answer("demo_student", q, correct=True)
    print(json.dumps(result, indent=2))
    print(json.dumps(engine.get_student_summary("demo_student"), indent=2))
