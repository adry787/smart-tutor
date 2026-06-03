"""Train Smart Tutor models and calibrate knowledge tracing parameters."""

import argparse
import json
import logging
import os
import random

from models import TutorEngine, Question, StudentProfile


def generate_question_bank() -> list[dict]:
    """Generate a sample question bank."""
    topics = ["math", "science", "history", "english", "cs"]
    questions = []

    math_qs = [
        ("What is 12 + 15?", ["25", "27", "29", "31"], 1),
        ("Simplify: 3(x + 2)", ["3x + 2", "3x + 6", "x + 6", "3x + 5"], 1),
        ("What is 15% of 200?", ["20", "25", "30", "35"], 3),
        ("Solve: 2x = 14", ["x = 5", "x = 7", "x = 9", "x = 12"], 1),
    ]
    for content, opts, idx in math_qs:
        questions.append({
            "question_id": f"math_{len(questions)}",
            "topic": "math", "difficulty": random.uniform(0.3, 0.7),
            "content": content, "options": opts, "correct_idx": idx,
            "explanation": "Review the relevant math concept."
        })

    science_qs = [
        ("What is the speed of light?", ["300k km/s", "150k km/s", "450k km/s", "600k km/s"], 0),
        ("H2O is the chemical formula for?", ["Hydrogen", "Water", "Oxygen", "Acid"], 1),
    ]
    for content, opts, idx in science_qs:
        questions.append({
            "question_id": f"sci_{len(questions)}",
            "topic": "science", "difficulty": random.uniform(0.4, 0.8),
            "content": content, "options": opts, "correct_idx": idx,
            "explanation": "Review basic science concepts."
        })

    cs_qs = [
        ("What does CPU stand for?", ["Central Processing Unit", "Computer Power Unit", "Central Program Utility", "Core Processing Unit"], 0),
        ("Which data structure uses LIFO?", ["Queue", "Stack", "Array", "Tree"], 1),
    ]
    for content, opts, idx in cs_qs:
        questions.append({
            "question_id": f"cs_{len(questions)}",
            "topic": "cs", "difficulty": random.uniform(0.3, 0.6),
            "content": content, "options": opts, "correct_idx": idx,
            "explanation": "Review CS fundamentals."
        })

    return questions


def simulate_student_learning(engine: TutorEngine, n_students: int = 100,
                               n_questions: int = 50) -> dict:
    """Simulate student interactions to validate the model."""
    stats = {"total": 0, "correct": 0, "students": []}

    for i in range(n_students):
        sid = f"train_student_{i}"
        student = engine.get_or_create_student(sid)
        initial_ability = random.uniform(0.2, 0.9)
        student.knowledge_levels["math"] = initial_ability

        student_stats = {"id": sid, "accuracy": 0, "final_knowledge": 0}
        for j in range(n_questions):
            topic = random.choice(["math", "science", "cs"])
            q = Question(
                question_id=f"train_q_{i}_{j}",
                topic=topic,
                difficulty=random.uniform(0.2, 0.8),
                content=f"Training question {j}",
                options=["A", "B", "C", "D"],
                correct_idx=0,
                explanation=""
            )

            p_know = student.knowledge_levels.get(topic, 0.3)
            correct = random.random() < (p_know + random.uniform(-0.1, 0.1))

            result = engine.submit_answer(sid, q, correct)
            stats["total"] += 1
            stats["correct"] += int(correct)

        student_stats["accuracy"] = student.correct_answers / max(student.total_questions, 1)
        student_stats["final_knowledge"] = student.knowledge_levels.get("math", 0)
        stats["students"].append(student_stats)

    stats["overall_accuracy"] = stats["correct"] / max(stats["total"], 1)
    return stats


def main():
    parser = argparse.ArgumentParser(description="Train Smart Tutor")
    parser.add_argument("--students", type=int, default=100, help="Training students")
    parser.add_argument("--questions", type=int, default=50, help="Questions per student")
    parser.add_argument("--output", type=str, default="tutor_config.json")
    args = parser.parse_args()

    engine = TutorEngine()

    questions = generate_question_bank()
    with open("questions.json", "w") as f:
        json.dump(questions, f, indent=2)
    engine.question_bank = [Question(**q) for q in questions]
    logging.info("Generated %d questions", len(questions))

    logging.info("Simulating %d students...", args.students)
    stats = simulate_student_learning(engine, args.students, args.questions)

    config = {
        "question_count": len(questions),
        "training_stats": {
            "students": args.students,
            "total_interactions": stats["total"],
            "overall_accuracy": round(stats["overall_accuracy"], 3),
        },
        "knowledge_tracker_params": {
            "p_init": 0.3, "p_transit": 0.1,
            "p_guess": 0.2, "p_slip": 0.1,
        },
    }

    with open(args.output, "w") as f:
        json.dump(config, f, indent=2)
    logging.info("Training complete. Config saved to %s", args.output)
    logging.info("Overall accuracy: %.3f", stats["overall_accuracy"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
