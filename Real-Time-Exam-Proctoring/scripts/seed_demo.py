"""Create a published sample exam so the system can be tried end to end."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from src.database.base import SessionLocal, create_all  # noqa: E402
from src.database.models import Exam, Question, QuestionType  # noqa: E402

QUESTIONS = [
    (QuestionType.MULTIPLE_CHOICE, "Which data structure gives O(1) average-time lookup by key?",
     ["Linked list", "Hash table", "Binary heap", "Stack"], "Hash table", 2),
    (QuestionType.MULTIPLE_CHOICE, "What does the 'S' in SOLID stand for?",
     ["Single responsibility", "Static typing", "Separation of storage", "Synchronous execution"],
     "Single responsibility", 2),
    (QuestionType.TRUE_FALSE, "A Python tuple can be modified after it is created.", ["True", "False"], "False", 1),
    (QuestionType.TRUE_FALSE, "HTTP status code 404 means the resource was not found.", ["True", "False"], "True", 1),
    (QuestionType.SHORT_ANSWER, "Name the SQL keyword used to remove duplicate rows from a result.", None,
     "DISTINCT", 2),
]


def seed() -> None:
    create_all()
    with SessionLocal() as db:
        if db.scalar(select(Exam.id).where(Exam.title == "Introduction to Computer Science: Practice Quiz")):
            print("Demo exam already exists.")
            return
        exam = Exam(
            title="Introduction to Computer Science: Practice Quiz",
            description="A short practice quiz for trying out the proctored exam flow.",
            instructions=(
                "You have 15 minutes. Keep your face in view of the camera and stay at your desk. "
                "Phones, books and other people are not allowed in the room. Your answers save automatically, "
                "and the exam submits itself when time runs out."
            ),
            duration_minutes=15,
            pass_percentage=60,
            is_published=True,
        )
        exam.questions = [
            Question(position=i, question_type=qt, text=text, options=options, correct_answer=answer, marks=marks)
            for i, (qt, text, options, answer, marks) in enumerate(QUESTIONS)
        ]
        db.add(exam)
        db.commit()
        print(f"Created demo exam #{exam.id} with {len(QUESTIONS)} questions.")


if __name__ == "__main__":
    seed()
