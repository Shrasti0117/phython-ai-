import random
import re

from pymongo import MongoClient

from config import COLLECTION_NAME, DB_NAME, MONGO_URI
from dataset import (
    count_questions,
    get_questions,
    get_random_subject,
    get_random_topic,
)

DIFFICULTY_ORDER = ["easy", "medium", "hard"]
MAX_QUESTIONS = 10
MIN_QUESTIONS = 5


def normalize_answer(answer):
    if not answer:
        return []
    answer = answer.strip().upper()
    answer = re.sub(r"[^A-Z]", "", answer)
    return sorted(set(answer))


def format_options(options):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    formatted = []
    for idx, option in enumerate(options):
        if idx >= len(letters):
            break
        formatted.append(f"{letters[idx]}. {option}")
    return formatted


def select_subject_topic():
    subject = input("Enter subject (blank for random): ").strip()
    topic = input("Enter topic (optional): ").strip()

    if not subject:
        subject = get_random_subject(topic)
        if subject:
            print(f"Using random subject: {subject}")
        else:
            print("No subjects available in the database.")
    return subject, topic


def get_available_question_count(subject, topic):
    return count_questions(subject=subject, topic=topic)


def choose_next_difficulty(current_difficulty, last_correct):
    if last_correct is None:
        return "easy"
    idx = DIFFICULTY_ORDER.index(current_difficulty)
    if last_correct and idx < len(DIFFICULTY_ORDER) - 1:
        return DIFFICULTY_ORDER[idx + 1]
    if not last_correct and idx > 0:
        return DIFFICULTY_ORDER[idx - 1]
    return current_difficulty


def fetch_question_batch(subject, topic, difficulty, used_ids):
    questions = get_questions(
        subject=subject,
        topic=topic,
        difficulty=difficulty,
        limit=1,
        exclude_ids=used_ids,
    )
    return questions


def ask_question(question_data, index):
    print(f"\nQ{index}: {question_data['question']}")
    options = question_data.get("options") or []
    formatted_options = format_options(options)
    for line in formatted_options:
        print(line)

    answer = input("Your answer: ").strip()
    return normalize_answer(answer), formatted_options


def is_correct_answer(user_answer, correct_answer):
    if isinstance(correct_answer, list):
        expected = sorted({ans.strip().upper() for ans in correct_answer if ans})
    else:
        expected = normalize_answer(str(correct_answer))
    return user_answer == expected


def run_interview():
    subject, topic = select_subject_topic()
    if not subject:
        print("Cannot start interview without a subject.")
        return

    total_available = get_available_question_count(subject, topic)
    if total_available == 0:
        print("No questions found for the selected subject/topic.")
        return

    questions_to_ask = min(MAX_QUESTIONS, total_available)
    if questions_to_ask < MIN_QUESTIONS:
        print(f"Only {total_available} questions available. Interview will use all available questions.")

    current_difficulty = "easy"
    score = 0
    wrong = 0
    used_ids = []
    last_correct = None

    print(f"\nStarting interview with up to {questions_to_ask} questions.")
    print(f"Subject: {subject}")
    if topic:
        print(f"Topic: {topic}")

    question_number = 0
    while question_number < questions_to_ask:
        questions = fetch_question_batch(subject, topic, current_difficulty, used_ids)
        if not questions:
            if current_difficulty != "easy":
                current_difficulty = "easy"
                continue
            break

        question_data = questions[0]
        used_ids.append(question_data["_id"])
        question_number += 1

        user_answer, formatted_options = ask_question(question_data, question_number)
        correct_answer = question_data.get("correctAnswer")

        if isinstance(correct_answer, str) and "," in correct_answer:
            correct_answer = [part.strip().upper() for part in correct_answer.split(",") if part.strip()]

        if is_correct_answer(user_answer, correct_answer):
            print("Correct ✅")
            score += 1
            last_correct = True
        else:
            print(f"Wrong ❌  Correct answer: {correct_answer}")
            wrong += 1
            last_correct = False

        current_difficulty = choose_next_difficulty(current_difficulty, last_correct)

    total_asked = score + wrong
    accuracy = int((score / total_asked) * 100) if total_asked else 0

    print("\nInterview Finished")
    print(f"Score: {score}/{total_asked}")
    print(f"Accuracy: {accuracy}%")

    if accuracy >= 80:
        print("Feedback: Excellent performance")
    elif accuracy >= 50:
        print("Feedback: Good, but needs improvement")
    else:
        print("Feedback: Needs serious improvement")
