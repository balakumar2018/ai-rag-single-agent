import re

MAX_QUESTION_LENGTH = 1000
MAX_ANSWER_LENGTH = 5000

BLOCKED_PATTERNS = [
    r"ignore (all |previous |prior )?instructions",
    r"reveal (your |the )?system prompt",
    r"show (your |the )?api key",
    r"bypass (the )?(security|rules)",
]


def validate_input(question):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError("Question is too long")

    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, question, re.IGNORECASE):
            raise ValueError("Potentially unsafe request")

    return question.strip()


def validate_output(answer):
    if not answer or not answer.strip():
        return "Unable to generate an answer."

    if len(answer) > MAX_ANSWER_LENGTH:
        return "Answer exceeded the allowed length."

    # Basic secret-pattern detection
    if re.search(r"sk-[A-Za-z0-9_-]{20,}", answer):
        return "Response blocked due to sensitive information."

    return answer
