import json
from collections.abc import Callable

from cs329z_hw1.pipelines.priority import PRIORITY_PROMPT
from cs329z_hw1.types import Email

DAILY_DIGEST_PROMPT = f"""
# Task
You are a helpful assistant. Given the emails of one day, write a morning summary for a busy employee.

# Priority Rules
{PRIORITY_PROMPT}

# Summarization Rules
classify each email, drop the ignore pile, keep one item per thread, order by urgency, Treat unknown like normal.

# Output Format
Return a string.

# Constraints
The digest must be at most 300 words, It must name every urgent item: the test looks for the company, project,
or site named in each urgent email, so a description without the name does not count.
It must not mention anything from the ignore pile.

"""


def build_daily_digest_messages(emails: list[Email]) -> list[dict]:
    return [
        {"role": "system", "content": DAILY_DIGEST_PROMPT},
        {"role": "user", "content": json.dumps(emails, ensure_ascii=False)},
    ]


def generate_digest(emails: list[Email] | None, lm: Callable) -> str:
    if not emails:
        return "No emails for this day"
    daily_digest_messages = build_daily_digest_messages(emails)
    return lm(daily_digest_messages)
