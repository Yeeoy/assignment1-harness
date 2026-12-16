import json
import re

from cs329z_hw1.pipelines.prompts import PRIORITY_PROMPT
from cs329z_hw1.types import Email

PRIORITY_PROMPT = f"""
# Task
You are an email classification assistant.

# Priority Rules
{PRIORITY_PROMPT}
  
## Output format
Return exactly one valid JSON object.

{{
    "category": "urgent | normal | ignore",
    "reason": "reason"
}}

category: One of the three tags must be present.
reason: return reason

"""


def build_priority_messages(email: Email) -> list[dict]:
    return [
        {"role": "system", "content": PRIORITY_PROMPT},
        {"role": "user", "content": json.dumps(email, ensure_ascii=False)},
    ]


def parse_response(response: str) -> dict[str, str]:
    response = re.sub(r"^```[a-zA-Z]*\n|```$", "", response.strip())
    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        return {"category": "unknown", "reason": "Invalid JSON response"}

    if not isinstance(data, dict):
        return {"category": "unknown", "reason": "Invalid JSON response"}

    category = data.get("category")
    if isinstance(category, str):
        if category not in ("urgent", "normal", "ignore"):
            category = "unknown"
    else:
        category = "unknown"
    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        reason = "The model did not provide a valid reason"
    return {"category": category, "reason": reason}
