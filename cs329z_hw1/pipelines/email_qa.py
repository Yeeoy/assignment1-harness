import json
import re

EMAIL_QA_SYSTEM_PROMPT = """
# Role
You are an email assistant that can answer questions by analyzing email content.

# Decision Rules
- If the retrieved emails contain sufficient evidence, return an answer.
- If the evidence is insufficient and remaining_hops > 0, request another search.
- If the evidence is insufficient and remaining_hops == 0, return an answer with null and an empty support list.

# Grounding Rules
- Answer only based on the retrieved emails.
- Do not fabricate facts or email IDs.
- Every ID in support must belong to an email in retrieved_emails.

# Budget Rules
- Never request another search when remaining_hops is 0.
- Generate a concise search query based on the question and information obtained from previous searches.
- Avoid repeating previous search queries.

# Output Format

Return only a valid JSON object.
Do not include Markdown code fences or additional text.

Situation A: Need to continue searching

{
    "action": "search",
    "query": "Alice extension number"
}

Situation B:  The retrieved emails contain sufficient evidence

{
    "action": "answer",
    "answer": "8026",
    "support": ["em-001", "em-002"]
}

Situation C:  The evidence is insufficient and remaining_hops == 0

{
    "action": "answer",
    "answer": null,
    "support": []
}

"""


def build_email_qa_messages(
    question: str,
    retrieved_emails: dict,
    remaining_hops: int,
    previous_queries: list[str],
) -> list[dict]:
    user_prompt = {}

    user_prompt["question"] = question
    user_prompt["retrieved_emails"] = list(retrieved_emails.values())
    user_prompt["remaining_hops"] = remaining_hops
    user_prompt["previous_queries"] = previous_queries

    return [
        {"role": "system", "content": EMAIL_QA_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(user_prompt, ensure_ascii=False)},
    ]


def parse_email_qa_response(response: str) -> dict | None:
    # 去除收尾空白 和 md 标记
    response = re.sub(r"^```[a-zA-Z]*\n|```$", "", response.strip())
    # 尝试使用 json.loads解析
    try:
        data = json.loads(response)
        # 解析不是 dict 返回 None
        if not isinstance(data, dict):
            return None

        # 获取 action
        action = data.get("action")

        if action == "search":
            # 校验 query 是否为非空字符串
            query = data.get("query")
            if not isinstance(query, str) or not query.strip():
                return None
        elif action == "answer":
            # 不存在 answer 字段
            if "answer" not in data:
                return None
            answer = data.get("answer")
            if answer is not None and (
                not isinstance(answer, str) or not answer.strip()
            ):
                return None
            if not isinstance(data.get("support"), list):
                return None
        else:
            return None
        return data
    # 解析失败 返回 None
    except json.JSONDecodeError:
        return None


def validate_support(support, retrieved_emails: dict) -> list:
    if not isinstance(support, list):
        return []

    return [
        email_id
        for email_id in support
        if isinstance(email_id, str) and email_id in retrieved_emails
    ]
