from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.tokens import count_tokens


def extract_snippet(text: str, query: str, max_tokens: int = 80) -> str:
    words = text.split()
    query_terms = set(tokenize(query))

    if not words:
        return ""

    if not query_terms:
        return " ".join(words[:20])

    word_terms = [set(tokenize(w)) for w in words]
    hits = [i for i, wt in enumerate(word_terms) if wt & query_terms]

    if not hits:
        out = words[:]
        while count_tokens(" ".join(out)) > max_tokens and len(out) > 1:
            out.pop()
        return " ".join(out)

    raidus = 20
    best = None
    for i in hits:
        start = max(0, i - raidus)
        end = min(len(words), i + raidus + 1)
        terms = set().union(*word_terms[start:end])
        distinct = len(terms & query_terms)
        occurrences = sum(1 for j in hits if start <= j < end)
        score = (distinct, occurrences)
        if best is None or score > best[0]:
            best = (score, start, end, i)

    _, start, end, hit_idx = best
    snippet = " ".join(words[start:end])
    # 超过 token 上限时，从离命中词更远的一端开始裁剪
    while count_tokens(snippet) > max_tokens and end - start > 1:
        left = hit_idx - start
        right = end - 1 - hit_idx
        if left > right:
            start += 1
            hit_idx = max(hit_idx, start)
        elif right > 0:
            end -= 1
        else:
            break
        snippet = " ".join(words[start:end])

    return snippet


print(
    extract_snippet(
        "Password policy requires a minimum password length.", "password length"
    )
)
