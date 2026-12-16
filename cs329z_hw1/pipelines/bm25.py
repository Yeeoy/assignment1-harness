import math


def calculate_bm25_score(
    N: int,
    df: int,
    f: int,
    dl: int,
    avgdl: float,
) -> float:
    k1 = 1.5
    b = 0.75

    IDF = math.log(1 + (N - df + 0.5) / (df + 0.5))
    L = 1 - b + b * (dl / avgdl)
    TF = f * (k1 + 1) / (f + k1 * L)
    return IDF * TF
