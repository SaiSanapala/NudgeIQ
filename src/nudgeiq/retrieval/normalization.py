"""Only rank-normalized source scores are comparable across retrieval systems."""


def reciprocal_rank(rank: int) -> float:
    if rank <= 0:
        raise ValueError("rank must be positive")
    return 1.0 / rank
