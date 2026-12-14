from math import log2

def ranking_metrics(ranked_items, relevant_items):
    ranked_items = list(ranked_items)
    relevant_items = set(relevant_items)

    if len(ranked_items) != len(set(ranked_items)):
        raise ValueError("Recommendations contain duplicate items")

    if not relevant_items:
        return None

    recall = (
        sum(item in relevant_items for item in ranked_items[:100])
        / len(relevant_items)
    )

    dcg = sum(
        1 / log2(rank + 1)
        for rank, item in enumerate(ranked_items[:10], start=1)
        if item in relevant_items
    )

    ideal_dcg = sum(
        1 / log2(rank + 1)
        for rank in range(1, min(10, len(relevant_items)) + 1)
    )

    mrr = next(
        (
            1 / rank
            for rank, item in enumerate(ranked_items[:10], start=1)
            if item in relevant_items
        ),
        0.0,
    )

    return {
        "recall_at_100": recall,
        "ndcg_at_10": dcg / ideal_dcg,
        "mrr_at_10": mrr,
    }