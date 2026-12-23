from collections import defaultdict


def reciprocal_rank_fusion(vector_rows, text_rows, limit, rrf_k=60):
    fused = {}
    scores = defaultdict(float)

    for rows in (vector_rows, text_rows):
        for rank, row in enumerate(rows, start=1):
            article_id = row.get("article_id")
            if not article_id:
                raise ValueError("Search results must include article_id.")
            if article_id not in fused:
                fused[article_id] = dict(row)
            scores[article_id] += 1.0 / (rrf_k + rank)

    ranked = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [
        {
            **fused[article_id],
            "rrf_score": round(scores[article_id], 6),
        }
        for article_id in ranked
    ]
