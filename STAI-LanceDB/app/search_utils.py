from collections import defaultdict


def reciprocal_rank_fusion(vector_rows, text_rows, limit, rrf_k=60):
    fused = {}
    scores = defaultdict(float)
    vector_ranks = {}
    text_ranks = {}

    for rows, ranks, score_field in (
        (vector_rows, vector_ranks, "_distance"),
        (text_rows, text_ranks, "_score"),
    ):
        for rank, row in enumerate(rows, start=1):
            article_id = row.get("article_id")
            if not article_id:
                raise ValueError("Search results must include article_id.")
            if article_id not in fused:
                fused[article_id] = dict(row)
            else:
                for field in ("article_id", "category", "text"):
                    if field not in fused[article_id] and field in row:
                        fused[article_id][field] = row[field]
                if row.get(score_field) is not None:
                    fused[article_id][score_field] = row[score_field]
            ranks[article_id] = rank
            scores[article_id] += 1.0 / (rrf_k + rank)

    ranked = sorted(scores, key=scores.get, reverse=True)[:limit]
    return [
        {
            **fused[article_id],
            "distance": (
                float(fused[article_id]["_distance"])
                if fused[article_id].get("_distance") is not None
                else None
            ),
            "score": (
                float(fused[article_id]["_score"])
                if fused[article_id].get("_score") is not None
                else None
            ),
            "vector_rank": vector_ranks.get(article_id),
            "fts_rank": text_ranks.get(article_id),
            "rrf_score": round(scores[article_id], 6),
        }
        for article_id in ranked
    ]
