from collections.abc import Iterator
from itertools import batched
from random import Random
from statistics import mean

from .elastic import ElasticIndex

SEED = 20261209
RESAMPLES = 2000


def relevant_groups(index: ElasticIndex, selected: list) -> Iterator[tuple[str, str]]:
    """Classify each query by the original truncation flag of all positive judgments."""
    positive = {
        qid: [doc_id for doc_id, grade in truth.items() if grade > 0] for qid, truth in selected
    }
    ids = sorted({doc for docs in positive.values() for doc in docs})
    flags = {}
    for batch in batched(ids, 128):
        flags.update(
            {
                key: row["_source"]["embedding_truncated"]
                for key, row in index.lookup_many(list(batch), ["embedding_truncated"]).items()
            }
        )
    for qid, docs in positive.items():
        values = {flags.get(key) for key in docs}
        if not values:
            group = "no_positive_judgments"
        elif None in values:
            group = "unknown_document"
        elif values == {True}:
            group = "all_truncated"
        elif values == {False}:
            group = "none_truncated"
        else:
            group = "mixed"
        yield qid, group


def paired_interval(deltas: list[float]) -> list[float]:
    rng = Random(SEED)
    values = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(RESAMPLES))
    return [values[int((RESAMPLES - 1) * p)] for p in (0.025, 0.975)]


def compare(rows: dict[str, list[dict]], groups: dict[str, str]) -> dict:
    analysis = {}
    for mode in ("semantic", "hybrid"):
        pairs = {}
        for baseline, passage in zip(rows[mode], rows[f"passage_{mode}"], strict=True):
            query_id = baseline["query_id"]
            if query_id != passage["query_id"]:
                raise ValueError("Pairwise comparison requires the same query order.")
            before = baseline["metrics"]["ndcg@10"]
            after = passage["metrics"]["ndcg@10"]
            pairs[query_id] = (before, after, after - before)
        deltas = [delta for _, _, delta in pairs.values()]
        buckets = {}
        for group in sorted(set(groups.values())):
            members = [pairs[qid] for qid in pairs if groups[qid] == group]
            if members:
                before, after, change = zip(*members, strict=True)
                buckets[group] = {
                    "queries": len(members),
                    "document_mean": mean(before),
                    "passage_mean": mean(after),
                    "mean_delta": mean(change),
                }
        improved = [qid for qid, (_, _, d) in pairs.items() if d > 1e-12]
        degraded = [qid for qid, (_, _, d) in pairs.items() if d < -1e-12]
        analysis[mode] = {
            "mean_delta": mean(deltas),
            "ci95": paired_interval(deltas),
            "improved": len(improved),
            "degraded": len(degraded),
            "unchanged": len(pairs) - len(improved) - len(degraded),
            "improved_query_ids": improved,
            "degraded_query_ids": degraded,
            "by_truncation": buckets,
        }
    return {
        "metric": "ndcg@10",
        "seed": SEED,
        "resamples": RESAMPLES,
        "subset_definition": (
            "Classify each query by the truncation flags of all positive judgments. "
            "Mixed means at least one truncated and one untruncated positive document. "
            "Unknown means at least one missing parent. Report whole-query nDCG in every group."
        ),
        "modes": analysis,
    }
