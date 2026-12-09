import csv
import json
import os
import platform
from collections import defaultdict
from datetime import UTC, datetime
from itertools import batched
from math import ceil, log2
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from .comparison import compare, relevant_groups
from .elastic import ElasticIndex
from .ingest import BEIR_ARCHIVE, document_id, json_lines
from .models import Filters, Mode, SearchRequest
from .search import SearchService


def metrics(ranking: list[str], truth: dict[str, int], k: int) -> dict[str, float]:
    retrieved = list(dict.fromkeys(ranking))[:k]
    gains = [max(0, truth.get(doc_id, 0)) for doc_id in retrieved]
    relevant = sorted((value for value in truth.values() if value > 0), reverse=True)

    def dcg(values: list[int]) -> float:
        return sum((2**gain - 1) / log2(rank + 1) for rank, gain in enumerate(values, 1))

    positives = sum(gain > 0 for gain in gains)
    return {
        "precision": positives / k,
        "recall": positives / len(relevant) if relevant else 0.0,
        "mrr": next((1 / rank for rank, gain in enumerate(gains, 1) if gain > 0), 0.0),
        "ndcg": dcg(gains) / dcg(relevant[:k]) if relevant else 0.0,
    }


def load_queries(root: Path, split: str, dataset: str) -> tuple[dict, list]:
    queries = {}
    for _, row in json_lines(root / "queries.jsonl"):
        query_id, query = row["_id"], row["text"]
        if not isinstance(query_id, str) or query_id in queries:
            raise ValueError("Query IDs must be unique strings.")
        queries[query_id] = SearchRequest(query=query, filters=Filters(dataset=dataset))
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with (root / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError("Unexpected BEIR qrels header.")
        for row in reader:
            qid, corpus_id, score = row["query-id"], row["corpus-id"], int(row["score"])
            if qid not in queries or not corpus_id or not 0 <= score <= 20:
                raise ValueError("Invalid relevance judgment.")
            key = document_id(dataset, corpus_id)
            if key in qrels[qid] and qrels[qid][key] != score:
                raise ValueError("Conflicting relevance judgments.")
            qrels[qid][key] = score
    # BEIR stores queries for multiple splits together. The qrels define this split.
    return queries, sorted(qrels.items())


def persist(path: Path, value: dict, *, replace: bool = True, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
            temporary = Path(out.name)
            json.dump(value, out, indent=None if compact else 2, allow_nan=False)
            out.write("\n")
        if replace:
            temporary.replace(path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def verify_positive_qrels(
    index: ElasticIndex, dataset: str, selected: list[tuple[str, dict[str, int]]]
) -> int:
    required = sorted({key for _, truth in selected for key, grade in truth.items() if grade > 0})
    missing_count = 0
    sample = []
    for batch in batched(required, 128):
        present = index.lookup_many(list(batch), ["dataset"], realtime=False)
        missing = [
            key
            for key in batch
            if present.get(key, {}).get("_source", {}).get("dataset") != dataset
        ]
        missing_count += len(missing)
        sample.extend(missing[: max(0, 5 - len(sample))])
    if missing_count:
        raise ValueError(
            f"Missing {missing_count} positively judged documents in dataset {dataset}. "
            f"Sample canonical IDs: {', '.join(sample)}. "
            "Ingest the benchmark corpus before evaluation."
        )
    return len(required)


def evaluate(
    search: SearchService,
    root: Path,
    dataset: str,
    split: str,
    limit: int | None,
    *,
    comparison: bool = False,
    output: Path | None = None,
    per_query: Path | None = None,
    ingestion: Path | None = None,
) -> dict:
    target = output or search.settings.evaluation_path
    if output is not None and output.exists():
        raise ValueError("Benchmark output already exists. Choose a new --output path.")
    if per_query and (per_query.exists() or per_query.resolve() == target.resolve()):
        raise ValueError("Choose a new and separate --per-query path.")
    queries, qrels = load_queries(root, split, dataset)
    if not qrels:
        raise ValueError("No queries have judgments in the requested split.")
    if dataset == "scifact" and split == "test" and len(qrels) != BEIR_ARCHIVE["test_queries"]:
        raise ValueError("SciFact test qrels do not have the expected query count.")
    selected = qrels[:limit]
    search.index.validate()
    generation = search.index.snapshot()[:4]
    count = search.index.count(Filters(dataset=dataset))
    if not count or (dataset == "scifact" and count != BEIR_ARCHIVE["documents"]):
        raise ValueError(f"The index contains {count} {dataset} documents. Ingest the full corpus.")
    verify_positive_qrels(search.index, dataset, selected)
    passages = search.passages
    if comparison and passages is None:
        raise ValueError("--compare-passages requires PASSAGE_INDEX.")
    if passages:
        passages.validate()
        passage_generation = passages.snapshot()[:4]
        profile = passages.profile(Filters(dataset=dataset))
        if profile["parents"] != count:
            raise ValueError(
                "Passage coverage differs from the document index. Run ingest-passages."
            )
        # Equal counts alone do not prove that the vectors come from the current parent content.
        passages.verify_coverage(Filters(dataset=dataset), count)
        passage_metadata = {
            "index": passages.name,
            "size": search.settings.passage_size,
            "overlap": search.settings.passage_overlap,
            "aggregation": "max",
            "ann_candidates": search.settings.passage_ann_candidates,
            "store_bytes": passages.storage_bytes(),
            **profile,
        }
        if ingestion:
            report = json.loads(ingestion.read_text())
            if report["index"] != passages.name or report["passages"] != profile["passages"]:
                raise ValueError("Passage ingestion artifact does not match the benchmark index.")
            passage_metadata["ingestion"] = report
    elif ingestion:
        raise ValueError("--passage-ingestion requires PASSAGE_INDEX.")
    cutoffs = (5, 10)
    if search.settings.search_max_top_k < max(cutoffs):
        raise ValueError("Evaluation requires SEARCH_MAX_TOP_K of at least 10.")

    def retrieve(qid: str, mode: Mode, use_passages: bool):
        request = queries[qid].model_copy(update={"mode": mode, "top_k": max(cutoffs)})
        return search.search(request, cache=False, passages=use_passages)

    variants = [(mode.value, mode, bool(passages) and not comparison) for mode in Mode]
    if comparison:
        variants += [(f"passage_{mode}", mode, True) for mode in (Mode.SEMANTIC, Mode.HYBRID)]
    comparisons, query_results = {}, {}
    for label, mode, use_passages in variants:
        for qid, _ in selected[:3]:
            retrieve(qid, mode, use_passages)
        aggregate: dict[str, float] = defaultdict(float)
        latencies, es_times, rows = [], [], []
        for qid, truth in selected:
            response = retrieve(qid, mode, use_passages)
            latencies.append(response.latency_ms)
            es_times.append(response.elasticsearch_took_ms)
            ids = [result.id for result in response.results]
            scores = {
                f"{name}@{k}": value
                for k in cutoffs
                for name, value in metrics(ids, truth, k).items()
            }
            for name, value in scores.items():
                aggregate[name] += value
            if comparison or per_query:
                rows.append(
                    {
                        "query_id": qid,
                        "strategy": label,
                        "document_ids": ids,
                        "metrics": scores,
                        "latency_ms": response.latency_ms,
                    }
                )
        query_results[label] = rows
        comparisons[label] = {
            "metrics": {name: total / len(selected) for name, total in aggregate.items()},
            "mean_ms": sum(latencies) / len(latencies),
            "p50_ms": median(latencies),
            "p95_ms": sorted(latencies)[ceil(0.95 * len(latencies)) - 1],
            "mean_elasticsearch_ms": sum(es_times) / len(es_times),
        }
    if search.index.snapshot()[:4] != generation:
        raise ValueError("The index changed during evaluation. Run again against a stable corpus.")
    groups = dict(relevant_groups(search.index, selected)) if comparison else {}
    if passages and passages.snapshot()[:4] != passage_generation:
        raise ValueError("The passage index changed during evaluation.")
    settings = search.settings
    artifact = {
        "dataset": dataset,
        "split": split,
        "documents": count,
        "queries": len(selected),
        "split_queries": len(qrels),
        "warmup_per_mode": min(len(selected), 3),
        "timestamp": datetime.now(UTC).isoformat(),
        "model": settings.model_id,
        "embedding_dims": settings.embedding_dims,
        "device": settings.embedding_device,
        "elasticsearch": search.index.version(),
        "index": search.index.name,
        "candidate_pool": settings.search_candidates,
        "ann_candidates": settings.search_ann_candidates,
        "rrf_constant": settings.search_rrf_constant,
        "cache": "disabled",
        "cutoffs": cutoffs,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "methodology": (
            "Macro averages over qrels queries. Zero-positive queries contribute zero. "
            "Latency includes index validation, embedding, retrieval and ranking. "
            "Model loading is excluded by warm-up. Elasticsearch time sums retrieval took values."
        ),
        "modes": comparisons,
    }
    if passages:
        artifact.update(
            {"passage": passage_metadata, "document_store_bytes": search.index.storage_bytes()}
        )
    if comparison:
        artifact["paired_comparison"] = compare(query_results, groups)
    if per_query:
        persist(
            per_query,
            {
                "dataset": dataset,
                "split": split,
                "timestamp": artifact["timestamp"],
                "cutoffs": cutoffs,
                "query_groups": groups,
                "modes": query_results,
            },
            replace=False,
            compact=True,
        )
    persist(target, artifact, replace=output is None)
    return artifact
