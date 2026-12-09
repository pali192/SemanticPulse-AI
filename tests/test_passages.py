import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from semanticpulse.chunking import Chunk, split_passages
from semanticpulse.comparison import compare, relevant_groups
from semanticpulse.config import Settings
from semanticpulse.ingest import plan
from semanticpulse.passages import aggregate_passages, ingest_passages
from semanticpulse.search import rank_hits

SAMPLE = Path("datasets/sample/corpus.jsonl")


class Tokenizer:
    def __call__(self, text, **kwargs):
        words = list(re.finditer(r"\S+", text))
        return {
            "input_ids": [int(m[0][1:]) if m[0].startswith("n") else 17 for m in words],
            "offset_mapping": [m.span() for m in words],
        }

    def num_special_tokens_to_add(self):
        return 2

    def build_inputs_with_special_tokens(self, tokens):
        return [101, *tokens, 102]


def _doc():
    return plan(SAMPLE, "sample", None, "model")[0][0]


def test_token_windows_offsets_budget_and_stable_ids():
    doc = _doc().model_copy(
        update={"title": "Title " * 100, "text": "\n\t".join(f"n{i}" for i in range(120))}
    )
    chunks = split_passages(doc, Tokenizer(), 64, 64, 8)
    assert split_passages(doc, Tokenizer(), 64, 64, 8) == chunks
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    first, second = chunks[:2]
    assert first.token_ids[:21] == [101] + [17] * 20
    assert first.token_ids[-9:-1] == second.token_ids[21:29]
    assert first.text.startswith("n0\n\tn1") and chunks[-1].text.endswith("n119")
    assert all(len(chunk.token_ids) <= 64 for chunk in chunks)
    assert {token for chunk in chunks for token in chunk.token_ids[21:-1]} == set(range(120))
    short = split_passages(doc.model_copy(update={"text": ""}), Tokenizer(), 64, 64, 8)
    assert len(short) == 1 and len(short[0].token_ids) == 22
    with pytest.raises(ValueError, match="model limit"):
        split_passages(doc, Tokenizer(), 256, 257, 8)
    with pytest.raises(ValueError, match="no room"):
        split_passages(doc, Tokenizer(), 64, 64, 43)


def _hit(key, score, record="current"):
    return {
        "_id": key,
        "_score": score,
        "fields": {"record_hash": [record]},
        "inner_hits": {
            "best_passage": {
                "hits": {
                    "hits": [
                        {
                            "_source": {"id": "p-" + key, "text": key, "token_count": 8},
                            "_score": score,
                        },
                    ]
                }
            }
        },
    }


def test_grouping_ties_and_stale_parent_with_rrf():
    rows = [
        _hit("deleted", 1.0),
        _hit("stale", 0.9, "old"),
        _hit("b", 0.8),
        _hit("a", 0.8),
        _hit("b", 0.7),
        _hit("c", 0.6),
    ]
    parents = {key: {"_source": {"record_hash": "current"}} for key in ("stale", "a", "b", "c")}
    ranked = aggregate_passages(rows, parents, 2)
    assert [row["_id"] for row in ranked] == ["a", "b"]
    assert ranked[1]["best_passage"]["score"] == 0.8
    hybrid = rank_hits([{"_id": "b", "_score": 5}], ranked, "hybrid", 60)
    best, _, kw, sem = hybrid[0]
    assert (best["_id"], kw, sem, best["best_passage"]["text"]) == ("b", 1, 2, "b")


def test_ingestion_rejects_mismatched_corpus_and_surfaces_partial_failures():
    first, second = plan(SAMPLE, "sample", None, "model")[0][:2]
    store, encoder = Mock(), Mock()
    store.settings = Settings()
    store.parents.lookup_many.return_value = {}
    with pytest.raises(ValueError, match="Run document ingestion"):
        ingest_passages(store, encoder, [first, second])
    store.write_groups.assert_not_called()
    store.parents.lookup_many.return_value = {
        doc.id: {"_source": {"record_hash": doc.record_hash}, "_seq_no": 5}
        for doc in (first, second)
    }
    store.lookup_many.return_value = {}
    store.existing_hashes.return_value = {}
    store.storage_bytes.return_value = 10
    store.profile.return_value = {"parents": 1, "passages": 1}
    store.write_groups.return_value = [second.id]
    encoder.chunks.side_effect = lambda doc: [Chunk(doc.id, doc.text, [1, 2])]
    encoder.encode_chunks.return_value = [[0.1], [0.2]]
    result = ingest_passages(store, encoder, [first, second])
    assert result["parents_written"] == result["passages_written"] == result["failed"] == 1
    assert result["failed_ids"] == [second.id]
    assert [version for _, version, _ in store.write_groups.call_args.args[0]] == [6, 6]


def test_query_analysis_subsets_and_seeded_ci():
    index = Mock()
    index.lookup_many.return_value = {
        "a": {"_source": {"embedding_truncated": True}},
        "b": {"_source": {"embedding_truncated": False}},
    }
    truth = [
        ("1", {"a": 1}),
        ("2", {"b": 1}),
        ("3", {"a": 1, "b": 1}),
        ("4", {"unknown": 1}),
        ("5", {"a": 0}),
    ]
    groups = dict(relevant_groups(index, truth))
    assert list(groups.values()) == [
        "all_truncated",
        "none_truncated",
        "mixed",
        "unknown_document",
        "no_positive_judgments",
    ]
    before = [{"query_id": key, "metrics": {"ndcg@10": 0.5}} for key in groups]
    after = [
        {"query_id": key, "metrics": {"ndcg@10": v}}
        for key, v in zip(groups, [0.6, 0.4, 0.5, 0.5, 0.5], strict=True)
    ]
    rows = {
        "semantic": before,
        "hybrid": before,
        "passage_semantic": after,
        "passage_hybrid": after,
    }
    result = compare(rows, groups)
    assert result == compare(rows, groups)
    semantic = result["modes"]["semantic"]
    assert semantic["improved"] == semantic["degraded"] == 1
    assert semantic["unchanged"] == 3 and semantic["mean_delta"] == pytest.approx(0)
    assert semantic["by_truncation"]["all_truncated"]["mean_delta"] == pytest.approx(0.1)
    assert semantic["ci95"][0] < 0 < semantic["ci95"][1]


def test_nested_query_uses_filters_and_bounded_parent_pool():
    from semanticpulse.elastic import ElasticIndex
    from semanticpulse.models import Filters
    from semanticpulse.passages import PassageIndex

    settings = Settings(passage_index="passages", passage_ann_candidates=60)
    client = Mock()
    index = ElasticIndex(settings, client=client)
    store = PassageIndex(index)
    client.search.return_value = {"hits": {"hits": [_hit("a", 0.9)]}, "took": 5}
    client.mget.return_value = {
        "docs": [
            {
                "_id": "a",
                "found": True,
                "_source": {"record_hash": "current"},
            }
        ]
    }
    filters = Filters(dataset="sample", tag="cool", published_to="2026-01-01")
    results, elapsed = store.retrieve([0.2], filters, 50)
    assert elapsed == 5 and results[0]["best_passage"]["id"] == "p-a"
    kwargs = client.search.call_args.kwargs
    assert kwargs["knn"]["k"] == kwargs["size"] == kwargs["knn"]["num_candidates"] == 60
    assert kwargs["knn"]["filter"] == filters.elastic()
    assert kwargs["knn"]["inner_hits"]["size"] == 1
    assert kwargs["source"] is False
    assert client.mget.call_args.kwargs["index"] == index.name
    assert client.mget.call_args.kwargs["source_excludes"] == ["embedding"]


def test_passage_settings_prevent_invalid_index_budget_and_pool():
    with pytest.raises(ValueError, match="must differ"):
        Settings(passage_index="same", elasticsearch_index="same")
    with pytest.raises(ValueError, match="one quarter"):
        Settings(passage_size=64, passage_overlap=17)
    with pytest.raises(ValueError, match="must cover"):
        Settings(passage_index="passages", passage_ann_candidates=49)
