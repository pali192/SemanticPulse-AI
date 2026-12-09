from pathlib import Path
from unittest.mock import Mock

from elastic_transport import ConnectionError
from fastapi.testclient import TestClient

from semanticpulse.config import Settings, Unavailable
from semanticpulse.elastic import ElasticIndex
from semanticpulse.ingest import ingest, plan
from semanticpulse.main import create_app
from semanticpulse.models import Filters, SearchRequest
from semanticpulse.search import SearchService

CORPUS = Path("datasets/sample/corpus.jsonl")


def _fixtures():
    settings = Settings(search_cache_enabled=True)
    client = Mock()
    index = ElasticIndex(settings, client=client)
    client.indices.get_mapping.return_value = {index.name: {"mappings": index.mapping}}
    client.indices.stats.return_value = {
        "indices": {
            index.name: {
                "uuid": "v1",
                "primaries": {
                    "docs": {"count": 1},
                    "indexing": {"index_total": 1, "delete_total": 0},
                    "refresh": {"total": 5},
                },
            }
        }
    }
    doc, *_ = plan(CORPUS, "sample", None, settings.model_id)[0]
    hit = {"_id": doc.id, "_source": doc.model_dump(mode="json"), "_score": 0.8}
    client.search.return_value = {"hits": {"hits": [hit]}, "took": 5}
    embedder = Mock()
    embedder.encode.side_effect = lambda texts: ([[1.0, 0.0] for _ in texts], [False] * len(texts))
    embedder.loaded = True
    return settings, client, index, embedder, doc


def test_search_filters_request_and_cache_generation():
    settings, client, index, embedder, _ = _fixtures()
    search = SearchService(settings, index, embedder)
    request = SearchRequest(query="reed", filters=Filters(dataset="sample", tag="water"))
    result = search.search(request)
    assert result.count == 1 and result.score_type == "RRF" and result.elasticsearch_took_ms == 10
    keyword, semantic = [call.kwargs for call in client.search.call_args_list]
    assert keyword["query"]["bool"]["filter"] == semantic["knn"]["filter"]
    assert keyword["query"]["bool"]["must"][0]["multi_match"]["fields"] == ["title^2", "text"]
    assert semantic["knn"]["k"] == settings.search_candidates
    assert semantic["knn"]["query_vector"] == [1.0, 0.0]
    assert search.search(request).cache_status == "hit"
    index_snapshot = client.indices.stats.return_value["indices"][index.name]
    index_snapshot["primaries"]["refresh"]["total"] += 1
    assert search.search(request).cache_status == "miss"
    assert search.search(request.model_copy(update={"top_k": 2})).cache_status == "miss"
    assert search.search(request, cache=False).cache_status == "disabled"
    assert embedder.encode.call_count == 4


def test_bulk_partial_and_retry():
    _, client, index, embedder, _ = _fixtures()
    docs, _ = plan(CORPUS, "sample", None, index.settings.model_id)
    client.mget.return_value = {"docs": []}
    client.bulk.return_value = {
        "items": [
            {"index": {"status": 201 if i else 400, "_id": doc.id}} for i, doc in enumerate(docs)
        ]
    }
    first = ingest(index, embedder, CORPUS, "sample")
    assert first["failed_ids"] == [docs[0].id] and first["indexed"] == 7
    assert client.bulk.call_args.kwargs["refresh"] == "wait_for"
    assert len(client.bulk.call_args.kwargs["operations"]) == 16
    client.mget.return_value = {
        "docs": [
            {"found": True, "_id": doc.id, "_source": {"record_hash": doc.record_hash}}
            for doc in docs[1:]
        ]
    }
    client.bulk.return_value = {"items": [{"index": {"status": 201, "_id": docs[0].id}}]}
    second = ingest(index, embedder, CORPUS, "sample")
    assert second["indexed"] == 1 and second["unchanged"] == 7


def test_rest_success_validation_disabled_and_dependencies(tmp_path):
    settings, client, index, embedder, doc = _fixtures()
    settings.evaluation_path = tmp_path / "eval.json"
    app = create_app(settings, index, embedder)
    client.options.return_value.get.return_value = {"_source": doc.model_dump(mode="json")}
    client.info.return_value = {"version": {"number": "8.19.26"}}
    client.count.return_value = {"count": 1}
    with TestClient(app) as http:
        assert http.get("/api/v1/health").json() == {"status": "ok"}
        assert http.get("/api/v1/ready").status_code == 200
        assert http.get("/api/v1/stats").json()["documents"] == 1
        html = http.get("/")
        assert html.status_code == 200 and "Content-Security-Policy" in html.headers
        assert http.get("/static/app.js").status_code == 200
        assert http.get("/api/v1/evaluation/latest").json()["available"] is False
        settings.evaluation_path.write_text('{"modes":{"keyword":{}}}')
        assert http.get("/api/v1/evaluation/latest").json()["available"] is True
        assert not http.get("/api/v1/providers/status").json()["ready"]
        assert http.post("/api/v1/answer", json={"query": "reed"}).status_code == 503
        assert http.post("/api/v1/search", json={"query": "   "}).status_code == 422
        assert http.post("/api/v1/search", json={"query": "s" * 20_000}).status_code == 413
        found = http.post("/api/v1/search", json={"query": "reed", "mode": "keyword"})
        assert found.status_code == 200 and found.json()["results"][0]["id"] == doc.id
        assert http.get(f"/api/v1/documents/{doc.id}").json()["title"] == doc.title
        client.options.return_value.get.return_value = {"found": False}
        assert http.get(f"/api/v1/documents/{doc.id}").status_code == 404
        embedder.load.side_effect = Unavailable("The model cache is missing.")
        assert http.get("/api/v1/ready").status_code == 503
        client.indices.get_mapping.side_effect = ConnectionError("network secret")
        failed = http.post("/api/v1/search", json={"query": "reed"})
        assert failed.status_code == 503 and "network secret" not in failed.text
        assert http.get("/api/v1/health").status_code == 200


def test_grounded_answer_only_on_explicit_request(monkeypatch):
    from semanticpulse import main
    from semanticpulse.providers import Status

    settings, client, index, embedder, doc = _fixtures()
    provider = Mock()
    provider.generate.return_value = f"An answer [S:{doc.id[:16]}]"
    monkeypatch.setattr(
        main,
        "provider_for",
        lambda _: (Status(enabled=True, provider="openai", ready=True, message="Ready"), provider),
    )
    client.options.return_value.get.return_value = {"_source": doc.model_dump(mode="json")}
    with TestClient(create_app(settings, index, embedder)) as http:
        request = {"query": "reed", "mode": "keyword"}
        assert http.post("/api/v1/search", json=request).status_code == 200
        provider.generate.assert_not_called()
        answer = http.post("/api/v1/answer", json=request)
        assert answer.status_code == 200
        assert answer.json()["citations"][0]["document_id"] == doc.id
        assert doc.text in provider.generate.call_args.args[0]
        provider.generate.return_value = "Unknown source [S:bogus]"
        assert http.post("/api/v1/answer", json=request).status_code == 502


def test_passage_cache_tracks_both_indices_and_api_dependency_failures():
    from semanticpulse.passages import PassageIndex

    settings, client, index, embedder, doc = _fixtures()
    settings.passage_index = "passages-test"
    store = PassageIndex(index)
    client.indices.get_settings.return_value = {index.name: {"settings": {"index.uuid": "v1"}}}
    client.indices.get_mapping.side_effect = lambda *, index: {
        index: {"mappings": store.mapping if index == store.name else store.parents.mapping}
    }
    default_stats = client.indices.stats.return_value["indices"][index.name]
    passages_stats = {
        **default_stats,
        "uuid": "v2",
        "primaries": {**default_stats["primaries"], "refresh": {"total": 1}},
    }
    client.indices.stats.return_value["indices"][store.name] = passages_stats
    source = doc.model_dump(mode="json")
    client.mget.return_value = {"docs": [{"_id": doc.id, "found": True, "_source": source}]}

    def respond(**kwargs):
        if kwargs["index"] == store.name and "knn" in kwargs:
            inner = {"_source": {"id": "p1", "text": "best passage", "token_count": 8}}
            return {
                "hits": {
                    "hits": [
                        {
                            "_id": doc.id,
                            "_score": 0.7,
                            "fields": {"record_hash": [doc.record_hash]},
                            "inner_hits": {"best_passage": {"hits": {"hits": [inner]}}},
                        }
                    ]
                },
                "took": 5,
            }
        if kwargs["index"] == store.name:
            return {
                "hits": {"total": {"value": 1}},
                "aggregations": {
                    key: {"value": val}
                    for key, val in {
                        "passages": 2,
                        "tokens": 120,
                        "min_tokens": 40,
                        "max_tokens": 80,
                    }.items()
                },
            }
        return {"hits": {"hits": [{"_id": doc.id, "_source": source, "_score": 0.8}]}, "took": 4}

    client.search.side_effect = respond
    client.count.return_value = {"count": 1}
    client.info.return_value = {"version": {"number": "8.19.26"}}
    payload = {"query": "reed", "mode": "hybrid"}
    with TestClient(create_app(settings, index, embedder)) as http:
        first = http.post("/api/v1/search", json=payload).json()
        assert first["results"][0]["best_passage"]["id"] == "p1"
        assert "parent_record_hash" not in first["results"][0]["best_passage"]
        assert http.get("/api/v1/ready").status_code == 200
        embedder.validate_passage_size.side_effect = Unavailable(
            "PASSAGE_SIZE=257 exceeds the embedding model limit of 256 total tokens."
        )
        invalid = http.get("/api/v1/ready")
        assert invalid.status_code == 503 and "257" in invalid.json()["detail"]
        embedder.validate_passage_size.side_effect = None
        assert http.post("/api/v1/search", json=payload).json()["cache_status"] == "hit"
        passages_stats["primaries"]["refresh"]["total"] += 1
        assert http.post("/api/v1/search", json=payload).json()["cache_status"] == "miss"
        assert http.get("/api/v1/stats").json()["passage"]["passages"] == 2

        def missing(*, index):
            if index == store.name:
                raise ConnectionError("Do not expose transport details")
            return {index: {"mappings": store.parents.mapping}}

        client.indices.get_mapping.side_effect = missing
        assert http.get("/api/v1/ready").status_code == 503
        assert http.get("/api/v1/health").status_code == 200
        assert http.post("/api/v1/search", json=payload).status_code == 503
        assert http.post("/api/v1/search", json={**payload, "mode": "keyword"}).status_code == 200
        assert http.get("/api/v1/stats").json()["passage"]["status"] == "missing or incompatible"
