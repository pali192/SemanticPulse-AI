import os
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from semanticpulse.config import Settings, Unavailable
from semanticpulse.elastic import ElasticIndex
from semanticpulse.embedding import MiniLM
from semanticpulse.evaluate import evaluate
from semanticpulse.ingest import document_id, ingest
from semanticpulse.main import create_app
from semanticpulse.models import Filters, Mode, SearchRequest
from semanticpulse.search import SearchService

pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(
        os.getenv("RUN_REAL") != "1", reason="requires Elasticsearch and model cache"
    ),
]


def test_real_retrieval_ingest_readiness_and_evaluation(tmp_path):
    settings = Settings(
        elasticsearch_index=f"semanticpulse-test-{uuid4().hex}",
        evaluation_path=tmp_path / "latest.json",
    )
    index = ElasticIndex(settings)
    model = MiniLM(settings)
    corpus = Path("datasets/sample")
    try:
        index.initialize()
        first = ingest(index, model, corpus / "corpus.jsonl", "sample")
        again = ingest(index, model, corpus / "corpus.jsonl", "sample")
        assert first["indexed"] == again["unchanged"] == index.count() == 8
        assert again["indexed"] == 0
        search = SearchService(settings, index, model)
        doc_id = document_id("sample", "s2")
        for mode in Mode:
            query = SearchRequest(
                query="What keeps streets cooler?",
                mode=mode,
                filters=Filters(dataset="sample", tag="climate"),
                top_k=3,
            )
            response = search.search(query)
            assert response.results[0].id == doc_id
            assert all(
                result.dataset == "sample" and "climate" in result.tags
                for result in response.results
            )
            assert search.search(query).cache_status == "hit"
        # Filesystem and Elasticsearch integration, with real embeddings used by all modes.
        results = evaluate(search, corpus, "sample", "test", None)
        assert results["queries"] == 3 and settings.evaluation_path.is_file()
        assert set(results["modes"]) == set(Mode)
        mismatch = ElasticIndex(settings.model_copy(update={"embedding_dims": 383}), index.client)
        with pytest.raises(Unavailable, match="Incompatible"):
            mismatch.validate()
        mismatch = ElasticIndex(
            settings.model_copy(update={"embedding_revision": "a" * 40}), index.client
        )
        with pytest.raises(Unavailable, match="Incompatible"):
            mismatch.validate()
        with TestClient(create_app(settings, ElasticIndex(settings), model)) as http:
            assert http.get("/api/v1/ready").status_code == 200
            assert http.get(f"/api/v1/documents/{doc_id}").status_code == 200
            assert http.get("/api/v1/evaluation/latest").json()["evaluation"]["documents"] == 8
    finally:
        index.client.indices.delete(index=index.name, ignore_unavailable=True)
        index.client.close()


def test_real_passage_lifecycle(tmp_path):
    import json

    from semanticpulse.ingest import plan
    from semanticpulse.passages import PassageIndex, ingest_passages

    identity = uuid4().hex
    settings = Settings(
        elasticsearch_index=f"semanticpulse-test-{identity}",
        passage_index=f"semanticpulse-test-p-{identity}",
        passage_size=96,
        passage_overlap=12,
        evaluation_path=tmp_path / "passage-eval.json",
    )
    index = ElasticIndex(settings)
    model = MiniLM(settings)
    store = PassageIndex(index)
    sample = Path("datasets/sample")
    rows = [json.loads(line) for line in (sample / "corpus.jsonl").read_text().splitlines()]
    rows[1]["text"] = ("The pond has water reeds birds. " * 55) + rows[1]["text"]
    corpus = tmp_path / "corpus.jsonl"

    def write_corpus():
        corpus.write_text("\n".join(map(json.dumps, rows)))

    write_corpus()
    try:
        index.initialize()
        store.initialize()
        ingest(index, model, corpus, "sample")
        docs, _ = plan(corpus, "sample", None, settings.model_id)
        first = ingest_passages(store, model, docs)
        again = ingest_passages(store, model, docs)
        assert first["passages"] > 8 and first["max_tokens"] <= 96
        assert first["parents_written"] == again["parents_unchanged"] == 8
        assert again["passages_written"] == 0
        search = SearchService(settings, index, model)
        key = document_id("sample", "s2")
        query = SearchRequest(
            query="What keeps streets cooler?",
            mode=Mode.SEMANTIC,
            filters=Filters(dataset="sample", tag="climate"),
            top_k=3,
        )
        result = search.search(query)
        assert result.semantic_indexing == "passage"
        assert len(result.results) == len({row.id for row in result.results}) == 3
        assert result.results[0].id == key
        best = result.results[0].best_passage
        assert best and best.token_count <= 96
        stored = store.client.get(index=store.name, id=key)["_source"]["passages"]
        assert any("surface temperatures" in row["text"] for row in stored)
        query_vector = model.encode([query.query])[0][0]
        scores = {
            row["id"]: (1 + sum(a * b for a, b in zip(row["embedding"], query_vector, strict=True)))
            / 2
            for row in stored
        }
        assert scores[best.id] == pytest.approx(max(scores.values()), abs=1e-5)
        assert search.search(query).cache_status == "hit"
        original_mappings = store.mapping
        mismatch_config = settings.model_copy(update={"passage_overlap": 1})
        mismatch = PassageIndex(ElasticIndex(mismatch_config, index.client))
        with pytest.raises(Unavailable, match="Incompatible"):
            mismatch.validate()
        baseline = search.search(query, passages=False)
        assert baseline.semantic_indexing == "document" and baseline.results[0].best_passage is None

        rows[1]["text"] = "Shaded pavement stays cooler under city trees."
        write_corpus()
        assert ingest(index, model, corpus, "sample")["indexed"] == 1
        stale = search.search(query)
        assert stale.cache_status == "miss" and key not in [row.id for row in stale.results]
        with pytest.raises(ValueError, match="stale"):
            store.verify_coverage(Filters(dataset="sample"), 8)
        updated_docs, _ = plan(corpus, "sample", None, settings.model_id)
        changed = ingest_passages(store, model, updated_docs)
        assert changed["parents_written"] == 1 and changed["passages"] < first["passages"]
        source = store.client.get(index=store.name, id=key)["_source"]
        assert len(source["passages"]) == 1 and source["passages"][0]["id"] != best.id
        assert store.mapping == original_mappings
        assert search.search(query).cache_status == "miss"

        result_file = tmp_path / "results.json"
        per_query = tmp_path / "queries.json"
        summary = evaluate(
            search,
            sample,
            "sample",
            "test",
            None,
            comparison=True,
            output=result_file,
            per_query=per_query,
        )
        assert len(summary["modes"]) == 5
        assert len(json.loads(per_query.read_text())["modes"]["passage_hybrid"]) == 3
        with TestClient(create_app(settings, ElasticIndex(settings), model)) as http:
            assert http.get("/api/v1/ready").status_code == 200
            assert http.get("/api/v1/stats").json()["passage"]["parents"] == 8
            hybrid = http.post("/api/v1/search", json={"query": query.query})
            assert hybrid.json()["semantic_indexing"] == "passage"
            assert any(row["best_passage"] for row in hybrid.json()["results"])
    finally:
        index.client.indices.delete(index=[index.name, store.name], ignore_unavailable=True)
        index.client.close()


def test_real_passage_uuid_recovery_and_preflight(tmp_path):
    import json

    from semanticpulse.ingest import plan
    from semanticpulse.passages import PassageIndex, ingest_passages

    identity = uuid4().hex
    settings = Settings(
        elasticsearch_index=f"semanticpulse-test-parent-{identity}",
        passage_index=f"semanticpulse-test-old-{identity}",
        evaluation_path=tmp_path / "must-not-exist.json",
    )
    index = ElasticIndex(settings)
    model = MiniLM(settings)
    old = PassageIndex(index)
    legacy_name = f"semanticpulse-test-legacy-{identity}"
    new_settings = settings.model_copy(
        update={"passage_index": f"semanticpulse-test-new-{identity}"}
    )
    replacement = PassageIndex(ElasticIndex(new_settings, index.client))
    sample = Path("datasets/sample")
    original = sample / "corpus.jsonl"
    try:
        index.initialize()
        model.validate_passage_size()
        old.initialize()
        old_uuid = index.uuid()
        ingest(index, model, original, "sample")
        docs, _ = plan(original, "sample", None, settings.model_id)
        ingest_passages(old, model, docs)
        key = document_id("sample", "s2")
        old_version = index.client.get(index=old.name, id=key)["_version"]

        legacy_mapping = old.mapping_for(old_uuid)
        legacy_mapping["_meta"].pop("parent_uuid")
        index.client.indices.create(index=legacy_name, mappings=legacy_mapping)
        legacy_settings = settings.model_copy(update={"passage_index": legacy_name})
        legacy = PassageIndex(ElasticIndex(legacy_settings, index.client))
        with pytest.raises(Unavailable, match="legacy.*fresh versioned name"):
            legacy.validate()

        index.client.indices.delete(index=index.name)
        index.initialize()
        assert old_uuid != index.uuid()
        rows = [json.loads(line) for line in original.read_text().splitlines()]
        changed = rows.pop(1)
        changed["title"] = "Arctic terns migrate past sandstone cliffs"
        changed["text"] = "Arctic terns migrate past sandstone cliffs every autumn."
        # Same count, but remove a different positively judged ID.
        rows[3]["original_id"] = "unjudged-replacement"
        corpus = tmp_path / "recreated.jsonl"
        corpus.write_text("\n".join(map(json.dumps, [changed, *rows])))
        ingest(index, model, corpus, "sample")
        assert index.count() == 8
        current = index.lookup_many([key], ["record_hash"])[key]
        assert current["_seq_no"] == 0 and current["_seq_no"] + 1 < old_version
        updated, _ = plan(corpus, "sample", None, settings.model_id)
        with pytest.raises(Unavailable, match="different parent UUID.*fresh versioned name"):
            ingest_passages(old, model, updated)
        with pytest.raises(Unavailable, match="different parent UUID"):
            old.write_groups([(key, 1, {})], parent_uuid=old_uuid)
        assert index.client.get(index=old.name, id=key)["_version"] == old_version

        query = SearchRequest(query=changed["title"], mode=Mode.SEMANTIC, top_k=1)
        search = SearchService(settings, index, model)
        with pytest.raises(Unavailable, match="fresh versioned name"):
            search.search(query)
        assert search.search(query, passages=False).results[0].id == key
        with TestClient(create_app(settings, ElasticIndex(settings), model)) as http:
            assert http.get("/api/v1/ready").status_code == 503
            assert (
                http.post(
                    "/api/v1/search", json={"query": changed["title"], "mode": "keyword"}
                ).status_code
                == 200
            )

        with pytest.raises(ValueError, match="Missing 1 positively judged"):
            evaluate(search, sample, "sample", "test", None)
        assert not settings.evaluation_path.exists()

        replacement.initialize()
        assert replacement.validate_parent() == index.uuid()
        assert ingest_passages(replacement, model, updated)["parents_written"] == 8
        assert ingest_passages(replacement, model, updated)["parents_unchanged"] == 8
        recovered = SearchService(new_settings, replacement.parents, model).search(query)
        assert recovered.results[0].id == key
        assert recovered.results[0].best_passage.text == changed["text"]
        invalid = new_settings.model_copy(update={"passage_size": 257})
        invalid_model = MiniLM(invalid)
        with TestClient(create_app(invalid, ElasticIndex(invalid), invalid_model)) as http:
            failed = http.get("/api/v1/ready")
            assert failed.status_code == 503
            assert "257" in failed.json()["detail"] and "256" in failed.json()["detail"]
    finally:
        index.client.indices.delete(
            index=[index.name, old.name, legacy_name, replacement.name], ignore_unavailable=True
        )
        index.client.close()
