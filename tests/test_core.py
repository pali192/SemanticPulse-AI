import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from semanticpulse.config import Settings
from semanticpulse.evaluate import load_queries, metrics
from semanticpulse.ingest import digest, document_id, normalize, plan
from semanticpulse.models import Filters, Mode, SearchRequest
from semanticpulse.providers import (
    NO_EVIDENCE,
    AnthropicProvider,
    OpenAIProvider,
    ProviderFailure,
    context,
    provider_for,
    validate_answer,
)
from semanticpulse.search import TTLCache, rank_hits

SAMPLE = Path("datasets/sample")


def test_settings_and_requests():
    with pytest.raises(ValidationError):
        Settings(search_max_top_k=5)
    with pytest.raises(ValidationError):
        Settings(elasticsearch_url="http://user:pass@localhost:9200")
    with pytest.raises(ValidationError):
        Settings(elasticsearch_username="a")
    for query in ("  ", "x" * 501, None):
        with pytest.raises(ValidationError):
            SearchRequest(query=query)
    with pytest.raises(ValidationError):
        SearchRequest(query="x", top_k=True)
    with pytest.raises(ValidationError):
        Filters(published_from="2025-01-02", published_to="2025-01-01")
    assert Filters(dataset="sample", tag="water", published_from="2024-01-01").elastic() == [
        {"term": {"dataset": "sample"}},
        {"term": {"tags": "water"}},
        {"range": {"published": {"gte": "2024-01-01"}}},
    ]


def test_normalization_and_hashes():
    assert normalize("  cafe\u0301\t y \n") == "café y"
    assert digest(["x", "y"]) != digest(["xy"])
    assert document_id("a", "1") != document_id("b", "1")
    assert document_id("a", "1", "hash") == document_id("a", "1", "changed")
    assert document_id("a", None, "hash") != document_id("a", None, "changed")


def test_dedup_validation_and_metadata(tmp_path):
    path = tmp_path / "corpus.jsonl"
    record = {"original_id": "1", "title": " A ", "text": "ab   cd", "source": "Fixture"}
    path.write_text("\n".join(map(json.dumps, [record, {**record, "text": "ab cd"}])))
    docs, duplicates = plan(path, "example", None, "model")
    assert duplicates == 1
    assert docs[0].text == "ab cd" and docs[0].title == "A"
    assert docs[0].source_url is None and docs[0].published is None and docs[0].tags == []
    path.write_text("\n".join(map(json.dumps, [record, {**record, "text": "different"}])))
    with pytest.raises(ValueError, match="conflicts"):
        plan(path, "example", None, "model")
    path.write_text(json.dumps({**record, "source_url": "javascript:alert(1)"}))
    with pytest.raises(ValueError, match="invalid document fields"):
        plan(path, "example", None, "model")


def test_rrf_overlap_single_branch_duplicates_and_tie():
    def hit(doc):
        return {"_id": doc, "_score": 99}

    ranked = rank_hits(
        [hit("b"), hit("both"), hit("both")], [hit("a"), hit("both")], Mode.HYBRID, 60
    )
    assert [row[0]["_id"] for row in ranked] == ["both", "a", "b"]
    assert ranked[0][1] == pytest.approx(2 / 62)
    assert ranked[0][2:] == (2, 2)
    assert ranked[-1][2:] == (1, None)


def test_ttl_expiration_and_lru():
    now = [0]
    cache = TTLCache(2, 5, lambda: now[0])
    cache.put(("a",), [1])
    cache.put(("b",), [2])
    assert cache.get(("a",)) == [1]
    cache.put(("c",), [3])
    assert cache.get(("b",)) is None
    now[0] = 5
    assert cache.get(("a",)) is None
    assert cache.stats() == {"hits": 1, "misses": 2, "entries": 1}


def test_metrics_against_hand_worked_example():
    result = metrics(["irrelevant", "weak", "weak", "strong"], {"weak": 1, "strong": 3}, 3)
    assert result == pytest.approx(
        {
            "precision": 2 / 3,
            "recall": 1.0,
            "mrr": 0.5,
            "ndcg": (1 / 1.584962500721156 + 7 / 2) / (7 + 1 / 1.584962500721156),
        }
    )
    assert all(value == 0 for value in metrics([], {"doc": 2}, 10).values())
    assert all(value == 0 for value in metrics(["doc"], {"doc": 0}, 5).values())
    queries, qrels = load_queries(SAMPLE, "test", "sample")
    assert len(queries) == len(qrels) == 3
    assert qrels[0] == ("q1", {document_id("sample", "s5"): 1})


def test_provider_config_context_and_citations():
    status, provider = provider_for(Settings())
    assert not status.ready and not status.enabled
    assert not provider_for(Settings(llm_enabled=True, llm_provider="openai"))[0].ready
    docs, _ = plan(SAMPLE / "corpus.jsonl", "sample", None, "test")
    prompt, sources = context("query", docs)
    assert len(json.loads(prompt)["sources"]) == 5
    key = docs[0].id[:16]
    assert (
        validate_answer(f"Text [S:{key}] repeated [S:{key}]", sources).citations[0].document_id
        == docs[0].id
    )
    assert validate_answer(NO_EVIDENCE, {}).citations == []
    for invalid in ("No citation", f"[S:{key}] [S:bad]"):
        with pytest.raises(ProviderFailure):
            validate_answer(invalid, sources)


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_sdk_adapters(name):
    pytest.importorskip(name)
    settings = Settings(
        openai_api_key="test-key",
        openai_model="test-model",
        anthropic_api_key="test-key",
        anthropic_model="test-model",
        llm_timeout_seconds=8,
        llm_max_output_tokens=90,
    )
    with patch("openai.OpenAI" if name == "openai" else "anthropic.Anthropic") as sdk:
        client = sdk.return_value.__enter__.return_value
        if name == "openai":
            client.responses.create.return_value = Mock(status="completed", output_text="text")
            adapter = OpenAIProvider(settings)
            arguments = {"input": "prompt", "max_output_tokens": 90, "store": False}
            call = client.responses.create
        else:
            client.messages.create.return_value = Mock(
                stop_reason="end_turn", content=[Mock(type="text", text="text"), Mock(type="other")]
            )
            adapter = AnthropicProvider(settings)
            arguments = {"messages": [{"role": "user", "content": "prompt"}], "max_tokens": 90}
            call = client.messages.create
        assert adapter.generate("prompt") == "text"
        sdk.assert_called_once_with(api_key="test-key", timeout=8, max_retries=0)
        assert call.call_args.kwargs["model"] == "test-model"
        for key, value in arguments.items():
            assert call.call_args.kwargs[key] == value
