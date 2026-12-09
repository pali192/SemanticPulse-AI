import hashlib
import io
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from semanticpulse import cli
from semanticpulse.config import Settings
from semanticpulse.evaluate import evaluate, load_queries, metrics, persist
from semanticpulse.ingest import document_id
from semanticpulse.models import Mode

SAMPLE = Path("datasets/sample")


def test_evaluate_shared_queries_disabled_cache_and_output(tmp_path):
    search = Mock()
    search.settings = Settings(evaluation_path=tmp_path / "latest.json")
    search.index.count.return_value = 8
    search.index.name = "docs"
    search.index.version.return_value = "8.19"
    search.index.snapshot.return_value = ("id", 8, 8, 0, 7)
    search.index.storage_bytes.return_value = 100
    store = search.passages
    store.name = "passages"
    store.snapshot.return_value = ("id-p", 17, 8, 0, 6)
    store.profile.return_value = {"parents": 8, "passages": 9}
    store.storage_bytes.return_value = 200
    search.index.lookup_many.return_value = {
        document_id("sample", "s5"): {
            "_source": {"embedding_truncated": True, "dataset": "sample"}
        },
    }
    result = Mock(latency_ms=1.5, elasticsearch_took_ms=1)
    result.results = [Mock(id=document_id("sample", "s5"))]
    search.search.return_value = result
    output = tmp_path / "comparison.json"
    detail = tmp_path / "per-query.json"
    artifact = evaluate(
        search,
        SAMPLE,
        "sample",
        "test",
        1,
        comparison=True,
        output=output,
        per_query=detail,
    )
    assert artifact["split_queries"] == 3 and artifact["queries"] == 1
    assert artifact["modes"]["keyword"]["metrics"]["precision@10"] == 0.1
    assert artifact["modes"]["passage_semantic"]["p95_ms"] == 1.5
    assert artifact["paired_comparison"]["modes"]["hybrid"]["unchanged"] == 1
    assert artifact["document_store_bytes"] == 100
    assert json.loads(detail.read_text())["query_groups"] == {"q1": "all_truncated"}
    assert search.search.call_count == 10
    assert all(
        call.args[0].top_k == 10 and not call.kwargs["cache"]
        for call in search.search.call_args_list
    )
    assert [call.args[0].mode for call in search.search.call_args_list[::2]] == [
        Mode.KEYWORD,
        Mode.SEMANTIC,
        Mode.HYBRID,
        Mode.SEMANTIC,
        Mode.HYBRID,
    ]
    with pytest.raises(ValueError, match="already exists"):
        evaluate(search, SAMPLE, "sample", "test", None, output=output)
    with pytest.raises(ValueError, match="separate"):
        evaluate(search, SAMPLE, "sample", "test", None, per_query=detail)
    search.index.snapshot.side_effect = [(1,), (2,)]
    with pytest.raises(ValueError, match="changed during evaluation"):
        evaluate(search, SAMPLE, "sample", "test", 1)
    assert not search.settings.evaluation_path.exists()


def test_qrels_reject_conflicts_and_unjudged_results_at_cutoff(tmp_path):
    queries = tmp_path / "queries.jsonl"
    queries.write_text('{"_id": "test", "text": "query"}\n')
    qrels = tmp_path / "qrels"
    qrels.mkdir()
    path = qrels / "test.tsv"
    path.write_text("query-id\tcorpus-id\tscore\ntest\tgood\t1\ntest\tgood\t2\n")
    with pytest.raises(ValueError, match="Conflicting"):
        load_queries(tmp_path, "test", "sample")
    result = metrics(["missing", "missing", "good", "better"], {"good": 1, "better": 2}, 2)
    assert result["precision"] == result["recall"] == result["mrr"] == 0.5


def test_persist_write_once_and_existing_file_safe(tmp_path):
    path = tmp_path / "result.json"
    persist(path, {"value": 1}, replace=False)
    with pytest.raises(FileExistsError):
        persist(path, {"value": 2}, replace=False)
    assert json.loads(path.read_text()) == {"value": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_dataset_download_checksum_and_allowlisted_extraction(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("scifact/corpus.jsonl", "{}\n")
        archive.writestr("../outside", "ignored")
    payload = buffer.getvalue()
    response = Mock()
    response.iter_bytes.return_value = [payload]
    monkeypatch.setattr(cli.httpx, "stream", lambda *args, **kwargs: nullcontext(response))
    monkeypatch.setattr(
        cli,
        "BEIR_ARCHIVE",
        {
            "url": "https://example.invalid/scifact.zip",
            "md5": "wrong",
            "files": ["corpus.jsonl"],
        },
    )
    dest = tmp_path / "dataset"
    with pytest.raises(ValueError, match="checksum"):
        cli.download_scifact(dest)
    assert not dest.exists()
    cli.BEIR_ARCHIVE["md5"] = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    cli.download_scifact(dest)
    assert (dest / "corpus.jsonl").read_text() == "{}\n"
    assert not (tmp_path / "outside").exists()
    with pytest.raises(ValueError, match="already exists"):
        cli.download_scifact(dest)


def test_cli_dispatches_comparison_and_closes_client(tmp_path, monkeypatch):
    index = Mock()
    evaluator = Mock(return_value={"queries": 3})
    monkeypatch.setattr(cli, "ElasticIndex", lambda _: index)
    monkeypatch.setattr(cli, "evaluate", evaluator)
    output = tmp_path / "run.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "semanticpulse",
            "evaluate",
            str(SAMPLE),
            "--dataset",
            "sample",
            "--split",
            "train",
            "--compare-passages",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert evaluator.call_args.kwargs["comparison"] is True
    assert evaluator.call_args.kwargs["output"] == output
    assert evaluator.call_args.args[3] == "train"
    index.client.close.assert_called_once()


@pytest.mark.parametrize("comparison", [False, True])
def test_same_count_corpus_with_substituted_relevant_document_fails_before_warmup(
    tmp_path, comparison
):
    search = Mock()
    search.settings = Settings(evaluation_path=tmp_path / "latest.json")
    search.index.count.return_value = 8
    search.index.snapshot.return_value = ("sample-uuid", 8, 8, 0, 7)
    key = document_id("sample", "s5")
    search.index.lookup_many.return_value = {}
    detail = tmp_path / "per-query.json"
    with pytest.raises(ValueError, match=f"Missing 1 positively judged documents.*{key}"):
        evaluate(search, SAMPLE, "sample", "test", 1, per_query=detail, comparison=comparison)
    search.index.lookup_many.assert_called_once_with([key], ["dataset"], realtime=False)
    search.search.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_preflight_batches_positive_ids_and_rejects_wrong_dataset():
    from semanticpulse.evaluate import verify_positive_qrels

    index = Mock()
    required = {document_id("sample", str(i)): 1 for i in range(129)}
    ignored = document_id("sample", "nonpositive")
    rows = [("1", {**required, ignored: 0}), ("2", {ignored: 0})]
    index.lookup_many.side_effect = lambda keys, _, **kw: {
        key: {"_source": {"dataset": "sample"}} for key in keys
    }
    assert verify_positive_qrels(index, "sample", rows) == 129
    assert [len(call.args[0]) for call in index.lookup_many.call_args_list] == [128, 1]
    assert all(ignored not in call.args[0] for call in index.lookup_many.call_args_list)
    index.lookup_many.reset_mock()
    assert verify_positive_qrels(index, "sample", rows[1:]) == 0
    index.lookup_many.assert_not_called()
    index.lookup_many.side_effect = None
    key = next(iter(required))
    index.lookup_many.return_value = {key: {"_source": {"dataset": "different"}}}
    with pytest.raises(ValueError, match="Missing 1 positively judged"):
        verify_positive_qrels(index, "sample", [("1", {key: 1})])
