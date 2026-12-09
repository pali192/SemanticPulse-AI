from __future__ import annotations

import hashlib
import json
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Annotated

from pydantic import Field, StringConstraints, TypeAdapter

from .elastic import ElasticIndex
from .models import Dataset, Document, Metadata

if TYPE_CHECKING:
    from .embedding import Embedder

MAX_LINE = 512_000
BEIR_ARCHIVE = {
    "url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "md5": "5f7d1de60b170fc8027bb7898e2efca1",
    "files": ["corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv"],
    "documents": 5183,
    "test_queries": 300,
}


class InputDocument(Metadata):
    original_id: Annotated[str, StringConstraints(min_length=1, max_length=200)] | None = None
    title: str = Field(max_length=1000)
    text: str = Field(max_length=50_000)


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def document_id(dataset: str, original_id: str | None, content_hash: str = "") -> str:
    return digest(
        [
            dataset,
            "source" if original_id is not None else "content",
            original_id if original_id is not None else content_hash,
        ]
    )


def json_lines(path: Path):
    with path.open("rb") as stream:
        consumed = 0
        for i, line in enumerate(iter(lambda: stream.readline(MAX_LINE + 1), b""), 1):
            consumed += len(line)
            if consumed > 64 * 1024**2:
                raise ValueError(f"{path.name} exceeds the 64 MiB input limit.")
            if len(line) > MAX_LINE:
                raise ValueError(f"{path.name}:{i} exceeds the JSONL line limit.")
            if not line.strip():
                continue
            try:
                raw = json.loads(line.decode("utf-8"))
            except (UnicodeError, ValueError, RecursionError):
                raise ValueError(f"{path.name}:{i} is not valid UTF-8 JSON.") from None
            if not isinstance(raw, dict):
                raise ValueError(f"{path.name}:{i} must contain a JSON object.")
            yield i, raw


def plan(path: Path, dataset: str, source: str | None, model_id: str) -> tuple[list[Document], int]:
    """Validate all records before writing. Keep only the first identical stable identity."""
    TypeAdapter(Dataset).validate_python(dataset)
    seen: dict[str, Document] = {}
    duplicates = 0
    now = datetime.now(UTC)
    for line, raw in json_lines(path):
        fields = {**raw}
        if source is not None:  # BEIR corpus format
            fields = {
                "original_id": raw.get("_id"),
                "title": raw.get("title"),
                "text": raw.get("text"),
                "source": source,
            }
            if not isinstance(fields["original_id"], str) or not fields["original_id"].strip():
                raise ValueError(f"{path.name}:{line} is missing the BEIR document identifier.")
        try:
            item = InputDocument.model_validate(fields)
            item.title, item.text = normalize(item.title), normalize(item.text)
            if not item.title or not item.text:
                raise ValueError
        except ValueError:
            raise ValueError(f"{path.name}:{line} has invalid document fields.") from None
        content = digest([item.title, item.text])
        key = document_id(dataset, item.original_id, content)
        record = digest([item.model_dump(mode="json"), model_id])
        if key in seen:
            if seen[key].record_hash != record:
                raise ValueError(f"{path.name}:{line} conflicts with an earlier document identity.")
            duplicates += 1
            continue
        seen[key] = Document(
            **item.model_dump(),
            id=key,
            dataset=dataset,
            content_hash=content,
            record_hash=record,
            ingested_at=now,
            embedding_model=model_id,
            embedding_truncated=False,
        )
        if len(seen) > 25_000:
            raise ValueError("The import limit is 25,000 unique records per file.")
    if not seen:
        raise ValueError("The corpus is empty.")
    return list(seen.values()), duplicates


def ingest(
    index: ElasticIndex,
    embedder: Embedder,
    path: Path,
    dataset: str,
    source: str | None = None,
) -> dict:
    start = perf_counter()
    docs, duplicates = plan(path, dataset, source, index.settings.model_id)
    index.validate()
    batch_size = index.settings.embedding_batch_size
    stats = {
        "dataset": dataset,
        "validated": len(docs),
        "duplicates": duplicates,
        "indexed": 0,
        "unchanged": 0,
        "truncated_indexed": 0,
        "failed": 0,
        "failed_ids": [],
    }
    for offset in range(0, len(docs), batch_size):
        batch = docs[offset : offset + batch_size]
        existing = index.existing_hashes([doc.id for doc in batch])
        pending = [doc for doc in batch if existing.get(doc.id) != doc.record_hash]
        stats["unchanged"] += len(batch) - len(pending)
        if not pending:
            continue
        vectors, truncated = embedder.encode([f"{doc.title}\n{doc.text}" for doc in pending])
        records = []
        for doc, vector, flag in zip(pending, vectors, truncated, strict=True):
            doc.embedding_truncated = flag
            records.append((doc, vector))
        succeeded, rejected = index.write(records)
        stats["indexed"] += succeeded
        stats["failed"] += len(rejected)
        stats["failed_ids"].extend(rejected[: max(0, 20 - len(stats["failed_ids"]))])
        rejected_ids = set(rejected)
        stats["truncated_indexed"] += sum(
            doc.embedding_truncated for doc in pending if doc.id not in rejected_ids
        )
    duration = perf_counter() - start
    return {**stats, "seconds": duration, "indexed_per_second": stats["indexed"] / duration}
