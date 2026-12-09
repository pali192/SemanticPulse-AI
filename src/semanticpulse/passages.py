from itertools import batched
from time import perf_counter

from .chunking import Chunk, PassageEncoder
from .config import Unavailable
from .elastic import ElasticIndex, elastic_errors
from .models import Document, Filters


def aggregate_passages(hits: list[dict], parents: dict[str, dict], limit: int) -> list[dict]:
    """Leave only current parents, ordered by max passage score and stable document ID."""
    ranked = {}
    for hit in sorted(hits, key=lambda row: (-row["_score"], row["_id"])):
        key = hit["_id"]
        if key in ranked or key not in parents:
            continue
        parent = parents[key]["_source"]
        if parent["record_hash"] != hit["fields"]["record_hash"][0]:
            continue
        inner = hit["inner_hits"]["best_passage"]["hits"]["hits"][0]
        ranked[key] = {
            "_id": key,
            "_score": hit["_score"],
            "_source": parent,
            "best_passage": {
                **inner["_source"],
                "score": hit["_score"],
                "parent_record_hash": parent["record_hash"],
            },
        }
        if len(ranked) == limit:
            break
    return list(ranked.values())


class PassageIndex(ElasticIndex):
    def __init__(self, parents: ElasticIndex):
        if not parents.settings.passage_index:
            raise ValueError("Set PASSAGE_INDEX to a new versioned Elasticsearch index name.")
        super().__init__(parents.settings, parents.client)
        self.name = self.settings.passage_index
        self.parents = parents

    @property
    def mapping(self) -> dict:
        return self.mapping_for(self.parents.uuid())

    def mapping_for(self, parent_uuid: str) -> dict:
        parent = self.parents.mapping["properties"]
        return {
            "dynamic": "strict",
            "_meta": {
                "schema": "passages-1",
                "model": self.settings.model_id,
                "parent_index": self.parents.name,
                "parent_uuid": parent_uuid,
                "size": self.settings.passage_size,
                "overlap": self.settings.passage_overlap,
                "title_limit": 48,
            },
            "properties": {
                **{
                    name: parent[name]
                    for name in ("id", "dataset", "source", "tags", "published", "record_hash")
                },
                "passage_count": {"type": "integer"},
                "token_count": {"type": "integer"},
                "min_tokens": {"type": "integer"},
                "max_tokens": {"type": "integer"},
                "passages": {
                    "type": "nested",
                    "properties": {
                        "id": {"type": "keyword"},
                        "text": {"type": "text", "index": False},
                        "token_count": {"type": "integer"},
                        "embedding": parent["embedding"],
                    },
                },
            },
        }

    def validate(self) -> None:
        self.validate_parent()

    def validate_parent(self, expected_uuid: str | None = None) -> str:
        actual = self.read_mapping()
        bound_uuid = actual.get("_meta", {}).get("parent_uuid")
        parent_uuid = self.parents.uuid()
        if (
            not bound_uuid
            or bound_uuid != parent_uuid
            or (expected_uuid is not None and expected_uuid != parent_uuid)
        ):
            reason = (
                "has no parent UUID (legacy index)"
                if not bound_uuid
                else ("belongs to a different parent UUID or the parent changed during ingestion")
            )
            raise Unavailable(
                f"Passage index {self.name} {reason}. Set PASSAGE_INDEX to a fresh "
                "versioned name, then run init-passages and ingest-passages."
            )
        self.check_mapping(actual, self.mapping_for(parent_uuid))
        return parent_uuid

    def retrieve(
        self,
        vector: list[float],
        filters: Filters,
        size: int,
    ) -> tuple[list[dict], int]:
        # Nested kNN already diversifies by parent. Reserve room for stale/unavailable parents.
        pool = min(size * 2, self.settings.passage_ann_candidates)
        clauses = filters.elastic()
        with elastic_errors():
            result = self.client.search(
                index=self.name,
                size=pool,
                track_total_hits=False,
                source=False,
                docvalue_fields=["record_hash"],
                sort=["_score", "id"],
                knn={
                    "field": "passages.embedding",
                    "query_vector": vector,
                    "k": pool,
                    "num_candidates": self.settings.passage_ann_candidates,
                    **({"filter": clauses} if clauses else {}),
                    "inner_hits": {
                        "name": "best_passage",
                        "size": 1,
                        "_source": {
                            "includes": ["passages.id", "passages.text", "passages.token_count"]
                        },
                    },
                },
            )
        hits = result["hits"]["hits"]
        parents = self.parents.lookup_many([hit["_id"] for hit in hits])
        return aggregate_passages(hits, parents, size), result["took"]

    def profile(self, filters: Filters | None = None) -> dict:
        fields = {
            "passages": ("sum", "passage_count"),
            "tokens": ("sum", "token_count"),
            "min_tokens": ("min", "min_tokens"),
            "max_tokens": ("max", "max_tokens"),
        }
        with elastic_errors():
            result = self.client.search(
                index=self.name,
                size=0,
                track_total_hits=True,
                query={"bool": {"filter": filters.elastic()}} if filters else None,
                aggs={key: {op: {"field": field}} for key, (op, field) in fields.items()},
            )
        return {
            "parents": result["hits"]["total"]["value"],
            **{name: int(result["aggregations"][name]["value"] or 0) for name in fields},
        }

    def verify_coverage(self, filters: Filters, expected: int) -> None:
        after = None
        checked = 0
        while checked < expected:
            with elastic_errors():
                result = self.client.search(
                    index=self.name,
                    size=128,
                    query={"bool": {"filter": filters.elastic()}},
                    sort=["id"],
                    search_after=after,
                    source_includes=["record_hash"],
                )
            hits = result["hits"]["hits"]
            current = self.parents.existing_hashes([hit["_id"] for hit in hits])
            if not hits or any(
                current.get(hit["_id"]) != hit["_source"]["record_hash"] for hit in hits
            ):
                raise ValueError("Passage index contains stale documents. Run ingest-passages.")
            checked += len(hits)
            after = hits[-1]["sort"]

    def write_groups(self, rows: list[tuple[str, int, dict]], *, parent_uuid: str) -> list[str]:
        if not rows:
            return []
        self.validate_parent(parent_uuid)
        operations = []
        for doc_id, version, source in rows:
            operations.extend(
                (
                    {"index": {"_id": doc_id, "version": version, "version_type": "external_gte"}},
                    source,
                )
            )
        with elastic_errors():
            result = self.client.bulk(index=self.name, operations=operations, refresh="wait_for")
        return [item["index"]["_id"] for item in result["items"] if item["index"]["status"] >= 300]


def ingest_passages(
    store: PassageIndex, encoder: PassageEncoder, documents: list[Document]
) -> dict:
    start = perf_counter()
    store.parents.validate()
    parent_uuid = store.validate_parent()
    encoder.validate_passage_size()
    published = 0
    inserted_passages = 0
    failures = []
    failure_count = 0
    unchanged = 0
    # Verify the original corpus against searchable documents before the first passage write.
    versions = {}
    for batch in batched(documents, 128):
        current = store.parents.lookup_many([doc.id for doc in batch], ["record_hash"])
        for doc in batch:
            parent = current.get(doc.id)
            if not parent or parent["_source"]["record_hash"] != doc.record_hash:
                raise ValueError(
                    "Document index differs from the corpus. Run document ingestion first."
                )
            versions[doc.id] = parent["_seq_no"] + 1
    pending_groups = []
    pending_passages = 0

    def write_pending(groups: list[tuple[Document, list[Chunk]]]) -> None:
        nonlocal published, inserted_passages, failure_count
        flat = [part for _, parts in groups for part in parts]
        vectors = encoder.encode_chunks(flat)
        if len(vectors) != len(flat):
            raise Unavailable("The encoder returned an unexpected number of passage vectors.")
        encoded = iter(vectors)
        rows = []
        for doc, group in groups:
            metadata = doc.model_dump(
                mode="json",
                include={"id", "dataset", "source", "tags", "published", "record_hash"},
                exclude_none=True,
            )
            lengths = [len(part.token_ids) for part in group]
            rows.append(
                (
                    doc.id,
                    versions[doc.id],
                    {
                        **metadata,
                        "passage_count": len(group),
                        "token_count": sum(lengths),
                        "min_tokens": min(lengths),
                        "max_tokens": max(lengths),
                        "passages": [
                            {
                                "id": part.id,
                                "text": part.text,
                                "token_count": len(part.token_ids),
                                "embedding": next(encoded),
                            }
                            for part in group
                        ],
                    },
                )
            )
        failed = set(store.write_groups(rows, parent_uuid=parent_uuid))
        failure_count += len(failed)
        failures.extend(sorted(failed)[: max(0, 20 - len(failures))])
        published += len(rows) - len(failed)
        inserted_passages += sum(row["passage_count"] for key, _, row in rows if key not in failed)

    for batch in batched(documents, 64):
        existing = store.lookup_many([doc.id for doc in batch], ["record_hash"])
        for doc in batch:
            previous = existing.get(doc.id)
            if (
                previous
                and previous["_source"]["record_hash"] == doc.record_hash
                and previous["_version"] == versions[doc.id]
            ):
                unchanged += 1
                continue
            group = encoder.chunks(doc)
            if pending_groups and (
                len(pending_groups) >= 64 or pending_passages + len(group) > 320
            ):
                write_pending(pending_groups)
                pending_groups = []
                pending_passages = 0
            pending_groups.append((doc, group))
            pending_passages += len(group)
    if pending_groups:
        write_pending(pending_groups)
    seconds = perf_counter() - start
    return {
        "index": store.name,
        "parents_written": published,
        "parents_unchanged": unchanged,
        "passages_written": inserted_passages,
        "failed": failure_count,
        "failed_ids": failures,
        "seconds": seconds,
        "passages_per_second": inserted_passages / seconds,
        "size": store.settings.passage_size,
        "overlap": store.settings.passage_overlap,
        "store_bytes": store.storage_bytes(),
        **store.profile(Filters(dataset=documents[0].dataset)),
    }
