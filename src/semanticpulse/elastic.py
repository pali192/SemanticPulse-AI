from collections.abc import Iterator
from contextlib import contextmanager

from elastic_transport import TransportError
from elasticsearch import ApiError, Elasticsearch, NotFoundError

from .config import Settings, Unavailable
from .models import Document, Filters


@contextmanager
def elastic_errors() -> Iterator[None]:
    try:
        yield
    except NotFoundError:
        raise Unavailable("The search index is missing. Run init-index and ingest.") from None
    except (ApiError, TransportError):
        raise Unavailable("Elasticsearch could not complete the request.") from None


class ElasticIndex:
    def __init__(self, settings: Settings, client: Elasticsearch | None = None):
        self.settings = settings
        self.name = settings.elasticsearch_index
        self.client = (
            client
            if client is not None
            else Elasticsearch(
                str(settings.elasticsearch_url),
                basic_auth=(
                    (
                        settings.elasticsearch_username,
                        settings.elasticsearch_password.get_secret_value(),
                    )
                    if settings.elasticsearch_username
                    else None
                ),
                verify_certs=settings.elasticsearch_verify_certs,
                request_timeout=10,
                max_retries=1,
                retry_on_timeout=False,
            )
        )

    @property
    def mapping(self) -> dict:
        keywords = (
            "id",
            "dataset",
            "source",
            "original_id",
            "tags",
            "content_hash",
            "record_hash",
            "embedding_model",
        )
        return {
            "dynamic": "strict",
            "_meta": {"schema": 1, "model": self.settings.model_id},
            "properties": {
                **{field: {"type": "keyword"} for field in keywords},
                "title": {"type": "text"},
                "text": {"type": "text"},
                "source_url": {"type": "keyword", "index": False},
                "published": {"type": "date"},
                "ingested_at": {"type": "date"},
                "embedding_truncated": {"type": "boolean"},
                "embedding": {
                    "type": "dense_vector",
                    "dims": self.settings.embedding_dims,
                    "index": True,
                    "similarity": "cosine",
                    "index_options": {"type": "hnsw", "m": 16, "ef_construction": 100},
                },
            },
        }

    def initialize(self) -> None:
        with elastic_errors():
            if not self.client.indices.exists(index=self.name):
                try:
                    self.client.indices.create(
                        index=self.name,
                        mappings=self.mapping,
                        settings={"number_of_shards": 1, "number_of_replicas": 0},
                    )
                except ApiError as exc:
                    if exc.error != "resource_already_exists_exception":
                        raise
        self.validate()

    def read_mapping(self) -> dict:
        with elastic_errors():
            mappings = self.client.indices.get_mapping(index=self.name)
        if set(mappings) != {self.name}:
            raise Unavailable("Configure a concrete SemanticPulse index name.")
        return mappings[self.name]["mappings"]

    def uuid(self) -> str:
        with elastic_errors():
            response = self.client.indices.get_settings(
                index=self.name, name="index.uuid", flat_settings=True
            )
        if set(response) != {self.name}:
            raise Unavailable("Configure a concrete SemanticPulse index name.")
        return response[self.name]["settings"]["index.uuid"]

    def validate(self) -> None:
        self.check_mapping(self.read_mapping(), self.mapping)

    @staticmethod
    def check_mapping(actual: dict, expected: dict) -> None:
        if any(actual.get(key) != expected[key] for key in ("dynamic", "_meta")) or any(
            actual.get("properties", {}).get(field, {}).get(key) != value
            for field, definition in expected["properties"].items()
            for key, value in definition.items()
        ):
            raise Unavailable(
                "Incompatible index mapping or embedding model. Use a new index name."
            )

    def snapshot(self) -> tuple:
        # Primary refresh counters also distinguish writes before and after search visibility.
        with elastic_errors():
            stats = self.client.indices.stats(index=self.name, metric="docs,indexing,refresh")
        index = stats["indices"][self.name]
        primary = index["primaries"]
        return (
            index["uuid"],
            primary["docs"]["count"],
            primary["indexing"]["index_total"],
            primary["indexing"]["delete_total"],
            primary["refresh"]["total"],
        )

    def count(self, filters: Filters | None = None) -> int:
        with elastic_errors():
            return self.client.count(
                index=self.name, query={"bool": {"filter": filters.elastic()}} if filters else None
            )["count"]

    def version(self) -> str:
        with elastic_errors():
            return self.client.info()["version"]["number"]

    def facets(self) -> dict:
        names = {"sources": "source", "datasets": "dataset", "tags": "tags"}
        with elastic_errors():
            result = self.client.search(
                index=self.name,
                size=0,
                aggs={
                    name: {"terms": {"field": field, "size": 50}} for name, field in names.items()
                },
            )
        return {
            name: [bucket["key"] for bucket in result["aggregations"][name]["buckets"]]
            for name in names
        }

    def lookup(self, document_id: str) -> Document | None:
        with elastic_errors():
            response = self.client.options(ignore_status=404).get(
                index=self.name, id=document_id, source_excludes=["embedding"]
            )
        if response.get("found") is False:
            return None
        if "_source" not in response:
            raise Unavailable("The search index is missing. Run init-index and ingest.")
        return Document.model_validate(response["_source"])

    def lookup_many(
        self, ids: list[str], fields: list[str] | None = None, *, realtime: bool = True
    ) -> dict[str, dict]:
        if not ids:
            return {}
        with elastic_errors():
            response = self.client.mget(
                index=self.name,
                ids=ids,
                realtime=realtime,
                source_includes=fields,
                source_excludes=None if fields is not None else ["embedding"],
            )
        if any("error" in doc for doc in response["docs"]):
            raise Unavailable("Unable to check existing documents.")
        return {doc["_id"]: doc for doc in response["docs"] if doc["found"]}

    def existing_hashes(self, ids: list[str]) -> dict[str, str]:
        return {
            key: row["_source"]["record_hash"]
            for key, row in self.lookup_many(ids, ["record_hash"]).items()
        }

    def storage_bytes(self) -> int:
        with elastic_errors():
            stats = self.client.indices.stats(index=self.name, metric="store")
        return stats["indices"][self.name]["primaries"]["store"]["size_in_bytes"]

    def write(self, records: list[tuple[Document, list[float]]]) -> tuple[int, list[str]]:
        operations = []
        for doc, vector in records:
            operations += [
                {"index": {"_id": doc.id}},
                {**doc.model_dump(mode="json", exclude_none=True), "embedding": vector},
            ]
        with elastic_errors():
            response = self.client.bulk(index=self.name, operations=operations, refresh="wait_for")
        rejected = [
            item["index"]["_id"] for item in response["items"] if item["index"]["status"] >= 300
        ]
        return len(response["items"]) - len(rejected), rejected

    def keyword(self, query: str, filters: Filters, size: int) -> tuple[list[dict], int]:
        with elastic_errors():
            response = self.client.search(
                index=self.name,
                size=size,
                track_total_hits=False,
                source_excludes=["embedding"],
                sort=["_score", "id"],
                query={
                    "bool": {
                        "must": [{"multi_match": {"query": query, "fields": ["title^2", "text"]}}],
                        "filter": filters.elastic(),
                    }
                },
            )
        return response["hits"]["hits"], response["took"]

    def semantic(self, vector: list[float], filters: Filters, size: int) -> tuple[list[dict], int]:
        with elastic_errors():
            response = self.client.search(
                index=self.name,
                size=size,
                track_total_hits=False,
                source_excludes=["embedding"],
                sort=["_score", "id"],
                knn={
                    "field": "embedding",
                    "query_vector": vector,
                    "k": size,
                    "num_candidates": self.settings.search_ann_candidates,
                    **({"filter": filters.elastic()} if filters.elastic() else {}),
                },
            )
        return response["hits"]["hits"], response["took"]
