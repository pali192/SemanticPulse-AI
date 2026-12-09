from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints, model_validator

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Dataset = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]{0,59}$")]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Mode(StrEnum):
    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class Filters(InputModel):
    source: Label | None = None
    dataset: Dataset | None = None
    tag: Label | None = None
    published_from: date | None = None
    published_to: date | None = None

    @model_validator(mode="after")
    def date_order(self) -> "Filters":
        if self.published_from and self.published_to and self.published_from > self.published_to:
            raise ValueError("Publication date range is reversed")
        return self

    def elastic(self) -> list[dict]:
        clauses = [
            {"term": {field: value}}
            for field, value in (
                ("source", self.source),
                ("dataset", self.dataset),
                ("tags", self.tag),
            )
            if value is not None
        ]
        dates = {
            op: value.isoformat()
            for op, value in (("gte", self.published_from), ("lte", self.published_to))
            if value is not None
        }
        if dates:
            clauses.append({"range": {"published": dates}})
        return clauses


class SearchRequest(InputModel):
    query: Query
    mode: Mode = Mode.HYBRID
    top_k: int | None = Field(None, strict=True, ge=1, le=50)
    filters: Filters = Field(default_factory=Filters)


class Metadata(BaseModel):
    source: Label
    source_url: HttpUrl | None = None
    published: date | None = None
    tags: list[Label] = Field(default_factory=list, max_length=30)


class Document(Metadata):
    id: str
    original_id: str | None = None
    dataset: Dataset
    title: str
    text: str
    content_hash: str
    record_hash: str
    ingested_at: datetime
    embedding_model: str
    embedding_truncated: bool


class PassageMatch(BaseModel):
    id: str
    text: str
    token_count: int
    score: float
    parent_record_hash: str | None = Field(default=None, exclude=True, repr=False)


class Result(Metadata):
    id: str
    title: str
    preview: str
    dataset: Dataset
    rank: int
    score: float
    keyword_rank: int | None = None
    semantic_rank: int | None = None
    best_passage: PassageMatch | None = None
    embedding_truncated: bool


class SearchResponse(BaseModel):
    mode: Mode
    semantic_indexing: Literal["document", "passage"] = "document"
    score_type: Literal["BM25", "Vector (scaled cosine)", "RRF"]
    results: list[Result]
    count: int
    latency_ms: float
    elasticsearch_took_ms: int
    cache_status: Literal["hit", "miss", "disabled"]
