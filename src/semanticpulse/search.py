from collections import Counter, OrderedDict, deque
from collections.abc import Callable
from threading import Lock
from time import monotonic, perf_counter

from .config import Settings, Unavailable
from .elastic import ElasticIndex
from .embedding import Embedder
from .models import Mode, Result, SearchRequest, SearchResponse
from .passages import PassageIndex

SCORES = {Mode.KEYWORD: "BM25", Mode.SEMANTIC: "Vector (scaled cosine)", Mode.HYBRID: "RRF"}


class TTLCache[T]:
    def __init__(self, size: int, ttl: float, clock: Callable[[], float] = monotonic):
        self.size = size
        self.ttl = ttl
        self.clock = clock
        self.entries: OrderedDict[tuple, tuple[float, T]] = OrderedDict()
        self.lock = Lock()
        self.hits = self.misses = 0

    def get(self, key: tuple) -> T | None:
        with self.lock:
            entry = self.entries.pop(key, None)
            if entry is not None and entry[0] > self.clock():
                self.hits += 1
                self.entries[key] = entry
                return entry[1]
            self.misses += 1
            return None

    def put(self, key: tuple, value: T) -> None:
        with self.lock:
            self.entries[key] = (self.clock() + self.ttl, value)
            self.entries.move_to_end(key)
            while len(self.entries) > self.size:
                self.entries.popitem(last=False)

    def stats(self) -> dict:
        with self.lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self.entries)}


def rank_hits(
    keyword: list[dict], semantic: list[dict], mode: Mode, constant: int
) -> list[tuple[dict, float, int | None, int | None]]:
    ranks: dict[str, list[int | None]] = {}
    docs: dict[str, dict] = {}
    for branch, hits in enumerate((keyword, semantic)):
        for rank, hit in enumerate(hits, 1):
            doc_id = hit["_id"]
            docs.setdefault(doc_id, hit)
            if "best_passage" in hit and docs[doc_id] is not hit:
                docs[doc_id] = {**docs[doc_id], "best_passage": hit["best_passage"]}
            slots = ranks.setdefault(doc_id, [None, None])
            if slots[branch] is None:
                slots[branch] = rank
    ranked = [
        (
            hit,
            sum(1 / (constant + r) for r in ranks[doc_id] if r is not None)
            if mode == Mode.HYBRID
            else hit["_score"],
            *ranks[doc_id],
        )
        for doc_id, hit in docs.items()
    ]
    if mode == Mode.HYBRID:
        ranked.sort(key=lambda hit: (-hit[1], hit[0]["_id"]))
    return ranked


class SearchService:
    def __init__(self, settings: Settings, index: ElasticIndex, embedder: Embedder):
        self.settings, self.index, self.embedder = settings, index, embedder
        self.passages = PassageIndex(index) if settings.passage_index else None
        self.cache: TTLCache[list[Result]] = TTLCache(
            settings.search_cache_max_size, settings.search_cache_ttl_seconds
        )
        self.usage: Counter[str] = Counter()
        self.latencies = {mode: deque(maxlen=256) for mode in Mode}
        self.lock = Lock()

    def search(
        self, request: SearchRequest, *, cache: bool = True, passages: bool | None = None
    ) -> SearchResponse:
        start = perf_counter()
        settings = self.settings
        top_k = request.top_k or settings.search_default_top_k
        if top_k > settings.search_max_top_k:
            raise ValueError(f"top_k must be at most {settings.search_max_top_k}.")
        use_cache = settings.search_cache_enabled and cache
        query = " ".join(request.query.split())
        use_passages = request.mode != Mode.KEYWORD and (
            self.passages is not None if passages is None else passages
        )
        passage_index = self.passages if use_passages else None
        self.index.validate()
        if use_passages and passage_index is None:
            raise Unavailable("Configure PASSAGE_INDEX to use passage retrieval.")
        if passage_index:
            passage_index.validate()

        def generation():
            return (self.index.snapshot(), passage_index.snapshot() if passage_index else None)

        snapshot = generation() if use_cache else ()
        key = (
            snapshot,
            query,
            request.mode,
            use_passages,
            top_k,
            request.filters.model_dump_json(),
        )
        results = self.cache.get(key) if use_cache else None
        cache_status = "hit" if results is not None else "miss" if use_cache else "disabled"
        es_ms = 0
        if results is None:
            size = settings.search_candidates if request.mode == Mode.HYBRID else top_k
            keyword, semantic = [], []
            if request.mode != Mode.SEMANTIC:
                keyword, es_ms = self.index.keyword(query, request.filters, size)
            if request.mode != Mode.KEYWORD:
                vectors, _ = self.embedder.encode([query])
                retrieve = passage_index.retrieve if passage_index else self.index.semantic
                semantic, took = retrieve(vectors[0], request.filters, size)
                es_ms += took
            ranked = rank_hits(keyword, semantic, request.mode, settings.search_rrf_constant)
            results = [
                Result.model_validate(
                    {
                        **hit["_source"],
                        "preview": hit["_source"]["text"][:360],
                        "rank": rank,
                        "score": score,
                        "keyword_rank": kw,
                        "semantic_rank": sem,
                        "best_passage": hit.get("best_passage"),
                    }
                )
                for rank, (hit, score, kw, sem) in enumerate(ranked[:top_k], 1)
            ]
            if use_cache and generation() == snapshot:
                self.cache.put(key, results)
        latency = (perf_counter() - start) * 1000
        with self.lock:
            self.usage[request.mode] += 1
            self.latencies[request.mode].append(latency)
        return SearchResponse(
            mode=request.mode,
            semantic_indexing="passage" if use_passages else "document",
            score_type=SCORES[request.mode],
            results=results,
            count=len(results),
            latency_ms=latency,
            elasticsearch_took_ms=es_ms,
            cache_status=cache_status,
        )

    def stats(self) -> dict:
        with self.lock:
            return {
                "cache": {"enabled": self.settings.search_cache_enabled, **self.cache.stats()},
                "searches": dict(self.usage),
                "mean_recent_ms": {
                    mode: round(sum(values) / len(values), 2)
                    for mode, values in self.latencies.items()
                    if values
                },
            }
