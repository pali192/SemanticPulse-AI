import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

from .config import Settings, Unavailable
from .elastic import ElasticIndex
from .embedding import Embedder, MiniLM
from .models import Document, SearchRequest, SearchResponse
from .providers import Answer, ProviderFailure, Status, generate_answer, provider_for
from .search import SearchService

ROOT = Path(__file__).parent
LOG = logging.getLogger("semanticpulse")


class Health(BaseModel):
    status: Literal["ok", "ready"]


class Facets(BaseModel):
    sources: list[str]
    datasets: list[str]
    tags: list[str]


class SystemStats(BaseModel):
    elasticsearch: str | None
    index: str
    index_status: str
    documents: int | None
    model: str
    model_status: str
    semantic_indexing: Literal["document", "passage"] = "document"
    passage: dict[str, Any] | None = None
    search: dict[str, Any]
    provider: Status


class EvaluationState(BaseModel):
    available: bool
    evaluation: dict[str, Any] | None = None


class RequestLog:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = perf_counter()
        status = 500

        async def secured_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message["headers"].extend(
                    [
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"x-frame-options", b"DENY"),
                    ]
                )
                if scope["path"] == "/":
                    message["headers"].append(
                        (
                            b"content-security-policy",
                            b"default-src 'self'; object-src 'none'; base-uri 'none'; "
                            b"frame-ancestors 'none'; form-action 'self'",
                        )
                    )
            await send(message)

        try:
            if scope["method"] == "POST" and scope["path"].startswith("/api/v1/"):
                chunks = bytearray()
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunks.extend(message.get("body", b""))
                    if len(chunks) > 16_384:
                        response = JSONResponse({"detail": "Request body is too large."}, 413)
                        await response(scope, receive, secured_send)
                        return
                    if not message.get("more_body"):
                        break

                body = {"type": "http.request", "body": bytes(chunks), "more_body": False}
                replayed = False

                async def replay():
                    nonlocal replayed
                    if replayed:
                        return await receive()
                    replayed = True
                    return body

                await self.app(scope, replay, secured_send)
            else:
                await self.app(scope, receive, secured_send)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            log = LOG.warning if status >= 500 else LOG.info
            log(
                json.dumps(
                    {
                        "event": "request",
                        "method": scope["method"],
                        "route": route,
                        "status": status,
                        "duration_ms": round((perf_counter() - start) * 1000, 3),
                    }
                )
            )


def create_app(
    settings: Settings | None = None,
    index: ElasticIndex | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = settings or Settings()
    index = index or ElasticIndex(settings)
    embedder = embedder or MiniLM(settings)
    service = SearchService(settings, index, embedder)
    status, provider = provider_for(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not LOG.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            LOG.addHandler(handler)
        LOG.setLevel(settings.log_level)
        LOG.propagate = False
        try:
            yield
        finally:
            index.client.close()

    app = FastAPI(title="SemanticPulse AI", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestLog)
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
    templates = Jinja2Templates(directory=ROOT / "templates")
    api = APIRouter(prefix="/api/v1")

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(
            {"detail": [{"location": item["loc"], "type": item["type"]} for item in exc.errors()]},
            status_code=422,
        )

    @app.exception_handler(Unavailable)
    async def dependency_error(_: Request, exc: Unavailable):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home(request: Request):
        return templates.TemplateResponse(
            request, "index.html", {"provider": status, "passages": service.passages is not None}
        )

    @api.get("/health")
    def health() -> Health:
        return Health(status="ok")

    @api.get("/ready")
    def ready() -> Health:
        index.validate()
        if service.passages:
            embedder.validate_passage_size()
            service.passages.validate()
        elif not settings.embedding_local_files_only and not embedder.loaded:
            raise Unavailable(
                "Warm the model with local-files-only enabled, or run semantic search."
            )
        else:
            embedder.load()
        return Health(status="ready")

    @api.get("/stats")
    def stats() -> SystemStats:
        version, count, state = None, None, "unreachable"
        try:
            version = index.version()
            index.validate()
            count, state = index.count(), "available"
        except Unavailable:
            if version:
                state = "missing or incompatible"
        passage_stats = None
        if service.passages:
            passage_stats = {"index": service.passages.name, "status": "missing or incompatible"}
            try:
                service.passages.validate()
                passage_stats.update(status="available", **service.passages.profile())
            except Unavailable:
                pass
        return SystemStats(
            elasticsearch=version,
            index=index.name,
            index_status=state,
            documents=count,
            model=settings.model_id,
            semantic_indexing="passage" if service.passages else "document",
            passage=passage_stats,
            model_status="loaded" if embedder.loaded else "unloaded",
            search={
                **service.stats(),
                "default_top_k": settings.search_default_top_k,
                "max_top_k": settings.search_max_top_k,
                "candidate_pool": settings.search_candidates,
                "ann_candidates": settings.search_ann_candidates,
                "rrf_constant": settings.search_rrf_constant,
            },
            provider=status,
        )

    @api.get("/filters")
    def filters() -> Facets:
        index.validate()
        return Facets.model_validate(index.facets())

    def check_limit(body: SearchRequest) -> None:
        if body.top_k and body.top_k > settings.search_max_top_k:
            raise HTTPException(422, f"top_k must be at most {settings.search_max_top_k}.")

    @api.post("/search")
    def search(body: SearchRequest) -> SearchResponse:
        check_limit(body)
        return service.search(body)

    @api.get("/documents/{document_id}")
    def document(document_id: Annotated[str, PathParam(pattern=r"^[a-f0-9]{64}$")]) -> Document:
        index.validate()
        found = index.lookup(document_id)
        if found is None:
            raise HTTPException(404, "Document not found.")
        return found

    @api.get("/evaluation/latest")
    def evaluation() -> EvaluationState:
        try:
            with settings.evaluation_path.open("rb") as stream:
                raw = stream.read(1_000_001)
            if len(raw) > 1_000_000:
                raise ValueError
            result = json.loads(raw)
            if not isinstance(result, dict) or not isinstance(result.get("modes"), dict):
                raise ValueError
            return EvaluationState(available=True, evaluation=result)
        except FileNotFoundError:
            return EvaluationState(available=False)
        except (ValueError, OSError):
            raise Unavailable("The evaluation artifact is unreadable.") from None

    @api.get("/providers/status")
    def provider_status() -> Status:
        return status

    @api.post("/answer")
    def answer(body: SearchRequest) -> Answer:
        if not status.ready:
            raise Unavailable(status.message)
        check_limit(body)
        try:
            return generate_answer(service, provider, body)
        except ProviderFailure as exc:
            raise HTTPException(502, str(exc)) from None

    app.include_router(api)
    return app


app = create_app()
