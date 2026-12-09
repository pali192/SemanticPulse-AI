import logging
from threading import Lock
from typing import Protocol

from .chunking import Chunk, split_passages
from .config import Settings, Unavailable
from .models import Document


class Embedder(Protocol):
    def load(self, *, download: bool = False) -> None: ...
    def encode(self, texts: list[str]) -> tuple[list[list[float]], list[bool]]: ...
    def validate_passage_size(self) -> None: ...

    @property
    def loaded(self) -> bool: ...


class MiniLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self, *, download: bool = False, local_only: bool = False) -> None:
        with self._lock:
            if self.loaded:
                return
            try:
                from sentence_transformers import SentenceTransformer

                settings = self.settings
                model = SentenceTransformer(
                    settings.embedding_model,
                    revision=settings.embedding_revision,
                    device=settings.embedding_device,
                    cache_folder=str(settings.model_cache_dir),
                    local_files_only=local_only
                    or (settings.embedding_local_files_only and not download),
                    trust_remote_code=False,
                    model_kwargs={"use_safetensors": True},
                )
                if model.get_sentence_embedding_dimension() != settings.embedding_dims:
                    raise Unavailable(
                        "The loaded model output dimension differs from EMBEDDING_DIMS."
                    )
                self._model = model
            except Unavailable:
                raise
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "embedding_load_failed type=%s", type(exc).__name__
                )
                raise Unavailable(
                    "Cannot load the embedding model. Install the model extra and run setup-model."
                ) from None

    def encode(self, texts: list[str]) -> tuple[list[list[float]], list[bool]]:
        self.load()
        with self._lock:
            assert self._model is not None
            try:
                lengths = self._model.tokenizer(
                    texts, truncation=False, verbose=False, return_length=True
                )["length"]
                vectors = self._model.encode(
                    texts,
                    batch_size=self.settings.embedding_batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return vectors.tolist(), [n > self._model.max_seq_length for n in lengths]
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "embedding_encode_failed type=%s", type(exc).__name__
                )
                raise Unavailable("Embedding generation failed.") from None

    def validate_passage_size(self) -> None:
        self.load(local_only=True)
        assert self._model is not None
        size, limit = self.settings.passage_size, self._model.max_seq_length
        if size > limit:
            raise Unavailable(
                f"PASSAGE_SIZE={size} exceeds the embedding model limit of {limit} total tokens. "
                f"Set PASSAGE_SIZE to {limit} or less. Use a fresh index for a new budget."
            )

    def chunks(self, doc: Document) -> list[Chunk]:
        self.load()
        assert self._model is not None
        with self._lock:
            return split_passages(
                doc,
                self._model.tokenizer,
                self._model.max_seq_length,
                self.settings.passage_size,
                self.settings.passage_overlap,
            )

    def encode_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        if not chunks:
            return []
        import torch
        from torch.nn.functional import normalize

        self.load()
        with self._lock, torch.inference_mode():
            assert self._model is not None
            if any(len(part.token_ids) > self._model.max_seq_length for part in chunks):
                raise ValueError("A passage exceeds the model input limit.")
            ordered = sorted(range(len(chunks)), key=lambda i: len(chunks[i].token_ids))
            vectors: list[list[float]] = [[] for _ in chunks]
            batch_size = self.settings.embedding_batch_size
            for offset in range(0, len(ordered), batch_size):
                indices = ordered[offset : offset + batch_size]
                features = self._model.tokenizer.pad(
                    {"input_ids": [chunks[i].token_ids for i in indices]},
                    padding=True,
                    return_tensors="pt",
                ).to(self._model.device)
                pooled = self._model(features)["sentence_embedding"]
                encoded = normalize(pooled, p=2, dim=1).cpu().tolist()
                for i, vector in zip(indices, encoded, strict=True):
                    vectors[i] = vector
            return vectors
