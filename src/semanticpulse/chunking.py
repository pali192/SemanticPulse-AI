from dataclasses import dataclass
from typing import Protocol

from .ingest import digest
from .models import Document


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    token_ids: list[int]


class Tokenizer(Protocol):
    def __call__(self, text: str, **kwargs): ...
    def num_special_tokens_to_add(self) -> int: ...
    def build_inputs_with_special_tokens(self, token_ids: list[int]) -> list[int]: ...


class PassageEncoder(Protocol):
    def validate_passage_size(self) -> None: ...
    def chunks(self, doc: Document) -> list[Chunk]: ...
    def encode_chunks(self, chunks: list[Chunk]) -> list[list[float]]: ...


def split_passages(
    doc: Document, tokenizer: Tokenizer, model_limit: int, size: int, overlap: int
) -> list[Chunk]:
    """Window over body token IDs. Offset spans are used only for the display excerpt."""
    if size > model_limit:
        raise ValueError(f"Passage size {size} exceeds the model limit of {model_limit}.")
    if size <= 0 or overlap < 0:
        raise ValueError("Invalid passage size or overlap.")
    special = tokenizer.num_special_tokens_to_add()
    title_budget = min(48, max(0, (size - special) // 3))
    title = tokenizer(doc.title, add_special_tokens=False, verbose=False)["input_ids"][
        :title_budget
    ]
    body = tokenizer(doc.text, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    tokens, offsets = body["input_ids"], body["offset_mapping"]
    width = size - special - len(title)
    if width <= overlap:
        raise ValueError("Passage overlap leaves no room to advance the body window.")
    passages = []
    start = 0
    while True:
        end = min(start + width, len(tokens))
        ids = tokenizer.build_inputs_with_special_tokens(title + tokens[start:end])
        if len(ids) > size:
            raise ValueError("Tokenizer produced an oversized passage.")
        snippet = doc.text[offsets[start][0] : offsets[end - 1][1]] if tokens else ""
        key = digest([doc.id, size, overlap, start, ids])
        passages.append(Chunk(key, snippet or doc.title, ids))
        if end == len(tokens):
            return passages
        start = end - overlap
