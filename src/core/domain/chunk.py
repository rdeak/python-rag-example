from dataclasses import dataclass
from typing import Protocol


class RetrievableChunk(Protocol):
    def as_context(self) -> str: ...


@dataclass
class Chunk:
    content: str
    metadata: dict
    id: str
    embedding: list[float] | None = None

    def as_context(self) -> str:
        return self.content