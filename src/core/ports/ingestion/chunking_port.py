from typing import Protocol

from src.core.domain.chunk import Chunk
from src.core.domain.document import Document


class ChunkingPort(Protocol):
    def chunk(self, document: Document) -> list[Chunk]: ...
