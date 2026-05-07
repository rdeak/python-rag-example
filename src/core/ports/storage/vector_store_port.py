from typing import Protocol

from src.core.domain.chunk import Chunk, RetrievableChunk


class VectorStorePort(Protocol):
    def save_embeddings(self, items: list[Chunk]) -> None: ...
    def query_similar(self, query_embedding: list[float], threshold: float = 0.35, limit: int = 5) -> list[RetrievableChunk]: ...
