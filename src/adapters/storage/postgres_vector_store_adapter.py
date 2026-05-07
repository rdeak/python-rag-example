from collections.abc import Generator
from contextlib import contextmanager

from pgvector.psycopg import register_vector
from psycopg import Connection, Cursor, connect

from src.core.domain.chunk import Chunk, RetrievableChunk
from src.core.ports.storage.vector_store_port import VectorStorePort
from psycopg.types.json import Json


class PostgresVectorAdapter(VectorStorePort):
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _get_connection(self) -> Connection:
        conn = connect(self.database_url)
        register_vector(conn)
        return conn

    @contextmanager
    def _get_cursor(self) -> Generator[Cursor, None, None]:
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                yield cur

    def save_embeddings(self, items: list[Chunk]) -> None:
        rows: list[tuple[str, str, list[float], Json]] = []
        for chunk in items:
            if chunk.embedding is None:
                raise ValueError(f"Chunk {chunk.id} has no embedding")
            rows.append((chunk.id, chunk.content, chunk.embedding, Json(chunk.metadata)))
        with self._get_cursor() as cur:
            cur.executemany(
                "INSERT INTO embeddings (id, text, embedding, metadata) VALUES (%s, %s, %s::vector, %s)"
                " ON CONFLICT (id) DO NOTHING",
                rows,
            )

    def query_similar(self, query_embedding: list[float], threshold: float = 0.35, limit: int = 5) -> list[RetrievableChunk]:
        with self._get_cursor() as cur:
            cur.execute(
                "SELECT id, text, metadata, embedding <=> %s::vector AS distance"
                " FROM embeddings"
                " WHERE (embedding <=> %s::vector) < %s"
                " ORDER BY distance"
                " LIMIT %s",
                (query_embedding, query_embedding, threshold, limit),
            )
            return [self._build_chunk(row) for row in cur.fetchall()]

    def _build_chunk(self, row: tuple[str, str, dict, float]) -> RetrievableChunk:
        id_, text, metadata, _ = row
        return Chunk(id=id_, content=text, metadata=metadata or {})