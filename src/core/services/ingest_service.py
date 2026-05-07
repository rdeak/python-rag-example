import logging

from src.core.domain.chunk import Chunk
from src.core.ports.ingestion.chunking_port import ChunkingPort
from src.core.ports.ingestion.content_loader_port import ContentLoaderPort
from src.core.ports.retrieval.embedding_port import EmbeddingPort
from src.core.ports.storage.vector_store_port import VectorStorePort

logger = logging.getLogger(__name__)


class IngestionService:
    def __init__(self, repo: VectorStorePort, embedder: EmbeddingPort) -> None:
        self.repo = repo
        self.embedder = embedder

    def ingest(self, content: ContentLoaderPort, chunker: ChunkingPort) -> None:
        for batch_num, doc_batch in enumerate(content.load(), start=1):
            chunks = [c for doc in doc_batch for c in chunker.chunk(doc)]
            if not chunks:
                continue
            texts = [chunk.content for chunk in chunks]
            embeddings = self.embedder.get_embeddings(texts)
            embedded = [
                Chunk(content=c.content, embedding=emb, metadata=c.metadata, id=c.id)
                for c, emb in zip(chunks, embeddings)
            ]
            self.repo.save_embeddings(embedded)
            logger.info("Ingested batch %d (%d chunks)", batch_num, len(embedded))
        logger.info("Ingestion complete.")
