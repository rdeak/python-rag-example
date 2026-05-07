import re
import uuid

from src.core.domain.chunk import Chunk
from src.core.domain.document import Document
from src.core.ports.ingestion.chunking_port import ChunkingPort
from src.core.ports.retrieval.embedding_port import EmbeddingPort

_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


class SemanticChunkingAdapter(ChunkingPort):
    def __init__(self, embedder: EmbeddingPort, threshold: float = 0.5) -> None:
        self.embedder = embedder
        self.threshold = threshold

    def chunk(self, document: Document) -> list[Chunk]:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(document.content) if s.strip()]
        if not sentences:
            return []
        if len(sentences) == 1:
            return [Chunk(content=sentences[0], metadata=document.metadata, id=str(uuid.uuid4()))]

        embeddings = self.embedder.get_embeddings(sentences)

        texts: list[str] = []
        current: list[str] = [sentences[0]]

        for i in range(1, len(sentences)):
            similarity = _cosine_similarity(embeddings[i - 1], embeddings[i])
            if similarity < self.threshold:
                texts.append(" ".join(current))
                current = []
            current.append(sentences[i])

        if current:
            texts.append(" ".join(current))

        return [
            Chunk(content=text, metadata=document.metadata, id=str(uuid.uuid4()))
            for text in texts
        ]
