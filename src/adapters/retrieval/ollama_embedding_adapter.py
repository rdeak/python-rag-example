import logging

import ollama

from src.core.ports.retrieval.embedding_port import EmbeddingPort

logger = logging.getLogger(__name__)


class OllamaEmbeddingAdapter(EmbeddingPort):
    _MODEL = "nomic-embed-text:v1.5"

    def __init__(self, host: str) -> None:
        self.client = ollama.Client(host=host)

    def verify_model(self) -> None:
        current = {m.model for m in self.client.list().models}
        if self._MODEL not in current:
            logger.info("Pulling embedding model %r ...", self._MODEL)
            self.client.pull(self._MODEL)

    def get_embedding(self, text: str) -> list[float]:
        return self.get_embeddings([text])[0]

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embed(model=self._MODEL, input=texts)
        return response['embeddings']
