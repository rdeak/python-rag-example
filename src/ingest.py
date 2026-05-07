import logging
from pathlib import Path

from src.adapters.env_config_adapter import EnvConfigAdapter
from src.adapters.retrieval.ollama_embedding_adapter import OllamaEmbeddingAdapter
from src.adapters.ingestion.pdf_content_loader_adapter import PDFLoaderAdapter
from src.adapters.storage.postgres_vector_store_adapter import PostgresVectorAdapter
from src.adapters.inference.ollama_chat_adapter import OllamaChatAdapter
from src.adapters.ingestion.llm_chunking_adapter import LLMChunkingAdapter
from src.core.services.ingest_service import IngestionService


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = EnvConfigAdapter()

    embedder = OllamaEmbeddingAdapter(config.ollama_host)
    embedder.verify_model()

    vector_store = PostgresVectorAdapter(config.get_database_url())
    ingestion_service = IngestionService(vector_store, embedder)

    chat = OllamaChatAdapter(config.ollama_host)
    chat.verify_model()
    chunker = LLMChunkingAdapter(chat)
    content = PDFLoaderAdapter(Path(__file__).parent / "content.pdf")
    ingestion_service.ingest(content, chunker)


if __name__ == "__main__":
    main()
