import logging

from src.adapters.env_config_adapter import EnvConfigAdapter
from src.adapters.inference.ollama_chat_adapter import OllamaChatAdapter
from src.adapters.retrieval.ollama_embedding_adapter import OllamaEmbeddingAdapter
from src.adapters.storage.postgres_vector_store_adapter import PostgresVectorAdapter
from src.core.services.chat_service import ChatService

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = EnvConfigAdapter()

    embedder = OllamaEmbeddingAdapter(config.ollama_host)
    embedder.verify_model()

    chat_llm = OllamaChatAdapter(config.ollama_host)
    chat_llm.verify_model()

    vector_store = PostgresVectorAdapter(config.get_database_url())
    service = ChatService(vector_store, embedder, chat_llm, threshold=config.vector_threshold)

    logger.info("RAG Chatbot started (type 'exit' to quit)")
    while True:
        query = input("\nYou: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            logger.info("Goodbye!")
            break
        try:
            answer = service.ask(query)
            logger.info("Assistant: %s", answer)
        except Exception:
            logger.exception("An error occurred")


if __name__ == "__main__":
    main()
