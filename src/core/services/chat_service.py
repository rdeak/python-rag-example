import logging

from src.core.domain.message import Message
from src.core.ports.inference.chat_port import ChatPort
from src.core.ports.retrieval.embedding_port import EmbeddingPort
from src.core.ports.storage.vector_store_port import VectorStorePort

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(self, vector_store: VectorStorePort, embedder: EmbeddingPort, chat: ChatPort, threshold: float = 0.35) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.chat = chat
        self.threshold = threshold
        self.memory: list[Message] = []

    def ask(self, query: str) -> str:
        query_embedding = self.embedder.get_embedding(query)
        context_chunks = self.vector_store.query_similar(query_embedding, threshold=self.threshold, limit=3)
        formatted_context = "\n".join(chunk.as_context() for chunk in context_chunks)
        logger.debug("Context:\n%s", formatted_context)

        messages = [
            Message(
                role="system",
                content=(
                    "You are a helpful assistant. Answer using ONLY the context provided. "
                    "If the answer is not in the context, say you don't know.\n\n"
                    f"Context:\n{formatted_context}"
                ),
            ),
            *self.memory,
            Message(role="user", content=query),
        ]

        answer = self.chat.ask(messages)
        self.memory.append(Message(role="user", content=query))
        self.memory.append(Message(role="assistant", content=answer))
        return answer
