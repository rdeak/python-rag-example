import logging

import ollama

from src.core.domain.message import Message
from src.core.ports.inference.chat_port import ChatPort

logger = logging.getLogger(__name__)


class OllamaChatAdapter(ChatPort):
    _MODEL = "mistral"

    def __init__(self, host: str) -> None:
        self.client = ollama.Client(host=host)

    def verify_model(self) -> None:
        current = {m.model for m in self.client.list().models}
        if self._MODEL not in current:
            logger.info("Pulling chat model %r ...", self._MODEL)
            self.client.pull(self._MODEL)

    def ask(self, messages: list[Message]) -> str:
        response = self.client.chat(
            model=self._MODEL,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            options={
                "temperature": 0.3,
                "num_predict": 512,
                "top_p": 0.9,
                "num_ctx": 4096,
            },
        )
        return response["message"]["content"]
