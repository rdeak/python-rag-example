from typing import Protocol

from src.core.domain.message import Message


class ChatPort(Protocol):
    def ask(self, messages: list[Message]) -> str: ...
