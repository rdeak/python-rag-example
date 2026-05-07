from collections.abc import Generator
from typing import Protocol

from src.core.domain.document import Document


class ContentLoaderPort(Protocol):
    def load(self) -> Generator[list[Document], None, None]: ...
