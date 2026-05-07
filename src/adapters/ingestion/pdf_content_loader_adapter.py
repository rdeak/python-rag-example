import logging
from pathlib import Path
from collections.abc import Generator

from llama_index.core import SimpleDirectoryReader

from src.core.domain.document import Document
from src.core.ports.ingestion.content_loader_port import ContentLoaderPort

logger = logging.getLogger(__name__)


class PDFLoaderAdapter(ContentLoaderPort):
    def __init__(self, source: str | Path) -> None:
        source = Path(source)
        if not source.exists():
            raise FileNotFoundError(f"PDF not found: {source}")
        self.source = source

    def load(self) -> Generator[list[Document], None, None]:
        pages = SimpleDirectoryReader(input_files=[self.source]).load_data()
        logger.info("Loaded %d page(s) from %s", len(pages), self.source.name)

        for page in pages:
            page_label = page.metadata.get("page_label", "unknown")
            logger.debug("Processing page %s", page_label)

            if not page.text.strip():
                continue

            metadata = {"source": self.source.name, "page": page_label}
            yield [Document(content=page.text, metadata=metadata)]
