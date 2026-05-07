import uuid

from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import SentenceSplitter

from src.core.domain.chunk import Chunk
from src.core.domain.document import Document
from src.core.ports.ingestion.chunking_port import ChunkingPort


class SentenceChunkingAdapter(ChunkingPort):
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        self._splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def chunk(self, document: Document) -> list[Chunk]:
        nodes = self._splitter.get_nodes_from_documents([LlamaDocument(text=document.content)])
        return [
            Chunk(content=node.get_content(), metadata=document.metadata, id=str(uuid.uuid4()))
            for node in nodes
        ]
