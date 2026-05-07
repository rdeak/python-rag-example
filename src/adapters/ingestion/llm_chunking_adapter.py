import logging
import re
import uuid

from src.core.domain.chunk import Chunk
from src.core.domain.document import Document
from src.core.domain.message import Message
from src.core.ports.inference.chat_port import ChatPort
from src.core.ports.ingestion.chunking_port import ChunkingPort

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r'(?<=[.!?])\s+')

_SYSTEM_PROMPT = (
    "You are a text segmentation tool. You will receive a numbered list of sentences. "
    "Your task: identify where new topical sections begin. "
    "Respond with ONLY a comma-separated list of sentence numbers that start a new section. "
    "Always include sentence number 1. "
    "Example response: 1,4,9,12\n"
    "No other text."
)


class LLMChunkingAdapter(ChunkingPort):
    def __init__(self, llm: ChatPort, max_sentences: int = 40) -> None:
        self._llm = llm
        self._max_sentences = max_sentences

    def chunk(self, document: Document) -> list[Chunk]:
        sentences = [s.strip() for s in _SENTENCE_SPLIT.split(document.content) if s.strip()]
        if not sentences:
            return []
        if len(sentences) == 1:
            return [Chunk(content=sentences[0], metadata=document.metadata, id=str(uuid.uuid4()))]
        all_texts: list[str] = []
        for start in range(0, len(sentences), self._max_sentences):
            window = sentences[start : start + self._max_sentences]
            all_texts.extend(self._chunk_window(window))
        return [
            Chunk(content=text, metadata=document.metadata, id=str(uuid.uuid4()))
            for text in all_texts
        ]

    def _chunk_window(self, sentences: list[str]) -> list[str]:
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
        messages = [
            Message(role="system", content=_SYSTEM_PROMPT),
            Message(role="user", content=f"Sentences:\n{numbered}"),
        ]
        raw = self._llm.ask(messages)
        boundaries = self._parse_boundaries(raw, len(sentences))
        return self._apply_boundaries(sentences, boundaries)

    def _parse_boundaries(self, response: str, n: int) -> list[int]:
        try:
            indices = [int(t.strip()) for t in response.strip().split(",") if t.strip()]
            valid = sorted({i for i in indices if 1 <= i <= n})
            if not valid or valid[0] != 1:
                valid = [1] + [i for i in valid if i != 1]
            return valid
        except ValueError:
            logger.warning("LLMChunkingAdapter: unparseable response %r; window returned as one chunk", response)
            return [1]

    def _apply_boundaries(self, sentences: list[str], boundaries: list[int]) -> list[str]:
        chunks: list[str] = []
        for idx, start in enumerate(boundaries):
            end = boundaries[idx + 1] if idx + 1 < len(boundaries) else len(sentences) + 1
            chunk_text = " ".join(sentences[start - 1 : end - 1])
            if chunk_text:
                chunks.append(chunk_text)
        return chunks
