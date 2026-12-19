from dataclasses import dataclass


@dataclass(frozen=True)
class RAGChunk:
    source: str
    content: str
    id: int
