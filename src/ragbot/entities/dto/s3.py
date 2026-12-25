from dataclasses import dataclass

import faiss
from langchain_core.documents import Document


@dataclass(frozen=True)
class S3Index:
    index: faiss.Index | None
    chunks: dict[int, Document]
    needs_update: bool = True
