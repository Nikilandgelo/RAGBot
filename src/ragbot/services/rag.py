from pathlib import Path
from dataclasses import asdict
import json

from ragbot.entities.dto import RAGChunk, SafeguardDecision
from ragbot.logger import rag_logger
from ragbot.adapters import llm_adapter, safeguard_llm_adapter
from ragbot.prompts import RAG_INSTRUCTIONS_WITH_COT, FEW_SHOT_EXAMPLES

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
import numpy
import faiss


class RAGService:
    def __init__(self) -> None:
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            encode_kwargs={
                "normalize_embeddings": True
            },
            query_encode_kwargs={
                "normalize_embeddings": True,
                "prompt_name": "query"
            },
            show_progress=True,
        )
        self.metadata_chunks: list[Document] = self._load_chunks()
        self.index:faiss.Index = faiss.read_index(
            str(Path.cwd() / "ragbot" / "knowledge_base.index")
        )

    @classmethod
    def _load_chunks(cls) -> list[Document]:
        path = Path.cwd() / "ragbot" / "chunks_metadata.json"
        return [
            Document.model_validate(chunk)
            for chunk in json.loads(path.read_text(encoding="utf-8"))
        ]

    def _get_matches(self, query: str, number_of_matches: int = 3) -> tuple:
        query_vector = numpy.asarray(
            [self.embedding_model.embed_query(text=query)],
            dtype=numpy.float32,
        )
        scores, indices = self.index.search(query_vector, number_of_matches)
        return scores, indices

    async def answer(self, query: str, number_of_matches: int = 3) -> str:
        chunks: list[dict] = []

        scores, indices = self._get_matches(query=query, number_of_matches=number_of_matches)
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            chunk = self.metadata_chunks[idx]
            rag_chunk = asdict(RAGChunk(
                source=f"{chunk.metadata['title']}.md",
                content=chunk.page_content,
                id=chunk.metadata["chunk_id"],
            ))
            rag_logger.debug({"score": float(score)} | rag_chunk)
            chunks.append(rag_chunk)

        llm_query = (
            f"Context:\n"
            f"{json.dumps(obj=chunks, ensure_ascii=False)}"
            f"\nUser query: {query}"
        )
        decision: SafeguardDecision = await safeguard_llm_adapter.check(query=llm_query)
        if decision.violation == 1:
            return "Can't answer on this bad query!"

        response = await llm_adapter.call(
            query=llm_query,
            instructions=RAG_INSTRUCTIONS_WITH_COT + FEW_SHOT_EXAMPLES
        )
        return response


rag_service = RAGService()
