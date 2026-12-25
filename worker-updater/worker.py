import asyncio
from pathlib import Path
import hashlib
from datetime import datetime, timezone
from uuid import uuid4
import logging

from .adapters import s3_adapter
from .logger import setup_logger

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
import numpy
import faiss
import torch


class Worker:
    BASE_KEY = "knowledge_base/"

    def __init__(self):
        self.embedding_model = HuggingFaceEmbeddings(
            model_name="Qwen/Qwen3-Embedding-0.6B",
            encode_kwargs={
                "normalize_embeddings": True
            },
            query_encode_kwargs={
                "normalize_embeddings": True,
                "prompt_name": "query"
            },
            model_kwargs={
                "device": "cpu",
                "model_kwargs": {
                    "torch_dtype": torch.float32
                }
            },
            show_progress=True,
        )

    def generate_new_chunks(self, logger: logging.Logger) -> list[Document]:
        documents = []
        for source_path in (Path().cwd() / "docs").rglob("*.md"):
            logger.info(f"Processing {source_path}...")
            with source_path.open(mode="rb") as file:
                file_data = file.read()
                document = Document(
                    page_content=file_data.decode("utf-8"),
                    metadata={
                        "source": str(source_path),
                        "title": source_path.stem,
                        "sha256sum": hashlib.sha256(data=file_data).hexdigest(),
                    }
                )
                documents.append(document)

        logger.info(f"Collected {len(documents)} documents.")
        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path="Qwen/Qwen3-Embedding-0.6B"
            ),
            chunk_size=512,
            chunk_overlap=64
        )
        chunks: list[Document] = text_splitter.split_documents(documents=documents)
        logger.info(f"Documents were splitted on {len(chunks)} chunks.")

        counters: dict[str, int] = {}
        for chunk in chunks:
            source = chunk.metadata["source"]
            source_index = counters.get(source, 0)
            counters[source] = source_index + 1
            chunk_id = int.from_bytes(
                bytes=hashlib.sha256(data=f"{source}:{source_index}".encode()).digest()[:8]
            ) >> 1
            chunk.metadata["chunk_id"] = chunk_id

        return chunks

    async def update_index(self) -> None:
        hash_key = uuid4().hex[:8]
        logger = setup_logger(
            name=f"update-index-{datetime.now().isoformat(timespec='milliseconds')}-{hash_key}"
        )
        logger.info(f"Starting update index process.")

        try:
            index, old_chunks = await s3_adapter.load_latest_index()
            new_chunks: list[Document] = self.generate_new_chunks(logger=logger)

            old = {c.metadata["chunk_id"]: c.page_content for c in old_chunks}
            new = {c.metadata["chunk_id"]: c.page_content for c in new_chunks}
            stale = [chunk_id for chunk_id, text in old.items() if new.get(chunk_id) != text]
            fresh = {chunk_id: text for chunk_id, text in new.items() if old.get(chunk_id) != text}

            if not stale and not fresh:
                logger.info("Nothing changed from the last state in S3!")
                return

            if stale and index is not None:
                logger.info(f"Removing stale chunks {stale} from index.")
                index.remove_ids(numpy.array(stale, dtype=numpy.int64))

            if fresh:
                logger.info(f"Generating embeddings for new {len(fresh)} chunks.")
                vectors = numpy.asarray(
                    await asyncio.to_thread(
                        self.embedding_model.embed_documents,
                        texts=list(fresh.values())
                    ),
                    dtype=numpy.float32
                )
                ids = numpy.array(list(fresh.keys()), dtype=numpy.int64)
                if index is None:
                    index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))

                logger.info(f"Adding to index new {len(ids)} chunks.")
                index.add_with_ids(vectors, ids)

            data = faiss.serialize_index(index)
            version = f"{datetime.now(tz=timezone.utc).isoformat(timespec='milliseconds')}-{hash_key}"
            index_key = f"{self.BASE_KEY}versions/{version}/knowledge_base.index"
            await s3_adapter.save_index(
                index_key=index_key, index_data=data.tobytes(), new_chunks=new_chunks
            )

            logger.info(
                f"Index with size {data.nbytes // 1024 // 1024}MB successfully updated and saved to S3! "
                f"Removed chunks: {len(stale)}, added chunks: {len(fresh)}."
            )
        except Exception as e:
            logger.exception(e)


worker = Worker()
