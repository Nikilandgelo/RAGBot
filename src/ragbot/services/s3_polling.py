import json
import hashlib
import asyncio
from uuid import uuid4

from ragbot.adapters import s3_adapter
from ragbot.logger import rag_logger
from ragbot.entities.dto import S3Index

import faiss
import numpy
from langchain_core.documents import Document


class S3PollingManager:
    METADATA_KEY = "knowledge_base/.latest_metadata.json"

    def __init__(self):
        self.index: faiss.Index | None = None
        self.chunks: dict[int, Document] = {}
        self._metadata_etag: str | None = None

        self.poll_sec_interval = 60
        self.stop_event = asyncio.Event()

    async def _load_latest_index(self, hash_key: str) -> S3Index:
        if not self._metadata_etag is None:
            response = await s3_adapter.head_object(key=self.METADATA_KEY)
            if response["ETag"] == self._metadata_etag:
                rag_logger.info(
                    f"ETag {self._metadata_etag} for metadata file still same in S3, skipping..."
                )
                return S3Index(index=self.index, chunks=self.chunks, needs_update=False)

        self._metadata_etag, raw = await s3_adapter.read_object(key=self.METADATA_KEY)
        metadata: dict = json.loads(raw)
        rag_logger.debug(
            f"{hash_key} - metadata ETag - {self._metadata_etag}, "
            f"metadata index_sha256sum - {metadata['index_sha256sum']}, "
            f"metadata index_s3_key - {metadata['index_s3_key']}"
        )

        index_etag, index_data = await s3_adapter.read_object(key=metadata["index_s3_key"])
        rag_logger.debug(f"{hash_key} - downloaded index with ETag - {index_etag}")

        if hashlib.sha256(data=index_data).hexdigest() != metadata["index_sha256sum"]:
            raise RuntimeError("Index checksum mismatch")

        return S3Index(
            index=faiss.deserialize_index(numpy.frombuffer(index_data, dtype=numpy.uint8)),
            chunks={
                chunk["metadata"]["chunk_id"]: Document.model_validate(chunk)
                for chunk in metadata["chunks"]
            }
        )

    async def _update_data(
            self,
            hash_key: str,
            new_index: faiss.Index | None,
            new_chunks: dict[int, Document]
    ) -> None:
        if (
                self.index is not None
                and new_index is not None
                and hashlib.sha256(data=faiss.serialize_index(self.index).tobytes()).hexdigest() ==
                hashlib.sha256(data=faiss.serialize_index(new_index).tobytes()).hexdigest()
        ):
            rag_logger.info(
                f"{hash_key} - sha256 index checksum from S3 still the same, skipping..."
            )
            return

        self.index = new_index
        self.chunks = new_chunks

    async def run(self):
        while not self.stop_event.is_set():
            try:
                hash_key = uuid4().hex[:8]

                rag_logger.info(f"{hash_key} - Starting polling from S3")
                s3_index = await self._load_latest_index(hash_key=hash_key)
                if s3_index.needs_update:
                    rag_logger.info(
                        f"{hash_key} - Got new index with {len(s3_index.chunks)} chunks,  updating!"
                    )
                    await self._update_data(
                        hash_key=hash_key,
                        new_index=s3_index.index,
                        new_chunks=s3_index.chunks
                    )

                rag_logger.info(f"{hash_key} - Finished polling from S3, going to sleep...")
                await asyncio.sleep(self.poll_sec_interval)
            except Exception as error:
                rag_logger.exception(error)
            finally:
                pass


s3_polling_manager = S3PollingManager()
