import os
import json
import hashlib
from contextlib import AsyncExitStack

from langchain_core.documents import Document
import faiss
import numpy
from aiobotocore.session import get_session, AioBaseClient


class S3Adapter:
    METADATA_KEY = "knowledge_base/.latest_metadata.json"

    def __init__(self):
        self._session = get_session()
        self._exit_stack = AsyncExitStack()
        self.client: AioBaseClient | None = None

    async def connect(self):
        self.client = await self._exit_stack.enter_async_context(
            self._session.create_client(
                service_name="s3",
                region_name=os.environ["S3_REGION"],
                endpoint_url="https://storage.yandexcloud.net",
                aws_access_key_id=os.environ["S3_ACCESS_KEY"],
                aws_secret_access_key=os.environ["S3_SECRET_KEY"],
            )
        )

    async def close(self):
        await self._exit_stack.aclose()

    async def read_object(self, key: str) -> bytes:
        response = await self.client.get_object(Bucket=os.environ["S3_BUCKET"], Key=key)
        async with response["Body"] as stream:
            return await stream.read()

    async def load_latest_index(self) -> tuple[faiss.Index | None, list[Document]]:
        try:
            raw = await self.read_object(self.METADATA_KEY)
        except self.client.exceptions.NoSuchKey:
            return None, []

        metadata = json.loads(raw)
        data = await self.read_object(metadata["index_s3_key"])
        if hashlib.sha256(data=data).hexdigest() != metadata["index_sha256sum"]:
            raise RuntimeError("Index checksum mismatch")

        index = faiss.deserialize_index(numpy.frombuffer(data, dtype=numpy.uint8))
        chunks = [Document.model_validate(chunk) for chunk in metadata["chunks"]]
        return index, chunks

    async def save_index(
            self,
            index_key: str,
            index_data: bytes,
            new_chunks: list[Document]
    ) -> None:
        await self.client.put_object(Bucket=os.environ["S3_BUCKET"], Key=index_key, Body=index_data)

        latest_metadata = {
            "index_sha256sum": hashlib.sha256(data=index_data).hexdigest(),
            "index_s3_key": index_key,
            "chunks": [chunk.model_dump() for chunk in new_chunks]
        }
        await self.client.put_object(
            Body=json.dumps(
                obj=latest_metadata,
                ensure_ascii=False,
                indent=2
            ).encode(),
            Bucket=os.environ["S3_BUCKET"],
            ContentType="application/json",
            Key=self.METADATA_KEY,
        )

s3_adapter = S3Adapter()
