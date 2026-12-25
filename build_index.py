import asyncio
from pathlib import Path
import json
from argparse import ArgumentParser
import hashlib
from datetime import datetime, timezone
from uuid import uuid4
import os

from langchain_core.documents import Document
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import numpy
import faiss
from aiobotocore.session import get_session
from dotenv import load_dotenv


load_dotenv()


embedding_model = HuggingFaceEmbeddings(
    model_name="Qwen/Qwen3-Embedding-0.6B",
    encode_kwargs={
        "normalize_embeddings": True
    },
    query_encode_kwargs={
        "normalize_embeddings": True,
        "prompt_name": "query"
    }
)


BASE_KEY = "knowledge_base/"
METADATA_KEY = f"{BASE_KEY}.latest_metadata.json"


class S3Adapter:

    @classmethod
    async def read_object(cls, s3_client, key: str) -> bytes:
        response = await s3_client.get_object(Bucket=os.environ["S3_BUCKET"], Key=key)
        async with response["Body"] as stream:
            return await stream.read()

    @classmethod
    async def load_latest_index(cls, s3_client) -> tuple[faiss.Index | None, list[Document]]:
        try:
            raw = await cls.read_object(s3_client, METADATA_KEY)
        except s3_client.exceptions.NoSuchKey:
            return None, []

        metadata = json.loads(raw)
        data = await cls.read_object(s3_client, metadata["index_s3_key"])
        if hashlib.sha256(data=data).hexdigest() != metadata["index_sha256sum"]:
            raise RuntimeError("Index checksum mismatch")

        index = faiss.deserialize_index(numpy.frombuffer(data, dtype=numpy.uint8))
        chunks = [Document.model_validate(chunk) for chunk in metadata["chunks"]]
        return index, chunks

    @classmethod
    async def save_index(
            cls,
            s3_client,
            index_key: str,
            index_data: bytes,
            new_chunks: list[Document]
    ) -> None:
        await s3_client.put_object(Bucket=os.environ["S3_BUCKET"], Key=index_key, Body=index_data)

        latest_metadata = {
            "index_sha256sum": hashlib.sha256(data=index_data).hexdigest(),
            "index_s3_key": index_key,
            "chunks": [chunk.model_dump() for chunk in new_chunks]
        }
        await s3_client.put_object(
            Body=json.dumps(
                obj=latest_metadata,
                ensure_ascii=False,
                indent=2
            ).encode(),
            Bucket=os.environ["S3_BUCKET"],
            ContentType="application/json",
            Key=METADATA_KEY,
        )


class IndexGenerator:

    @classmethod
    def generate_new_chunks(cls) -> list[Document]:
        documents = []
        for source_path in (Path().cwd() / "knowledge_base" / "texts").rglob("*.md"):
            with source_path.open(mode="rb") as file:
                file_data = file.read()

                documents.append(
                    Document(
                        page_content=file_data.decode("utf-8"),
                        metadata={
                            "source": str(source_path),
                            "title": source_path.stem,
                            "sha256sum": hashlib.sha256(data=file_data).hexdigest(),
                        }
                    )
                )

        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path="Qwen/Qwen3-Embedding-0.6B"
            ),
            chunk_size=512,
            chunk_overlap=64
        )
        chunks: list[Document] = text_splitter.split_documents(documents=documents)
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

    @classmethod
    async def run(cls, s3_client) -> None:
        index, old_chunks = await S3Adapter.load_latest_index(s3_client)
        new_chunks: list[Document] = cls.generate_new_chunks()

        old = {c.metadata["chunk_id"]: c.page_content for c in old_chunks}
        new = {c.metadata["chunk_id"]: c.page_content for c in new_chunks}
        stale = [chunk_id for chunk_id, text in old.items() if new.get(chunk_id) != text]
        fresh = {chunk_id: text for chunk_id, text in new.items() if old.get(chunk_id) != text}

        if not stale and not fresh:
            print("Nothing changed!")
            return

        if stale and index is not None:
            index.remove_ids(numpy.array(stale, dtype=numpy.int64))

        if fresh:
            vectors = numpy.asarray(
                embedding_model.embed_documents(
                    texts=list(fresh.values())
                ),
                dtype=numpy.float32
            )
            ids = numpy.array(list(fresh.keys()), dtype=numpy.int64)
            if index is None:
                index = faiss.IndexIDMap2(faiss.IndexFlatIP(vectors.shape[1]))

            index.add_with_ids(vectors, ids)

        data = faiss.serialize_index(index).tobytes()
        version = (
            f"{datetime.now(tz=timezone.utc).isoformat(timespec='milliseconds')}-{uuid4().hex[:8]}"
        )
        index_key = f"{BASE_KEY}versions/{version}/knowledge_base.index"
        await S3Adapter.save_index(
            s3_client=s3_client, index_key=index_key, index_data=data, new_chunks=new_chunks
        )
        print(f"Removed chunks: {len(stale)}, added chunks: {len(fresh)}")


class IndexSearcher:

    def __init__(self, query: str, s3_client, number_of_matches: int = 3) -> None:
        self.query = query
        self.s3_client = s3_client
        self.number_of_matches = number_of_matches

    async def run(self) -> None:
        print(f"\nQuery: {self.query}")
        index, chunks = await S3Adapter.load_latest_index(s3_client=self.s3_client)
        if index is None or not chunks:
            raise RuntimeError("Index or chunks don't exist, run --generate first")

        chunks_by_id = {chunk.metadata["chunk_id"]: chunk for chunk in chunks}
        query_vector = numpy.asarray(
            [embedding_model.embed_query(text=self.query)],
            dtype=numpy.float32,
        )
        scores, ids = index.search(query_vector, self.number_of_matches)
        for score, chunk_id in zip(scores[0], ids [0]):
            if chunk_id == -1:
                continue

            chunk = chunks_by_id[int(chunk_id)]
            print(f"Score: {score:.4f}")
            print(f"Source: {chunk.metadata['title']}")
            print(f"Content: {chunk.page_content}\n")


async def entrypoint():
    session = get_session()
    async with session.create_client(
        service_name="s3",
        region_name=os.getenv("S3_REGION"),
        endpoint_url="https://storage.yandexcloud.net",
        aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
        aws_secret_access_key=os.getenv("S3_SECRET_KEY")
    ) as s3_client:
        parser = ArgumentParser()
        parser.add_argument("-g", "--generate", action="store_true")
        parser.add_argument("-s", "--search", action="store", type=str)
        args = parser.parse_args()

        if args.generate:
            await IndexGenerator.run(s3_client=s3_client)
            return
        elif args.search:
            await IndexSearcher(query=args.search, s3_client=s3_client).run()
            return
        else:
            raise ValueError("You must provide --generate or --search action")


if __name__ == "__main__":
    asyncio.run(entrypoint())
