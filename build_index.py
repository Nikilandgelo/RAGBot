from pathlib import Path
import json
from argparse import ArgumentParser

from langchain_core.documents import Document
from transformers import AutoTokenizer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import numpy
import faiss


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


class IndexGenerator:

    @classmethod
    def generate_chunks(cls) -> list[Document]:
        documents = [
            Document(
                page_content=source_path.read_text(),
                metadata={
                    "source": str(source_path),
                    "title": source_path.stem,
                }
            )
            for source_path in (Path().cwd() / "knowledge_base" / "texts").rglob("*.md")
        ]
        text_splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path="Qwen/Qwen3-Embedding-0.6B"
            ),
            chunk_size=512,
            chunk_overlap=64,
            add_start_index=True
        )
        chunks: list[Document] = text_splitter.split_documents(documents=documents)
        for index, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = index

        return chunks

    @classmethod
    def generate_chunks_metadata(cls, chunks: list[Document]) -> None:
        (Path().cwd() / "src" / "ragbot" / "chunks_metadata.json").write_text(
            data=json.dumps(
                [chunk.model_dump() for chunk in chunks],
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

    @classmethod
    def generate_embeddings(cls, chunks: list[Document]) -> list[list[float | int]]:
        return embedding_model.embed_documents(texts=[chunk.page_content for chunk in chunks])

    @classmethod
    def save_to_faiss(cls, embeddings: list[list[float | int]]):
        vectors = numpy.asarray(embeddings, dtype=numpy.float32)
        faiss_index = faiss.IndexFlatIP(vectors.shape[1])
        faiss_index.add(vectors)
        faiss.write_index(
            faiss_index,
            str(Path().cwd() / "src" / "ragbot" / "knowledge_base.index")
        )

    @classmethod
    def run(cls):
        generated_chunks: list[Document] = cls.generate_chunks()
        cls.generate_chunks_metadata(chunks=generated_chunks)
        embeddings: list[list[float | int]] = cls.generate_embeddings(chunks=generated_chunks)
        cls.save_to_faiss(embeddings=embeddings)


class IndexSearcher:

    def __init__(self, query: str, number_of_matches: int = 3) -> None:
        self.query = query
        self.number_of_matches = number_of_matches

    @classmethod
    def load_chunks(cls) -> list[Document]:
        path = Path().cwd() / "src" / "ragbot" / "chunks_metadata.json"
        return [
            Document.model_validate(chunk)
            for chunk in json.loads(path.read_text(encoding="utf-8"))
        ]

    def get_matches(self) -> tuple:
        index: faiss.Index = faiss.read_index(
            str(Path().cwd() / "src" / "ragbot" / "knowledge_base.index")
        )
        query_vector = numpy.asarray(
            [embedding_model.embed_query(text=self.query)],
            dtype=numpy.float32,
        )
        scores, indices = index.search(query_vector, self.number_of_matches)
        return scores, indices

    def run(self):
        print(f"\nQuery: {self.query}")
        chunks = self.load_chunks()

        scores, indices = self.get_matches()
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            chunk = chunks[idx]

            print(f"Score: {score:.4f}")
            print(f"Source: {chunk.metadata['title']}")
            print(f"Content: {chunk.page_content}\n")


def entrypoint():
    parser = ArgumentParser()
    parser.add_argument("-g", "--generate", action="store_true")
    parser.add_argument("-s", "--search", action="store", type=str)
    args = parser.parse_args()
    if args.generate:
        IndexGenerator.run()
        return
    elif args.search:
        IndexSearcher(query=args.search).run()
    else:
        raise ValueError("You must provide --generate or --search action")


if __name__ == "__main__":
    entrypoint()
