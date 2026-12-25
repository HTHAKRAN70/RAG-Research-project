
import os

from dotenv import load_dotenv
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_PATH = "./chroma_db"

base_embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

embedding_file_store = LocalFileStore("./embedding_cache/")

embeddings = CacheBackedEmbeddings.from_bytes_store(
    base_embeddings,
    embedding_file_store,
    namespace=base_embeddings.model,
    query_embedding_cache=True,
    key_encoder="blake2b",
)


def get_collection_name(session_id: str) -> str:
    return f"papeer_{session_id.replace('-', '_')}"

def get_vectorstore(session_id: str) -> Chroma:

    collection_name = get_collection_name(session_id)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
        collection_metadata={"hnsw:space": "cosine"},
    )


def add_paper(docs: list[Document], session_id: str) -> None:
    vectorstore = get_vectorstore(session_id)
    vectorstore.add_documents(docs)


def list_papers(session_id: str) -> list[str]:

    vectorstore = get_vectorstore(session_id)

    results = vectorstore.get(include=["metadatas"])

    seen: set[str] = set()
    titles: list[str] = []

    for metadata in results.get("metadatas", []):

        if not metadata:
            continue
        title = metadata.get("title")
        if not title:
            title = metadata.get("metadata", {}).get("title")

        if title and title not in seen:
            seen.add(title)
            titles.append(title)

    return titles

def search(query: str,session_id: str,k: int = 4) -> list[Document]:
    vectorstore = get_vectorstore(session_id)
    return vectorstore.similarity_search(
        query,
        k=k
    )
