# app/rag/ingestor.py
"""
simple function to store embeddings of cleaned web search results into ChromDB vectore store.
input: clean_text + metadata
vector store (stored embeddings of input)
"""

import hashlib

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# module-level cache so the embedding model is loaded ONCE per process,
# not on every get_vectorstore() call
_embeddings: HuggingFaceEmbeddings | None = None
_vectorstore: Chroma | None = None


def get_vectorstore() -> Chroma:
    """Function to load existing ChromaDB vectorestore or load new if first run"""
    global _embeddings, _vectorstore

    if _vectorstore is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            encode_kwargs={
                "normalize_embeddings": True,
            },
        )
        _vectorstore = Chroma(
            embedding_function=_embeddings,
            persist_directory=CHROMA_DIR,
        )

    return _vectorstore


def ingest_clean_text(clean_text: list[str], metadata: list[dict]) -> None:
    """
    Function to chunk and store pre-cleaned web results into vectorstore
    """

    if not clean_text or not metadata:
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.create_documents(clean_text, metadatas=metadata)

    unique_chunks = []
    chunk_ids = []
    seen_hashes = set()

    for idx, chunk in enumerate(raw_chunks):
        content = chunk.page_content.strip()
        if not content:
            continue

        # Deduplicate identical paragraphs from different scraped URLs
        unique_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()

        if unique_hash in seen_hashes:
            continue

        seen_hashes.add(unique_hash)

        session_id = chunk.metadata.get("session_id", "unknown")
        query_id = chunk.metadata.get("query_id", "unknown")
        db_id = f"{session_id}_{query_id}_{unique_hash}"

        unique_chunks.append(chunk)
        chunk_ids.append(db_id)

    if unique_chunks:
        vectorstore = get_vectorstore()
        vectorstore.add_documents(unique_chunks, ids=chunk_ids)
