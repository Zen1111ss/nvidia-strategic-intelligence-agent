import json
import os

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    CHUNKS_DATA_PATH,
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


def load_chunks():
    with open(CHUNKS_DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def build_vector_store():
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)

    print("Loading chunks...")
    chunks = load_chunks()

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    # Delete old collection if it exists, so reruns stay clean
    existing_collections = [c.name for c in client.list_collections()]

    if COLLECTION_NAME in existing_collections:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(name=COLLECTION_NAME)

    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]

    metadatas = []

    for chunk in chunks:
        metadatas.append({
            "doc_id": chunk.get("doc_id", ""),
            "title": chunk.get("title", ""),
            "source": chunk.get("source", ""),
            "url": chunk.get("url", ""),
            "published_date": chunk.get("published_date", ""),
            "company": chunk.get("company", ""),
        })

    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True).tolist()

    print("Adding documents to ChromaDB...")
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")
    print(f"ChromaDB path: {CHROMA_DB_PATH}")


if __name__ == "__main__":
    build_vector_store()