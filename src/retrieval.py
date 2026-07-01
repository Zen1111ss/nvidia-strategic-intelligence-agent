import json
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNKS_DATA_PATH,
)


_MODEL = None
_CLIENT = None
_COLLECTION = None


def get_embedding_model():
    global _MODEL
    if _MODEL is None:
        print(f"Loading embedding model once: {EMBEDDING_MODEL}")
        _MODEL = SentenceTransformer(EMBEDDING_MODEL)
    return _MODEL


def get_collection():
    global _CLIENT, _COLLECTION
    if _CLIENT is None:
        _CLIENT = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    if _COLLECTION is None:
        _COLLECTION = _CLIENT.get_collection(name=COLLECTION_NAME)
    return _COLLECTION


def load_chunks():
    with open(CHUNKS_DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def semantic_search(query, n_results=10):
    model = get_embedding_model()
    collection = get_collection()

    query_embedding = model.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )

    retrieved = []

    for i in range(len(results["documents"][0])):
        distance = results["distances"][0][i]
        semantic_score = 1 - distance

        retrieved.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": distance,
            "semantic_score": semantic_score,
            "keyword_score": 0,
            "hybrid_score": semantic_score,
        })

    return retrieved


def keyword_search(query, n_results=10):
    chunks = load_chunks()
    query_terms = query.lower().split()

    results = []

    for chunk in chunks:
        text = chunk.get("text", "").lower()
        title = chunk.get("title", "").lower()

        keyword_score = 0

        for term in query_terms:
            if term in text:
                keyword_score += 1
            if term in title:
                keyword_score += 2

        if keyword_score > 0:
            results.append({
                "text": chunk.get("text", ""),
                "metadata": {
                    "doc_id": chunk.get("doc_id", ""),
                    "title": chunk.get("title", ""),
                    "source": chunk.get("source", ""),
                    "url": chunk.get("url", ""),
                    "published_date": chunk.get("published_date", ""),
                    "company": chunk.get("company", ""),
                },
                "distance": None,
                "semantic_score": 0,
                "keyword_score": keyword_score,
                "hybrid_score": keyword_score,
            })

    return sorted(results, key=lambda x: x["keyword_score"], reverse=True)[:n_results]


def hybrid_search(query, n_results=10):
    semantic_results = semantic_search(query, n_results=n_results)
    keyword_results = keyword_search(query, n_results=n_results)

    combined = {}

    for result in semantic_results:
        key = result["metadata"].get("url") or result["metadata"].get("title")
        combined[key] = result

    for result in keyword_results:
        key = result["metadata"].get("url") or result["metadata"].get("title")

        if key in combined:
            combined[key]["keyword_score"] = result["keyword_score"]
            combined[key]["hybrid_score"] = (
                combined[key]["semantic_score"] + result["keyword_score"] * 0.1
            )
        else:
            result["hybrid_score"] = result["keyword_score"] * 0.1
            combined[key] = result

    final_results = list(combined.values())
    final_results = sorted(final_results, key=lambda x: x["hybrid_score"], reverse=True)

    return final_results[:n_results]


def search_documents(query, n_results=10, mode="hybrid"):
    if mode == "semantic":
        return semantic_search(query, n_results)
    if mode == "keyword":
        return keyword_search(query, n_results)
    return hybrid_search(query, n_results)


if __name__ == "__main__":
    query = "NVIDIA AI chip competition custom chips"

    print("\nHYBRID SEARCH RESULTS")
    results = search_documents(query, n_results=20, mode="hybrid")

    for i, result in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Result {i}")
        print("Title:", result["metadata"]["title"])
        print("Source:", result["metadata"]["source"])
        print("Hybrid Score:", round(result["hybrid_score"], 3))
        print("Text:", result["text"][:300])