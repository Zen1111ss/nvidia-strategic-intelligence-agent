import json
import os
import re
from bs4 import BeautifulSoup

from src.config import (
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    DEDUPLICATED_DATA_PATH,
    CHUNKS_DATA_PATH,
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def clean_text(text):
    if not text:
        return ""

    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


def clean_documents():
    raw_documents = load_json(RAW_DATA_PATH)
    cleaned_documents = []

    for doc in raw_documents:
        title = clean_text(doc.get("title", ""))
        content = clean_text(doc.get("content", ""))

        if len(content) < 40:
            continue

        cleaned_doc = {
            "id": doc.get("id"),
            "title": title,
            "content": content,
            "source": doc.get("source", "Unknown"),
            "url": doc.get("url", ""),
            "published_date": doc.get("published_date", ""),
            "company": doc.get("company", ""),
            "collected_at": doc.get("collected_at", ""),
        }

        cleaned_documents.append(cleaned_doc)

    save_json(cleaned_documents, CLEANED_DATA_PATH)

    print(f"Cleaned documents: {len(cleaned_documents)}")
    print(f"Saved to {CLEANED_DATA_PATH}")

    return cleaned_documents


def deduplicate_documents():
    cleaned_documents = load_json(CLEANED_DATA_PATH)

    seen_urls = set()
    seen_titles = set()
    deduplicated_documents = []

    for doc in cleaned_documents:
        url = doc.get("url", "").strip().lower()
        title = doc.get("title", "").strip().lower()

        if url and url in seen_urls:
            continue

        if title and title in seen_titles:
            continue

        seen_urls.add(url)
        seen_titles.add(title)
        deduplicated_documents.append(doc)

    save_json(deduplicated_documents, DEDUPLICATED_DATA_PATH)

    print(f"Deduplicated documents: {len(deduplicated_documents)}")
    print(f"Saved to {DEDUPLICATED_DATA_PATH}")

    return deduplicated_documents


def chunk_text(text, chunk_size=500, overlap=80):
    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def create_chunks():
    documents = load_json(DEDUPLICATED_DATA_PATH)
    chunks = []

    chunk_counter = 1

    for doc in documents:
        full_text = f"{doc.get('title', '')}. {doc.get('content', '')}"
        text_chunks = chunk_text(full_text)

        for chunk in text_chunks:
            chunks.append({
                "chunk_id": f"chunk_{chunk_counter}",
                "doc_id": doc.get("id"),
                "text": chunk,
                "title": doc.get("title"),
                "source": doc.get("source"),
                "url": doc.get("url"),
                "published_date": doc.get("published_date"),
                "company": doc.get("company"),
            })

            chunk_counter += 1

    save_json(chunks, CHUNKS_DATA_PATH)

    print(f"Created chunks: {len(chunks)}")
    print(f"Saved to {CHUNKS_DATA_PATH}")

    return chunks


def run_preprocessing():
    clean_documents()
    deduplicate_documents()
    create_chunks()


if __name__ == "__main__":
    run_preprocessing()
