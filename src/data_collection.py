import json
import os
import time
import hashlib
from datetime import datetime

import requests
import feedparser
from bs4 import BeautifulSoup

from src.config import (
    COMPANY,
    RAW_DATA_PATH,
    NEWS_RSS_FEEDS,
    COMPANY_RSS_FEEDS,
    INDUSTRY_RSS_FEEDS,
    REDDIT_URLS,
)


def create_id(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def clean_html(text: str) -> str:
    if not text:
        return ""
    soup = BeautifulSoup(text, "html.parser")
    return soup.get_text(separator=" ", strip=True)


def fetch_rss_feed(feed_url: str, source_type: str):
    documents = []

    try:
        feed = feedparser.parse(feed_url)

        for entry in feed.entries:
            title = entry.get("title", "")
            summary = clean_html(entry.get("summary", ""))
            link = entry.get("link", "")
            published = entry.get("published", "")

            content = f"{title}. {summary}"

            if len(content.strip()) < 50:
                continue

            doc = {
                "id": create_id(link or title),
                "title": title,
                "content": content,
                "source": source_type,
                "url": link,
                "published_date": published,
                "company": COMPANY,
                "collected_at": datetime.now().isoformat(),
            }

            documents.append(doc)

    except Exception as e:
        print(f"RSS failed: {feed_url}")
        print(e)

    return documents


def fetch_reddit_posts(reddit_url: str):
    documents = []

    headers = {
        "User-Agent": "Mozilla/5.0 NLP Strategic Intelligence Agent"
    }

    try:
        response = requests.get(reddit_url, headers=headers, timeout=10)

        if response.status_code != 200:
            print(f"Reddit failed: {reddit_url}")
            return documents

        data = response.json()
        posts = data.get("data", {}).get("children", [])

        for post in posts:
            post_data = post.get("data", {})

            title = post_data.get("title", "")
            selftext = post_data.get("selftext", "")
            url = post_data.get("url", "")
            subreddit = post_data.get("subreddit", "")

            content = f"{title}. {selftext}"

            if len(content.strip()) < 30:
                continue

            doc = {
                "id": create_id(url or title),
                "title": title,
                "content": content,
                "source": f"Reddit r/{subreddit}",
                "url": url,
                "published_date": datetime.fromtimestamp(
                    post_data.get("created_utc", time.time())
                ).isoformat(),
                "company": COMPANY,
                "collected_at": datetime.now().isoformat(),
            }

            documents.append(doc)

    except Exception as e:
        print(f"Reddit failed: {reddit_url}")
        print(e)

    return documents


def remove_duplicate_documents(documents):
    seen = set()
    unique_documents = []

    for doc in documents:
        key = doc.get("url") or doc.get("title") or doc.get("id")

        if key not in seen:
            seen.add(key)
            unique_documents.append(doc)

    return unique_documents


def collect_all_documents():
    print("Collecting news articles...")
    news_docs = []
    for feed in NEWS_RSS_FEEDS:
        news_docs.extend(fetch_rss_feed(feed, "News RSS"))

    print("Collecting company press releases...")
    company_docs = []
    for feed in COMPANY_RSS_FEEDS:
        company_docs.extend(fetch_rss_feed(feed, "Company Press Release"))

    print("Collecting industry articles...")
    industry_docs = []
    for feed in INDUSTRY_RSS_FEEDS:
        industry_docs.extend(fetch_rss_feed(feed, "Industry RSS"))

    print("Collecting Reddit posts...")
    reddit_docs = []
    for reddit_url in REDDIT_URLS:
        reddit_docs.extend(fetch_reddit_posts(reddit_url))

    # Balanced collection to satisfy 3+ independent source requirement
    news_docs = news_docs[:150]
    company_docs = company_docs[:200]
    industry_docs = industry_docs[:100]
    reddit_docs = reddit_docs[:25]

    all_documents = news_docs + company_docs + industry_docs + reddit_docs
    all_documents = remove_duplicate_documents(all_documents)

    os.makedirs(os.path.dirname(RAW_DATA_PATH), exist_ok=True)

    with open(RAW_DATA_PATH, "w", encoding="utf-8") as file:
        json.dump(all_documents, file, indent=4, ensure_ascii=False)

    print(f"News RSS: {len(news_docs)}")
    print(f"Company Press Release: {len(company_docs)}")
    print(f"Industry RSS: {len(industry_docs)}")
    print(f"Reddit: {len(reddit_docs)}")
    print(f"Total collected after deduplication: {len(all_documents)}")
    print(f"Saved to {RAW_DATA_PATH}")

    return all_documents


if __name__ == "__main__":
    collect_all_documents()