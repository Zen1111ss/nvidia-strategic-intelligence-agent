import json
import os
from collections import Counter, defaultdict
from datetime import datetime

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import DEDUPLICATED_DATA_PATH


SENTIMENT_OUTPUT_PATH = "data/outputs/sentiment_analysis.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def classify_sentiment(compound_score):
    if compound_score >= 0.05:
        return "Positive"
    elif compound_score <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def is_company_relevant(text):
    keywords = [
        "nvidia",
        "gpu",
        "gpus",
        "blackwell",
        "cuda",
        "ai chip",
        "ai chips",
        "accelerator",
        "ai infrastructure",
        "data center",
        "data centres",
        "jensen huang",
        "sovereign ai",
    ]

    text = text.lower()
    return any(keyword in text for keyword in keywords)


def normalize_date(date_text):
    if not date_text:
        return "Unknown"

    try:
        parsed = datetime.strptime(date_text[:25], "%a, %d %b %Y %H:%M:%S")
        return parsed.date().isoformat()
    except Exception:
        pass

    try:
        parsed = datetime.fromisoformat(date_text.replace("Z", "+00:00"))
        return parsed.date().isoformat()
    except Exception:
        pass

    return "Unknown"


def run_sentiment_analysis():
    documents = load_json(DEDUPLICATED_DATA_PATH)
    analyzer = SentimentIntensityAnalyzer()

    results = []
    skipped_documents = 0

    for doc in documents:
        text = f"{doc.get('title', '')}. {doc.get('content', '')}"

        if not is_company_relevant(text):
            skipped_documents += 1
            continue

        scores = analyzer.polarity_scores(text)

        compound = scores["compound"]
        sentiment = classify_sentiment(compound)

        results.append({
            "title": doc.get("title", ""),
            "source": doc.get("source", ""),
            "url": doc.get("url", ""),
            "published_date": doc.get("published_date", ""),
            "date": normalize_date(doc.get("published_date", "")),
            "sentiment": sentiment,
            "sentiment_score": compound,
            "positive_score": scores["pos"],
            "neutral_score": scores["neu"],
            "negative_score": scores["neg"],
        })

    sentiment_counts = Counter(item["sentiment"] for item in results)

    source_sentiment = defaultdict(list)
    date_sentiment = defaultdict(list)

    for item in results:
        source_sentiment[item["source"]].append(item["sentiment_score"])
        date_sentiment[item["date"]].append(item["sentiment_score"])

    source_summary = []
    for source, scores in source_sentiment.items():
        avg_score = sum(scores) / len(scores)
        source_summary.append({
            "source": source,
            "document_count": len(scores),
            "average_sentiment_score": round(avg_score, 3),
            "average_sentiment": classify_sentiment(avg_score),
        })

    trend_summary = []
    for date, scores in date_sentiment.items():
        avg_score = sum(scores) / len(scores)
        trend_summary.append({
            "date": date,
            "document_count": len(scores),
            "average_sentiment_score": round(avg_score, 3),
            "average_sentiment": classify_sentiment(avg_score),
        })

    trend_summary = sorted(
        trend_summary,
        key=lambda x: (x["date"] == "Unknown", x["date"])
    )

    output = {
        "total_documents_available": len(documents),
        "total_documents_analyzed": len(results),
        "skipped_irrelevant_documents": skipped_documents,
        "sentiment_counts": dict(sentiment_counts),
        "source_summary": source_summary,
        "sentiment_trends": trend_summary,
        "documents": results,
    }

    save_json(output, SENTIMENT_OUTPUT_PATH)

    print("Sentiment analysis complete.")
    print(f"Total documents available: {len(documents)}")
    print(f"NVIDIA-relevant documents analyzed: {len(results)}")
    print(f"Skipped irrelevant documents: {skipped_documents}")
    print(f"Positive: {sentiment_counts.get('Positive', 0)}")
    print(f"Neutral: {sentiment_counts.get('Neutral', 0)}")
    print(f"Negative: {sentiment_counts.get('Negative', 0)}")
    print(f"Saved sentiment results to {SENTIMENT_OUTPUT_PATH}")


if __name__ == "__main__":
    run_sentiment_analysis()