import json
import os

from src.config import (
    DEDUPLICATED_DATA_PATH,
    OPPORTUNITIES_PATH,
    RISKS_PATH,
    TRENDS_PATH,
)

OPPORTUNITY_KEYWORDS = [
    "growth",
    "demand",
    "expands",
    "expansion",
    "partnership",
    "collaboration",
    "launch",
    "new product",
    "opportunity",
    "ai infrastructure",
    "data center",
    "enterprise",
    "sovereign ai",
    "robotics",
    "automotive",
    "healthcare",
    "blackwell",
]

RISK_KEYWORDS = [
    "risk",
    "threat",
    "competition",
    "competitor",
    "rival",
    "undercut",
    "regulation",
    "regulatory",
    "export control",
    "restriction",
    "supply chain",
    "shortage",
    "dependency",
    "lawsuit",
    "concern",
    "slowdown",
    "pressure",
]

TREND_KEYWORDS = [
    "trend",
    "shift",
    "adoption",
    "emerging",
    "industry",
    "market",
    "technology",
    "generative ai",
    "agentic ai",
    "cloud",
    "custom ai chip",
    "in-house chip",
    "hpc",
    "ai factory",
    "physical ai",
]


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def contains_any(text, keywords):
    text = text.lower()
    return any(keyword.lower() in text for keyword in keywords)


def calculate_confidence(text, keywords):
    text = text.lower()
    matches = 0

    for keyword in keywords:
        matches += text.count(keyword.lower())

    if matches == 0:
        return 0.50

    confidence = min(0.50 + matches * 0.08, 0.99)

    return round(confidence, 2)


def is_company_relevant(text):
    company_relevance_keywords = [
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

    return contains_any(text, company_relevance_keywords)


def make_evidence(doc):
    return {
        "title": doc.get("title", ""),
        "source": doc.get("source", ""),
        "url": doc.get("url", ""),
        "text_excerpt": doc.get("content", "")[:350],
    }


def classify_document(doc):
    text = f"{doc.get('title', '')} {doc.get('content', '')}".lower()

    if (
        "challenge nvidia" in text
        or "competing ai chip" in text
        or "direct challenge to nvidia" in text
        or "rival" in text
        or "competition heats up" in text
        or "undercut nvidia" in text
    ):
        return ["risk"]

    classifications = []

    if contains_any(text, OPPORTUNITY_KEYWORDS):
        classifications.append("opportunity")

    if contains_any(text, RISK_KEYWORDS):
        classifications.append("risk")

    if contains_any(text, TREND_KEYWORDS):
        classifications.append("trend")

    return classifications


def opportunity_type(text):
    text = text.lower()

    if "partnership" in text or "collaboration" in text:
        return "Partnership"
    if "data center" in text or "ai infrastructure" in text:
        return "Market growth"
    if "blackwell" in text or "robotics" in text or "physical ai" in text:
        return "Emerging technology"
    if "launch" in text or "product" in text or "chip" in text:
        return "Product opportunity"

    return "General opportunity"


def risk_category(text):
    text = text.lower()

    if (
        "challenge nvidia" in text
        or "competing ai chip" in text
        or "direct challenge to nvidia" in text
        or "rival" in text
        or "competition heats up" in text
        or "undercut nvidia" in text
    ):
        return "Competitive threat"

    if "competition" in text or "competitor" in text:
        return "Competitive threat"
    if "regulation" in text or "regulatory" in text or "export" in text or "restriction" in text:
        return "Regulatory risk"
    if "supply chain" in text or "shortage" in text or "dependency" in text:
        return "Supply chain risk"
    if "concern" in text or "negative" in text or "pressure" in text:
        return "Public sentiment risk"

    return "Strategic risk"


def trend_category(text):
    text = text.lower()

    if "generative ai" in text or "agentic ai" in text or "blackwell" in text:
        return "Technology trend"
    if "customer" in text or "enterprise" in text or "adoption" in text:
        return "Customer behaviour shift"
    if "industry" in text or "market" in text or "cloud" in text:
        return "Industry development"

    return "General trend"


def run_intelligence_engine():
    documents = load_json(DEDUPLICATED_DATA_PATH)

    opportunities = []
    risks = []
    trends = []

    for doc in documents:
        text = f"{doc.get('title', '')} {doc.get('content', '')}"

        if not is_company_relevant(text):
            continue

        classifications = classify_document(doc)
        evidence = make_evidence(doc)

        if "opportunity" in classifications:
            opportunities.append({
                "title": doc.get("title", ""),
                "opportunity_type": opportunity_type(text),
                "description": "This document indicates a possible strategic opportunity for the company.",
                "impact_level": "High" if "growth" in text.lower() or "demand" in text.lower() else "Medium",
                "confidence_score": calculate_confidence(text, OPPORTUNITY_KEYWORDS),
                "evidence": [evidence],
            })

        if "risk" in classifications:
            risks.append({
                "title": doc.get("title", ""),
                "risk_category": risk_category(text),
                "description": "This document indicates a possible strategic risk for the company.",
                "severity_level": "High" if "threat" in text.lower() or "rival" in text.lower() else "Medium",
                "confidence_score": calculate_confidence(text, RISK_KEYWORDS),
                "evidence": [evidence],
            })

        if "trend" in classifications:
            trends.append({
                "title": doc.get("title", ""),
                "trend_category": trend_category(text),
                "description": "This document indicates a relevant market, technology, or industry trend.",
                "confidence_score": calculate_confidence(text, TREND_KEYWORDS),
                "evidence": [evidence],
            })

    save_json(opportunities, OPPORTUNITIES_PATH)
    save_json(risks, RISKS_PATH)
    save_json(trends, TRENDS_PATH)

    print("Strategic intelligence generation complete.")
    print(f"Documents analyzed: {len(documents)}")
    print(f"Opportunities identified: {len(opportunities)}")
    print(f"Risks identified: {len(risks)}")
    print(f"Trends identified: {len(trends)}")
    print(f"Saved opportunities to {OPPORTUNITIES_PATH}")
    print(f"Saved risks to {RISKS_PATH}")
    print(f"Saved trends to {TRENDS_PATH}")


if __name__ == "__main__":
    run_intelligence_engine()

