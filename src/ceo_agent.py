import json
import os
import ollama

from src.config import (
    OPPORTUNITIES_PATH,
    RISKS_PATH,
    TRENDS_PATH,
    RECOMMENDATIONS_PATH,
    CEO_BRIEFING_PATH,
    LLM_MODEL,
)

from src.retrieval import search_documents


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def save_text(text, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def collect_evidence(items, max_sources=3):
    evidence = []
    seen = set()

    for item in items:
        for ev in item.get("evidence", []):
            title = ev.get("title", "")

            if title in seen:
                continue

            seen.add(title)

            evidence.append({
                "title": title,
                "source": ev.get("source", ""),
                "url": ev.get("url", ""),
                "text_excerpt": ev.get("text_excerpt", "")
            })

            if len(evidence) >= max_sources:
                return evidence

    return evidence


def generate_structured_recommendations(opportunities, risks, trends):
    top_opportunities = sorted(
        opportunities,
        key=lambda x: x.get("confidence_score", 0),
        reverse=True
    )[:5]

    top_risks = sorted(
        risks,
        key=lambda x: x.get("confidence_score", 0),
        reverse=True
    )[:5]

    top_trends = sorted(
        trends,
        key=lambda x: x.get("confidence_score", 0),
        reverse=True
    )[:5]

    recommendations = []

    if top_opportunities:
        main_opp = top_opportunities[0]

        recommendations.append({
            "recommendation": f"Prioritize investment in {main_opp.get('opportunity_type', 'high-impact opportunity').lower()} areas linked to: {main_opp.get('title', '')}",
            "strategic_reasoning": (
                f"The intelligence engine identified this as a major opportunity: "
                f"{main_opp.get('title', '')}. This suggests NVIDIA should convert the market signal "
                f"into a strategic growth initiative."
            ),
            "priority": "High" if main_opp.get("impact_level") == "High" else "Medium",
            "supporting_evidence": collect_evidence(top_opportunities, 3),
            "expected_impact": [
                "Revenue growth from high-demand AI infrastructure and enterprise markets",
                "Market differentiation through stronger platform positioning",
                "Customer acquisition from cloud, enterprise, and sovereign AI customers"
            ],
            "risk_assessment": {
                "financial_risk": "Investment may require significant product, infrastructure, and partnership spending.",
                "operational_risk": "Execution depends on supply capacity, technical delivery, and partner coordination.",
                "strategic_risk": "Competitors may respond quickly with alternative AI infrastructure solutions."
            },
            "risk_level": "Medium"
        })

    if top_risks:
        main_risk = top_risks[0]

        recommendations.append({
            "recommendation": f"Mitigate {main_risk.get('risk_category', 'strategic risk').lower()} related to: {main_risk.get('title', '')}",
            "strategic_reasoning": (
                f"The intelligence engine identified this as a major risk: "
                f"{main_risk.get('title', '')}. NVIDIA should act early to reduce exposure and protect "
                f"its competitive position."
            ),
            "priority": "High" if main_risk.get("severity_level") == "High" else "Medium",
            "supporting_evidence": collect_evidence(top_risks, 3),
            "expected_impact": [
                "Reduced exposure to competitive or regulatory disruption",
                "Stronger market resilience",
                "Improved customer confidence in NVIDIA's long-term platform stability"
            ],
            "risk_assessment": {
                "financial_risk": "Mitigation may require investment in compliance, software, pricing, or ecosystem support.",
                "operational_risk": "Requires coordination across product, legal, sales, and partner teams.",
                "strategic_risk": "Failure to respond could weaken NVIDIA's market leadership."
            },
            "risk_level": "High"
        })

    if top_trends:
        main_trend = top_trends[0]

        recommendations.append({
            "recommendation": f"Align product and partnership strategy with the trend: {main_trend.get('title', '')}",
            "strategic_reasoning": (
                f"The intelligence engine identified this trend: {main_trend.get('title', '')}. "
                f"This trend may shape future customer demand and industry competition."
            ),
            "priority": "Medium",
            "supporting_evidence": collect_evidence(top_trends, 3),
            "expected_impact": [
                "Better alignment with future market demand",
                "Market differentiation through earlier response to industry shifts",
                "Customer acquisition in emerging AI use cases"
            ],
            "risk_assessment": {
                "financial_risk": "Investment in emerging trends may not generate immediate returns.",
                "operational_risk": "New trend-driven initiatives may require new capabilities or partnerships.",
                "strategic_risk": "Ignoring the trend could allow competitors to capture emerging markets first."
            },
            "risk_level": "Medium"
        })

    return recommendations


def get_rag_context():
    queries = [
        "NVIDIA biggest competitive threats AI chips custom chips",
        "NVIDIA AI infrastructure growth opportunities Blackwell data center",
        "NVIDIA technology trends sovereign AI enterprise AI factory"
    ]

    context_items = []

    for query in queries:
        results = search_documents(query, n_results=3, mode="hybrid")

        for result in results:
            metadata = result["metadata"]

            context_items.append({
                "query": query,
                "title": metadata.get("title", ""),
                "source": metadata.get("source", ""),
                "url": metadata.get("url", ""),
                "text": result.get("text", "")[:500]
            })

    return context_items


def build_briefing_prompt(opportunities, risks, trends, rag_context):
    return f"""
You are NVIDIA's CEO strategic advisor.

ONLY use the evidence provided below.
Do not invent facts.

Write a concise executive CEO briefing under 250 words.

Answer:
1. What happened?
2. Why does it matter?
3. What should management do next?

Strategic Intelligence Summary:
- Opportunities identified: {len(opportunities)}
- Risks identified: {len(risks)}
- Trends identified: {len(trends)}

Retrieved Evidence from Knowledge Repository:
{json.dumps(rag_context, indent=2)}
"""


def call_llm(prompt):
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a strategic CEO advisor. Provide concise executive reasoning based only on supplied evidence."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.2,
            "num_predict": 700
        }
    )

    return response["message"]["content"]


def run_ceo_agent():
    print("Loading strategic intelligence outputs...")

    opportunities = load_json(OPPORTUNITIES_PATH)
    risks = load_json(RISKS_PATH)
    trends = load_json(TRENDS_PATH)

    print("Generating dynamic evidence-based recommendations...")
    recommendations = generate_structured_recommendations(opportunities, risks, trends)
    save_json(recommendations, RECOMMENDATIONS_PATH)

    print("Retrieving evidence for RAG-style CEO briefing...")
    rag_context = get_rag_context()

    print(f"Calling local LLM for CEO briefing: {LLM_MODEL}")
    prompt = build_briefing_prompt(opportunities, risks, trends, rag_context)
    briefing = call_llm(prompt)
    save_text(briefing, CEO_BRIEFING_PATH)

    print("CEO Agent complete.")
    print(f"Recommendations generated: {len(recommendations)}")
    print(f"RAG evidence items used: {len(rag_context)}")
    print(f"Saved recommendations to {RECOMMENDATIONS_PATH}")
    print(f"Saved CEO briefing to {CEO_BRIEFING_PATH}")


if __name__ == "__main__":
    run_ceo_agent()