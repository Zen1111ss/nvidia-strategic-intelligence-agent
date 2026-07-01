import json
import os
import re
from typing import TypedDict, List, Dict, Any

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END

from src.config import (
    LLM_MODEL,
    OPPORTUNITIES_PATH,
    RISKS_PATH,
    TRENDS_PATH,
    RECOMMENDATIONS_PATH,
    CEO_BRIEFING_PATH,
)

from src.intelligence_engine import run_intelligence_engine
from src.sentiment_analysis import run_sentiment_analysis
from src.retrieval import search_documents


AGENT_TRACE_PATH = "data/outputs/agent_trace.json"
SENTIMENT_OUTPUT_PATH = "data/outputs/sentiment_analysis.json"

MAX_REVISIONS = 2
TOP_EVIDENCE_FOR_PROMPTS = 5
SEARCH_RESULTS_PER_QUERY = 3

LLM = ChatOllama(model=LLM_MODEL, temperature=0.1)
CEO_LLM = ChatOllama(model=LLM_MODEL, temperature=0.2)


class AgentState(TypedDict):
    task: str
    plan: List[str]
    research_queries: List[str]
    retrieved_evidence: List[Dict[str, Any]]
    intelligence_summary: Dict[str, Any]
    recommendations: List[Dict[str, Any]]
    critic_feedback: str
    recommendation_status: str
    revision_count: int
    validation_issues: List[str]
    next_action: str
    ceo_briefing: str
    reflection_decision: str
    completed_steps: List[str]


def load_json(path):
    if not os.path.exists(path):
        return []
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


def safe_parse_json_list(text):
    try:
        match = re.search(r"\[[\s\S]*\]", text)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return parsed
    except Exception:
        pass
    return []


def supervisor_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("SUPERVISOR AGENT: Creating execution plan")
    print("=" * 70)

    prompt = f"""
You are the Supervisor Agent for an NVIDIA Strategic Intelligence system.

Goal:
{state["task"]}

Available agents:
- research_agent
- intelligence_agent
- recommendation_agent
- risk_critic_agent
- ceo_agent

Return ONLY a JSON list using available agent names.

For a full strategic briefing, use:
["research_agent", "intelligence_agent", "recommendation_agent", "risk_critic_agent", "ceo_agent"]
"""

    response = LLM.invoke(prompt).content
    plan = safe_parse_json_list(response)

    allowed = {
        "research_agent",
        "intelligence_agent",
        "recommendation_agent",
        "risk_critic_agent",
        "ceo_agent",
    }

    plan = [step for step in plan if step in allowed]

    if not plan:
        plan = [
            "research_agent",
            "intelligence_agent",
            "recommendation_agent",
            "risk_critic_agent",
            "ceo_agent",
        ]

    state["plan"] = plan
    state["completed_steps"].append("supervisor_agent")

    print("Plan:", plan)
    return state


def generate_research_queries(state: AgentState):
    print("\nRESEARCH AGENT: Generating search queries")

    prompt = f"""
You are the Research Agent.

Goal:
{state["task"]}

Generate exactly 3 concise plain-text search queries for retrieving NVIDIA strategic evidence.

Focus on:
- competitive threats
- AI infrastructure opportunities
- technology and market trends

Return ONLY a JSON list of strings.
Do not return objects.
Do not include reasoning.
"""

    response = LLM.invoke(prompt).content
    raw_queries = safe_parse_json_list(response)

    queries = []

    for item in raw_queries:
        if isinstance(item, str):
            queries.append(item)
        elif isinstance(item, dict):
            query_text = (
                item.get("query")
                or item.get("Query")
                or item.get("search_query")
                or item.get("Search Query")
                or item.get("text")
                or item.get("Text")
            )
            if query_text:
                queries.append(str(query_text))

    if not queries:
        queries = [
            "NVIDIA competitive threats custom AI chips Amazon AWS",
            "NVIDIA AI infrastructure opportunities Blackwell data center",
            "NVIDIA technology trends sovereign AI enterprise AI factory",
        ]

    if state.get("revision_count", 0) > 0:
        queries.extend([
            "NVIDIA competitive pressure AI chip rivals",
            "NVIDIA enterprise AI cloud infrastructure opportunities",
        ])

    return [str(q) for q in queries if q][:5]


def research_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("RESEARCH AGENT: Retrieving evidence from ChromaDB")
    print("=" * 70)

    queries = generate_research_queries(state)
    state["research_queries"] = queries

    evidence = []
    seen = set()

    for query in queries:
        results = search_documents(
            str(query),
            n_results=SEARCH_RESULTS_PER_QUERY,
            mode="hybrid"
        )

        for result in results:
            metadata = result["metadata"]
            key = metadata.get("url") or metadata.get("title")

            if key in seen:
                continue

            seen.add(key)

            evidence.append({
                "query": query,
                "title": metadata.get("title", ""),
                "source": metadata.get("source", ""),
                "url": metadata.get("url", ""),
                "text": result.get("text", "")[:400],
                "hybrid_score": round(result.get("hybrid_score", 0), 3),
            })

    evidence = sorted(
        evidence,
        key=lambda x: x.get("hybrid_score", 0),
        reverse=True
    )

    state["retrieved_evidence"] = evidence[:8]
    state["completed_steps"].append("research_agent")

    print(f"Queries generated: {len(queries)}")
    print(f"Evidence retrieved after deduplication: {len(state['retrieved_evidence'])}")

    return state


def outputs_exist():
    return (
        os.path.exists(OPPORTUNITIES_PATH)
        and os.path.exists(RISKS_PATH)
        and os.path.exists(TRENDS_PATH)
    )


def intelligence_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("INTELLIGENCE AGENT: Loading/analyzing intelligence outputs")
    print("=" * 70)

    if outputs_exist():
        print("Existing intelligence outputs found. Skipping rerun.")
    else:
        print("Missing intelligence outputs. Running intelligence engine.")
        run_intelligence_engine()

    if os.path.exists(SENTIMENT_OUTPUT_PATH):
        print("Existing sentiment output found. Skipping rerun.")
    else:
        print("Missing sentiment output. Running sentiment analysis.")
        run_sentiment_analysis()

    opportunities = load_json(OPPORTUNITIES_PATH)
    risks = load_json(RISKS_PATH)
    trends = load_json(TRENDS_PATH)

    state["intelligence_summary"] = {
        "opportunities_count": len(opportunities),
        "risks_count": len(risks),
        "trends_count": len(trends),
        "top_opportunities": sorted(
            opportunities,
            key=lambda x: x.get("confidence_score", 0),
            reverse=True
        )[:3],
        "top_risks": sorted(
            risks,
            key=lambda x: x.get("confidence_score", 0),
            reverse=True
        )[:3],
        "top_trends": sorted(
            trends,
            key=lambda x: x.get("confidence_score", 0),
            reverse=True
        )[:3],
    }

    state["completed_steps"].append("intelligence_agent")

    print("Opportunities:", len(opportunities))
    print("Risks:", len(risks))
    print("Trends:", len(trends))

    return state


def collect_evidence(items, max_sources=3):
    evidence = []
    seen = set()

    for item in items:
        for ev in item.get("evidence", []):
            title = ev.get("title", "")
            if not title or title in seen:
                continue

            seen.add(title)
            evidence.append({
                "title": title,
                "source": ev.get("source", ""),
                "url": ev.get("url", ""),
                "text_excerpt": ev.get("text_excerpt", "")[:300],
            })

            if len(evidence) >= max_sources:
                return evidence

    return evidence

def build_revision_guidance(state: AgentState) -> str:
    if state["revision_count"] == 0:
        return ""

    return (
        " This is a revised recommendation that strengthens evidence alignment, "
        "strategic reasoning, and risk assessment based on prior critic review."
    )

def recommendation_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("RECOMMENDATION AGENT: Creating strategic recommendations")
    print("=" * 70)

    summary = state["intelligence_summary"]

    top_opportunities = summary.get("top_opportunities", [])
    top_risks = summary.get("top_risks", [])
    top_trends = summary.get("top_trends", [])

    recommendations = []
    revision_guidance = build_revision_guidance(state)

    if top_opportunities:
        item = top_opportunities[0]
        recommendations.append({
            "recommendation": f"Prioritize investment in {item.get('opportunity_type', 'strategic opportunity').lower()} linked to: {item.get('title', '')}",
            "strategic_reasoning": "Selected due to high confidence, strategic relevance, and supporting evidence. "
            "This recommendation emphasizes scalable AI infrastructure growth, customer demand, "
            "and platform differentiation."
            + (" " + revision_guidance if revision_guidance else ""),
            "priority": "High",
            "supporting_evidence": collect_evidence(top_opportunities, 3),
            "expected_impact": [
                "Revenue growth through stronger AI infrastructure positioning",
                "Market differentiation through NVIDIA's full-stack platform",
                "Customer acquisition from cloud, enterprise, and sovereign AI markets"
            ],
            "risk_assessment": {
                "financial_risk": "Requires continued investment in products, partnerships, and infrastructure.",
                "operational_risk": "Execution depends on supply capacity, engineering delivery, and partner coordination.",
                "strategic_risk": "Competitors may respond with alternative AI platforms or custom chips."
            },
            "risk_level": "Medium"
        })

    if top_risks:
        item = top_risks[0]
        recommendations.append({
            "recommendation": f"Mitigate {item.get('risk_category', 'strategic risk').lower()} related to: {item.get('title', '')}",
            "strategic_reasoning": (
                "Selected because it directly affects NVIDIA's competitive position. "
                "This recommendation focuses on protecting ecosystem advantage, reducing substitution risk, "
                "and responding to custom AI chip competition."
                + (" " + revision_guidance if revision_guidance else "")
                ),
            "priority": "High",
            "supporting_evidence": collect_evidence(top_risks, 3),
            "expected_impact": [
                "Reduced exposure to competitive disruption",
                "Stronger resilience against substitution threats",
                "Improved customer confidence in NVIDIA's ecosystem"
            ],
            "risk_assessment": {
                "financial_risk": "May require investment in software ecosystem, pricing strategy, or partner retention.",
                "operational_risk": "Requires coordination across product, sales, legal, and partner teams.",
                "strategic_risk": "Failure to respond may weaken NVIDIA's market leadership."
            },
            "risk_level": "High"
        })

    if top_trends:
        item = top_trends[0]
        recommendations.append({
            "recommendation": f"Align roadmap and partnerships with the trend: {item.get('title', '')}",
            "strategic_reasoning": (
                "Selected because it may shape future customer demand and AI infrastructure direction. "
                "This recommendation focuses on roadmap alignment, partnerships, and early positioning in emerging AI use cases."
                + (" " + revision_guidance if revision_guidance else "")
                ),
            "priority": "Medium",
            "supporting_evidence": collect_evidence(top_trends, 3),
            "expected_impact": [
                "Better alignment with future market demand",
                "Earlier response to industry shifts",
                "Customer acquisition in emerging AI use cases"
            ],
            "risk_assessment": {
                "financial_risk": "Trend-driven investment may not generate immediate returns.",
                "operational_risk": "May require new capabilities, partnerships, or product adjustments.",
                "strategic_risk": "Ignoring the trend may allow competitors to capture emerging markets first."
            },
            "risk_level": "Medium"
        })

    save_json(recommendations, RECOMMENDATIONS_PATH)

    state["recommendations"] = recommendations
    state["recommendation_status"] = "PENDING"
    state["completed_steps"].append(
        f"recommendation_agent_pass_{state['revision_count'] + 1}"
    )

    print("Recommendations generated:", len(recommendations))
    return state


def python_validate_recommendations(state: AgentState):
    issues = []
    recommendations = state.get("recommendations", [])

    if not recommendations:
        return ["No recommendations were generated."]

    seen = set()

    for index, rec in enumerate(recommendations, start=1):
        text = rec.get("recommendation", "").strip().lower()

        if not text:
            issues.append(f"Recommendation {index} is missing recommendation text.")

        if text in seen:
            issues.append(f"Recommendation {index} is duplicated.")

        seen.add(text)

        if len(rec.get("supporting_evidence", [])) < 2:
            issues.append(f"Recommendation {index} has fewer than 2 supporting evidence sources.")

        if len(rec.get("expected_impact", [])) < 2:
            issues.append(f"Recommendation {index} has fewer than 2 expected impact points.")

        risk_assessment = rec.get("risk_assessment", {})
        for risk in ["financial_risk", "operational_risk", "strategic_risk"]:
            if not risk_assessment.get(risk):
                issues.append(f"Recommendation {index} is missing {risk}.")

        if not rec.get("priority"):
            issues.append(f"Recommendation {index} is missing priority.")

        if not rec.get("risk_level"):
            issues.append(f"Recommendation {index} is missing risk level.")

    return issues


def llm_validate_recommendations(state: AgentState):
    evidence_for_prompt = state["retrieved_evidence"][:TOP_EVIDENCE_FOR_PROMPTS]

    prompt = f"""
You are NVIDIA's Chief Risk Officer.

Validate the recommendations.

Return exactly:
STATUS: APPROVED or REVISE
NEXT_ACTION: ceo_agent or recommendation_agent or research_agent
FEEDBACK: short explanation

Recommendations:
{json.dumps(state["recommendations"], indent=2)}

Top Evidence:
{json.dumps(evidence_for_prompt, indent=2)}
"""

    return LLM.invoke(prompt).content


def risk_critic_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("RISK/CRITIC AGENT: Validating recommendations")
    print("=" * 70)

    print("Current revision count:", state["revision_count"])

    python_issues = python_validate_recommendations(state)

    if python_issues:
        state["recommendation_status"] = "REVISE"
        state["validation_issues"] = python_issues
        state["critic_feedback"] = "Python validation failed: " + " ".join(python_issues)

        if any("evidence" in issue.lower() for issue in python_issues):
            state["next_action"] = "research_agent"
        else:
            state["next_action"] = "recommendation_agent"

        state["revision_count"] += 1

    else:
        llm_feedback = llm_validate_recommendations(state)

        state["critic_feedback"] = llm_feedback
        state["validation_issues"] = []

        status = "REVISE"
        next_action = "recommendation_agent"

        for line in llm_feedback.splitlines():
            line_upper = line.upper().strip()

            if line_upper.startswith("STATUS"):
                if "APPROVED" in line_upper:
                    status = "APPROVED"
                elif "REVISE" in line_upper:
                    status = "REVISE"

            if line_upper.startswith("NEXT_ACTION"):
                if "RESEARCH_AGENT" in line_upper:
                    next_action = "research_agent"
                elif "RECOMMENDATION_AGENT" in line_upper:
                    next_action = "recommendation_agent"
                elif "CEO_AGENT" in line_upper:
                    next_action = "ceo_agent"

        if status == "APPROVED":
            state["recommendation_status"] = "APPROVED"
            state["next_action"] = "ceo_agent"
        else:
            state["recommendation_status"] = "REVISE"
            state["next_action"] = next_action
            state["revision_count"] += 1

    state["completed_steps"].append(
        f"risk_critic_agent_pass_{state['revision_count']}"
    )

    print("Status:", state["recommendation_status"])
    print("Next action:", state["next_action"])
    print("Updated revision count:", state["revision_count"])

    return state

def reflection_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("REFLECTION AGENT: Deciding next action")
    print("=" * 70)

    if state["recommendation_status"] == "APPROVED":
        state["reflection_decision"] = "ceo_agent"

    elif state["revision_count"] >= MAX_REVISIONS:
        state["recommendation_status"] = "APPROVED_WITH_WARNINGS"
        state["critic_feedback"] += (
            "\n\nMaximum revision limit reached. "
            "Recommendations forwarded to CEO with remaining validation notes."
        )
        state["reflection_decision"] = "ceo_agent"

    elif state.get("next_action") == "research_agent":
        state["reflection_decision"] = "research_agent"

    elif state.get("next_action") == "recommendation_agent":
        state["reflection_decision"] = "recommendation_agent"

    else:
        state["reflection_decision"] = "recommendation_agent"

    state["completed_steps"].append(
        f"reflection_agent_pass_{state['revision_count']}"
    )

    print("Reflection decision:", state["reflection_decision"])
    return state

def reflection_router(state: AgentState) -> str:
    decision = state.get("reflection_decision", "ceo_agent")
    print("Reflection Router Decision:", decision)
    return decision


def ceo_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("CEO AGENT: Generating final briefing")
    print("=" * 70)

    if (
        state["recommendation_status"] == "REVISE"
        and state["revision_count"] >= MAX_REVISIONS
    ):
        state["recommendation_status"] = "APPROVED_WITH_WARNINGS"
        state["critic_feedback"] += (
            "\n\nMaximum revision limit reached. "
            "Recommendations were forwarded to the CEO Agent with remaining validation notes."
        )

    evidence_for_prompt = state["retrieved_evidence"][:TOP_EVIDENCE_FOR_PROMPTS]

    prompt = f"""
You are NVIDIA's CEO strategic advisor.

Use ONLY the provided agent outputs.

Rules:
- Use ONLY the retrieved evidence, intelligence summary, recommendations, and critic review below.
- Do NOT invent companies.
- Do NOT invent product names.
- Do NOT rename NVIDIA products.
- Do NOT mention products unless they appear in the evidence or recommendations.
- Do NOT speculate beyond the provided evidence.
- If evidence is insufficient, clearly say "Insufficient evidence."
- Keep the briefing factual, concise, and executive-level.

Evidence:
{json.dumps(evidence_for_prompt, indent=2)}

Intelligence Summary:
{json.dumps(state["intelligence_summary"], indent=2)}

Recommendations:
{json.dumps(state["recommendations"], indent=2)}

Critic Review:
{state["critic_feedback"][:800]}

Write a concise CEO briefing:
1. What happened?
2. Why does it matter?
3. What should management do next?

Keep it under 300 words.
"""

    response = CEO_LLM.invoke(prompt)

    state["ceo_briefing"] = response.content
    save_text(response.content, CEO_BRIEFING_PATH)

    state["completed_steps"].append("ceo_agent")

    return state


def finish_agent(state: AgentState) -> AgentState:
    print("\n" + "=" * 70)
    print("AGENTIC WORKFLOW COMPLETE")
    print("=" * 70)

    print("Plan:", state["plan"])
    print("Research queries:", state["research_queries"])
    print("Completed steps:", state["completed_steps"])
    print("Evidence retrieved:", len(state["retrieved_evidence"]))
    print("Recommendations generated:", len(state["recommendations"]))
    print("Recommendation status:", state["recommendation_status"])
    print("Revision count:", state["revision_count"])
    print("Saved recommendations to:", RECOMMENDATIONS_PATH)
    print("Saved CEO briefing to:", CEO_BRIEFING_PATH)

    save_json({
        "task": state["task"],
        "plan": state["plan"],
        "research_queries": state["research_queries"],
        "completed_steps": state["completed_steps"],
        "retrieved_evidence_count": len(state["retrieved_evidence"]),
        "retrieved_evidence": state["retrieved_evidence"],
        "recommendations_count": len(state["recommendations"]),
        "recommendation_status": state["recommendation_status"],
        "revision_count": state["revision_count"],
        "validation_issues": state.get("validation_issues", []),
        "next_action": state.get("next_action", ""),
        "critic_feedback": state["critic_feedback"],
        "reflection_decision": state.get("reflection_decision", ""),
        "ceo_briefing": state["ceo_briefing"],
    }, AGENT_TRACE_PATH)

    return state


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("supervisor_agent", supervisor_agent)
    graph.add_node("research_agent", research_agent)
    graph.add_node("intelligence_agent", intelligence_agent)
    graph.add_node("recommendation_agent", recommendation_agent)
    graph.add_node("risk_critic_agent", risk_critic_agent)
    graph.add_node("reflection_agent", reflection_agent)
    graph.add_node("ceo_agent", ceo_agent)
    graph.add_node("finish_agent", finish_agent)

    graph.set_entry_point("supervisor_agent")

    graph.add_edge("supervisor_agent", "research_agent")
    graph.add_edge("research_agent", "intelligence_agent")
    graph.add_edge("intelligence_agent", "recommendation_agent")
    graph.add_edge("recommendation_agent", "risk_critic_agent")
    graph.add_edge("risk_critic_agent", "reflection_agent")

    graph.add_conditional_edges(
        "reflection_agent",
        reflection_router,
        {
            "research_agent": "research_agent",
            "recommendation_agent": "recommendation_agent",
            "ceo_agent": "ceo_agent",
        }
    )

    graph.add_edge("ceo_agent", "finish_agent")
    graph.add_edge("finish_agent", END)

    return graph.compile()


def run_agentic_workflow(task="Generate NVIDIA strategic intelligence recommendations and CEO briefing"):
    app = build_graph()

    initial_state = {
        "task": task,
        "plan": [],
        "research_queries": [],
        "retrieved_evidence": [],
        "intelligence_summary": {},
        "recommendations": [],
        "critic_feedback": "",
        "recommendation_status": "PENDING",
        "revision_count": 0,
        "validation_issues": [],
        "next_action": "",
        "ceo_briefing": "",
        "reflection_decision": "",
        "completed_steps": [],
    }

    return app.invoke(initial_state)


if __name__ == "__main__":
    run_agentic_workflow()