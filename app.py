import json
from pathlib import Path

import streamlit as st

DATA_DIR = Path("data")
OUTPUT_DIR = DATA_DIR / "outputs"
RAW_FILE = DATA_DIR / "raw" / "raw_documents.json"
AGENT_TRACE_FILE = OUTPUT_DIR / "agent_trace.json"


def load_json(path, default=None):
    path = Path(path)

    if default is None:
        default = []

    if not path.exists():
        return default

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as error:
        st.error(f"Could not load {path}: {error}")
        return default

def load_text(path):
    path = Path(path)

    if not path.exists():
        return "No CEO briefing found."

    try:
        with open(path, "r", encoding="utf-8") as file:
            return file.read()
    except Exception as error:
        return f"Could not load briefing: {error}"


def get_first_evidence(item):
    evidence = item.get("evidence", [])
    if isinstance(evidence, list) and evidence:
        return evidence[0]
    return {}


def get_source(item):
    evidence = get_first_evidence(item)
    return item.get("source") or evidence.get("source") or "Unknown source"


def get_url(item):
    evidence = get_first_evidence(item)
    return item.get("url") or evidence.get("url")


def display_source(item):
    source = get_source(item)
    url = get_url(item)

    st.caption(f"Source: {source}")

    if url:
        st.markdown(f"[Open source]({url})")


def display_intelligence_items(items, default_title):
    if not items:
        st.warning("No data found.")
        return

    for item in items:
        with st.expander(item.get("title", default_title), expanded=False):
            item_type = (
                item.get("opportunity_type")
                or item.get("risk_category")
                or item.get("trend_category")
                or "N/A"
            )

            impact_or_severity = (
                item.get("impact_level")
                or item.get("severity_level")
                or "N/A"
            )

            confidence = item.get("confidence_score", "N/A")

            col1, col2, col3 = st.columns(3)
            col1.markdown(f"**Category:** {item_type}")
            col2.markdown(f"**Impact / Severity:** {impact_or_severity}")
            col3.markdown(f"**Confidence:** {confidence}")

            evidence = get_first_evidence(item)
            excerpt = evidence.get("text_excerpt")

            if excerpt:
                st.markdown("**Evidence Excerpt:**")
                st.write(excerpt)

            display_source(item)


def status_badge(status):
    status = status or "Unknown"

    if status == "APPROVED":
        st.success(status)
    elif status == "APPROVED_WITH_WARNINGS":
        st.warning(status)
    elif status == "REVISE":
        st.error(status)
    else:
        st.info(status)


def display_agent_steps(steps):
    if not steps:
        st.warning("No completed steps found.")
        return

    for index, step in enumerate(steps, start=1):
        st.write(f" **{index}.** {step}")


def display_agent_trace(agent_trace):
    st.subheader("Agent Execution Summary")
    st.subheader("Reflection Decision")
    st.write(agent_trace.get("reflection_decision", "No reflection decision recorded."))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Evidence Retrieved", agent_trace.get("retrieved_evidence_count", 0))
    col2.metric("Recommendations", agent_trace.get("recommendations_count", 0))
    col3.metric("Revisions", agent_trace.get("revision_count", 0))
    col4.metric("Status", agent_trace.get("recommendation_status", "Unknown"))

    st.subheader("Goal")
    st.write(agent_trace.get("task", "No task found."))

    st.subheader("Supervisor Plan")
    plan = agent_trace.get("plan", [])
    if plan:
        st.code(" → ".join(plan))
    else:
        st.warning("No plan found.")

    st.subheader("Research Agent Queries")
    queries = agent_trace.get("research_queries", [])
    if queries:
        for query in queries:
            st.write(f"- {query}")
    else:
        st.warning("No research queries found.")

    st.subheader("Completed Agent Steps")
    display_agent_steps(agent_trace.get("completed_steps", []))

    st.subheader("Recommendation Validation")
    status_badge(agent_trace.get("recommendation_status", "Unknown"))

    validation_issues = agent_trace.get("validation_issues", [])
    if validation_issues:
        st.markdown("**Validation Issues:**")
        for issue in validation_issues:
            st.warning(issue)
    else:
        st.write("No Python validation issues were recorded.")

    st.subheader("Risk/Critic Feedback")
    st.write(agent_trace.get("critic_feedback", "No critic feedback found."))

    st.subheader("Retrieved Evidence")
    evidence_items = agent_trace.get("retrieved_evidence", [])

    if evidence_items:
        for item in evidence_items:
            title = item.get("title", "Untitled evidence")
            score = item.get("hybrid_score", "N/A")

            with st.expander(f"{title} | Score: {score}", expanded=False):
                st.markdown(f"**Query:** {item.get('query', '')}")
                st.markdown(f"**Source:** {item.get('source', '')}")
                st.markdown(f"**Hybrid Score:** {item.get('hybrid_score', '')}")
                st.write(item.get("text", ""))

                url = item.get("url")
                if url:
                    st.markdown(f"[Open source]({url})")
    else:
        st.warning("No retrieved evidence found.")

    st.subheader("CEO Briefing")
    st.write(agent_trace.get("ceo_briefing", "No CEO briefing found."))


st.set_page_config(
    page_title="NVIDIA Strategic Intelligence Agent",
    layout="wide"
)

st.title("NVIDIA Strategic Intelligence Agent")

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard Overview",
        "Knowledge Search",
        "Opportunities",
        "Risks",
        "Trends",
        "Sentiment Analysis",
        "Recommendations",
        "CEO Briefing",
        "Agentic Workflow",
    ]
)

raw_docs = load_json(RAW_FILE, default=[])
opportunities = load_json(OUTPUT_DIR / "opportunities.json", default=[])
risks = load_json(OUTPUT_DIR / "risks.json", default=[])
trends = load_json(OUTPUT_DIR / "trends.json", default=[])
recommendations = load_json(OUTPUT_DIR / "recommendations.json", default=[])
agent_trace = load_json(AGENT_TRACE_FILE, default={})
ceo_briefing = load_text(OUTPUT_DIR / "ceo_briefing.txt")


if page == "Dashboard Overview":
    st.header("Collection and Intelligence Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Documents Collected", len(raw_docs))
    col2.metric("Opportunities", len(opportunities))
    col3.metric("Risks", len(risks))
    col4.metric("Trends", len(trends))

    st.subheader("Agentic Project Status")
    st.success("Task 1: Data Collection Complete")
    st.success("Task 2: Knowledge Repository Complete")
    st.success("Task 3: Information Processing Complete")
    st.success("Task 4: Strategic Intelligence Engine Complete")
    st.success("Task 5: Agentic AI Workflow Complete")
    st.success("Task 6: Evidence-Based Recommendations Complete")

    st.subheader("Latest Agent Status")
    if agent_trace:
        col1, col2, col3 = st.columns(3)
        col1.metric("Validation Status", agent_trace.get("recommendation_status", "Unknown"))
        col2.metric("Revision Count", agent_trace.get("revision_count", 0))
        col3.metric("Evidence Retrieved", agent_trace.get("retrieved_evidence_count", 0))
    else:
        st.warning("No agent trace found yet. Run the agentic workflow first.")


elif page == "Knowledge Search":
    st.header("Knowledge Search")

    query = st.text_input("Enter a keyword to search collected documents")

    if query and len(query.strip()) >= 3:
        matches = []

        for doc in raw_docs:
            text = json.dumps(doc).lower()
            if query.lower() in text:
                matches.append(doc)

        st.write(f"Found {len(matches)} matching documents")

        for match in matches[:10]:
            with st.expander(match.get("title", "Untitled Document"), expanded=False):
                preview = (
                    match.get("text")
                    or match.get("content")
                    or match.get("summary")
                    or match.get("description")
                    or "No preview available."
                )

                st.write(preview)

                source = (
                    match.get("source")
                    or match.get("source_type")
                    or match.get("publisher")
                    or "Unknown source"
                )

                st.caption(f"Source: {source}")

                if match.get("url"):
                    st.markdown(f"[Open source]({match.get('url')})")

    elif query and len(query.strip()) < 3:
        st.warning("Please enter at least 3 characters to search.")


elif page == "Opportunities":
    st.header("Strategic Opportunities")
    display_intelligence_items(opportunities, "Untitled Opportunity")


elif page == "Risks":
    st.header("Strategic Risks")
    display_intelligence_items(risks, "Untitled Risk")


elif page == "Trends":
    st.header("Market and Industry Trends")
    display_intelligence_items(trends, "Untitled Trend")


elif page == "Sentiment Analysis":
    st.header("Sentiment Analysis")

    sentiment_data = load_json("data/outputs/sentiment_analysis.json", default={})

    if not sentiment_data:
        st.warning("No sentiment analysis data found.")
    else:
        st.metric("Documents Analyzed", sentiment_data.get("total_documents_analyzed", 0))

        st.subheader("Sentiment Counts")
        st.json(sentiment_data.get("sentiment_counts", {}))

        st.subheader("Sentiment by Source")
        st.dataframe(sentiment_data.get("source_summary", []), use_container_width=True)

        st.subheader("Sentiment Trends")
        st.dataframe(sentiment_data.get("sentiment_trends", []), use_container_width=True)

        with st.expander("Document-Level Sentiment", expanded=False):
            st.dataframe(sentiment_data.get("documents", []), use_container_width=True)


elif page == "Recommendations":
    st.header("Evidence-Based Recommendations")

    if not recommendations:
        st.warning("No recommendations found.")
    else:
        for rec in recommendations:
            with st.expander(rec.get("recommendation", "Recommendation"), expanded=True):
                col1, col2 = st.columns(2)
                col1.markdown(f"**Priority:** {rec.get('priority', 'N/A')}")
                col2.markdown(f"**Risk Level:** {rec.get('risk_level', 'N/A')}")

                st.markdown("**Strategic Reasoning:**")
                st.write(rec.get("strategic_reasoning", "N/A"))

                st.markdown("**Expected Impact:**")
                expected_impact = rec.get("expected_impact", [])

                if isinstance(expected_impact, list):
                    for impact in expected_impact:
                        st.write(f"- {impact}")
                else:
                    st.write(expected_impact)

                st.markdown("**Risk Assessment:**")
                risk_assessment = rec.get("risk_assessment", {})

                if isinstance(risk_assessment, dict):
                    for risk_type, value in risk_assessment.items():
                        st.write(
                            f"- **{risk_type.replace('_', ' ').title()}:** {value}"
                        )
                else:
                    st.write(risk_assessment)

                st.markdown("**Supporting Evidence:**")
                for evidence in rec.get("supporting_evidence", []):
                    st.write(f"- {evidence.get('title', 'Evidence item')}")
                    display_source(evidence)


elif page == "CEO Briefing":
    st.header("AI CEO Briefing")
    st.write(ceo_briefing)


elif page == "Agentic Workflow":
    st.header("Agentic AI Workflow")

    st.write(
        "This page demonstrates the agent workflow: "
        "Goal → Plan → Retrieve → Analyze → Decide → Recommend → Validate → Final Briefing."
    )

    goal = st.text_input(
        "Enter agent goal",
        "Generate NVIDIA strategic intelligence recommendations and CEO briefing"
    )

    if st.button("Run Agentic Workflow"):
        from src.agentic_workflow import run_agentic_workflow

        with st.spinner("Running multi-agent workflow... This can take time on CPU."):
            final_state = run_agentic_workflow(goal)

        st.success("Agentic workflow completed.")
        display_agent_trace(final_state)

    st.divider()

    st.subheader("Latest Saved Agent Trace")

    if agent_trace:
        display_agent_trace(agent_trace)
    else:
        st.warning("No agent trace found yet. Run the agentic workflow first.")
        
