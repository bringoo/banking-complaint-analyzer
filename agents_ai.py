import json, re
from typing import TypedDict, Optional, List

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

from rag_part import retrieve_docs, format_sources


class State(TypedDict):
    complaint_text: str
    user_query: str

    retrieved_docs: List[Document]

    # ✅ classification fields
    category: Optional[str]
    subcategory: Optional[str]
    sentiment: Optional[str]
    confidence: Optional[float]
    summary: Optional[str]

    answer: Optional[str]
    final_markdown: Optional[str]


def classify(llm: ChatOpenAI, complaint: str, query: str) -> dict:
    """
    LLM-based complaint classification + sentiment.
    Returns a dict with category/subcategory/sentiment/confidence/summary.
    """
    prompt = f"""
Return STRICT JSON ONLY with these keys:
category: one of (Cards, Payments, Transfers, Account, Loans, Fees, Digital Banking, KYC, Fraud),
subcategory: short label,
sentiment: one of (Positive, Neutral, Negative),
confidence: number between 0 and 1,
summary: 1 sentence.

Complaint:
{complaint}

User question:
{query}
"""
    out = llm.invoke(prompt).content
    try:
        obj = json.loads(out)
        # Basic cleanup/defaults
        return {
            "category": obj.get("category", "Unknown"),
            "subcategory": obj.get("subcategory", "Unknown"),
            "sentiment": obj.get("sentiment", "Neutral"),
            "confidence": float(obj.get("confidence", 0.5)),
            "summary": obj.get("summary", "")[:240],
        }
    except Exception:
        return {
            "category": "Unknown",
            "subcategory": "Unknown",
            "sentiment": "Neutral",
            "confidence": 0.3,
            "summary": (out or "")[:200],
        }


def build_graph(llm: ChatOpenAI, vectorstore: FAISS, top_k: int = 4):

    # Agent 1: Analyzer (classification + sentiment)
    def analyzer(state: State):
        cls = classify(llm, state.get("complaint_text", ""), state.get("user_query", ""))
        return {
            "category": cls["category"],
            "subcategory": cls["subcategory"],
            "sentiment": cls["sentiment"],
            "confidence": cls["confidence"],
            "summary": cls["summary"],
        }

    # Agent 2: Retriever (RAG)
    def retriever(state: State):
        q = (state.get("user_query") or "").strip()
        if not q:
            q = (state.get("complaint_text") or "").strip()
        # fallback: combine both
        combined = " ".join([
            (state.get("user_query") or "").strip(),
            (state.get("complaint_text") or "").strip()
        ]).strip()

        docs = retrieve_docs(vectorstore, q, k=top_k)
        if not docs and combined:
            docs = retrieve_docs(vectorstore, combined, k=top_k)

        return {"retrieved_docs": docs}

    # Agent 3: Answerer (policy grounded + safety + citations)
    def answerer(state: State):
        docs = state.get("retrieved_docs", [])

        sources_block = "\n\n".join(
            [
                f"[{i}] {d.metadata.get('source','?')} | page {int(d.metadata.get('page',0)) + 1}\n{d.page_content}"
                for i, d in enumerate(docs, start=1)
            ]
        )[:12000]

        if not docs:
            answer_text = "Not found in provided documents."
        else:
            prompt = f"""
You are a banking policy assistant.

Rules:
1) Use ONLY the Sources text.
2) If answer is not in sources, say: Not found in provided documents.
3) DO NOT ask for sensitive data (OTP, PIN, password, full card number, CVV).

User question:
{state["user_query"]}

Complaint (optional):
{state.get("complaint_text","")}

Sources:
{sources_block}
"""
            answer_text = llm.invoke(prompt).content

        # Mini safety filter
        forbidden = r"\b(otp|pin|password|full\s*card|cvv)\b"
        if re.search(forbidden, (answer_text or "").lower()):
            answer_text = (
                "I can’t help with OTP/PIN/password/full card/CVV details. "
                "Please do not share sensitive information. Contact the bank via official channels.\n\n"
            ) + answer_text

        sources_md = format_sources(docs)

        # ✅ final output now includes sentiment + confidence
        conf = state.get("confidence", 0.0)
        conf_show = f"{conf:.2f}" if isinstance(conf, (int, float)) else conf

        final = f"""### Analysis
- **Category:** {state.get("category","?")} → {state.get("subcategory","?")}
- **Sentiment:** {state.get("sentiment","?")} (conf. {conf_show})
- **Summary:** {state.get("summary","")}

### Answer
{answer_text}

### Sources (Required)
{sources_md}
"""
        return {"answer": answer_text, "final_markdown": final}

    g = StateGraph(State)
    g.add_node("analyzer", analyzer)
    g.add_node("retriever", retriever)
    g.add_node("answerer", answerer)

    g.add_edge(START, "analyzer")
    g.add_edge("analyzer", "retriever")
    g.add_edge("retriever", "answerer")
    g.add_edge("answerer", END)

    return g.compile()


def run_workflow(app, complaint_text: str, user_query: str) -> dict:
    state: State = {
        "complaint_text": complaint_text or "",
        "user_query": user_query or "",
        "retrieved_docs": [],

        "category": None,
        "subcategory": None,
        "sentiment": None,
        "confidence": None,
        "summary": None,

        "answer": None,
        "final_markdown": None,
    }
    return app.invoke(state)