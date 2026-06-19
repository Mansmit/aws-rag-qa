"""
frontend/app.py
───────────────
Streamlit frontend for the AWS Customer Agreement RAG system.

This script runs as a SEPARATE process from FastAPI and communicates
with it exclusively via HTTP (using the `requests` library).

Two tabs are provided:
  1. 💬 Chat  – ask a question and view the answer with sources
  2. 📊 Analytics – view usage statistics from the /analytics endpoint

Run with:
    streamlit run frontend/app.py
"""

import requests
import streamlit as st
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AWS Agreement Q&A",
    page_icon="☁️",
    layout="wide",
)

# ── API base URL (defaults to local FastAPI server) ───────────────────────────
API_BASE = "http://localhost:8000"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("☁️ AWS Agreement RAG")
    st.markdown("---")

    st.subheader("⚙️ Setup")
    st.markdown(
        "Before asking questions you must first ingest the PDF document "
        "by clicking the button below."
    )

    if st.button("📄 Ingest Document", use_container_width=True):
        with st.spinner("Ingesting PDF… this may take a minute."):
            try:
                resp = requests.post(f"{API_BASE}/ingest", timeout=300)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"✅ {data['message']}")
                else:
                    st.error(f"❌ {resp.json().get('detail', 'Unknown error')}")
            except requests.exceptions.ConnectionError:
                st.error("❌ Cannot connect to the FastAPI server. Is it running?")

    st.markdown("---")
    st.caption("Model: microsoft/Phi-3-mini-4k-instruct  |  Embeddings: sentence-transformers/all-MiniLM-L6-v2")


# ── Main tabs ─────────────────────────────────────────────────────────────────
tab_chat, tab_analytics = st.tabs(["💬 Chat", "📊 Analytics"])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 – CHAT
# ════════════════════════════════════════════════════════════════════════════════
with tab_chat:
    st.header("Ask a Question")
    st.markdown(
        "Type a question about the **AWS Customer Agreement** below. "
        "The system retrieves relevant passages and uses Phi-3-mini-4k-instruct to answer."
    )

    # Persist chat history in session state
    if "messages" not in st.session_state:
        st.session_state.messages: list[dict] = []

    # Render existing conversation
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            # Show sources below assistant messages if present
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("📄 Source chunks used", expanded=False):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {i}:**")
                        st.text(src)
            if msg["role"] == "assistant":
                col1, col2 = st.columns([3, 1])
                with col2:
                    badge = "✅ Answered" if msg.get("answered") else "❓ Not Found"
                    color = "green" if msg.get("answered") else "orange"
                    st.markdown(
                        f"<span style='color:{color};font-weight:bold'>{badge}</span>",
                        unsafe_allow_html=True,
                    )
                with col1:
                    if msg.get("latency_ms") is not None:
                        st.caption(f"⏱ {msg['latency_ms']:.0f} ms")

    # Chat input
    if user_query := st.chat_input("Ask about the AWS Customer Agreement…"):
        # Show user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        # Call the API
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    resp = requests.post(
                        f"{API_BASE}/ask",
                        json={"query": user_query},
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        answer = data["answer"]
                        sources = data["sources"]
                        answered = data["answered"]
                        latency_ms = data["latency_ms"]

                        st.markdown(answer)

                        with st.expander("📄 Source chunks used", expanded=False):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Chunk {i}:**")
                                st.text(src)

                        col1, col2 = st.columns([3, 1])
                        with col2:
                            badge = "✅ Answered" if answered else "❓ Not Found"
                            color = "green" if answered else "orange"
                            st.markdown(
                                f"<span style='color:{color};font-weight:bold'>{badge}</span>",
                                unsafe_allow_html=True,
                            )
                        with col1:
                            st.caption(f"⏱ {latency_ms:.0f} ms")

                        # Save to session state
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                                "answered": answered,
                                "latency_ms": latency_ms,
                            }
                        )
                    elif resp.status_code == 503:
                        err = resp.json().get("detail", "Service unavailable.")
                        st.error(f"❌ {err}  \nPlease ingest the document first (sidebar).")
                    else:
                        st.error(f"❌ API error {resp.status_code}: {resp.json().get('detail')}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot reach the FastAPI server. Is it running on port 8000?")

    if st.button("🗑 Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 – ANALYTICS
# ════════════════════════════════════════════════════════════════════════════════
with tab_analytics:
    st.header("Usage Analytics")
    st.markdown("Live statistics from the SQLite query log.")

    if st.button("🔄 Refresh Analytics", use_container_width=False):
        st.rerun()

    try:
        resp = requests.get(f"{API_BASE}/analytics", timeout=30)

        if resp.status_code != 200:
            st.error(f"Failed to load analytics")
            st.write("Status code:", resp.status_code)
            st.write("Response text:", resp.text)
            st.stop()

        data = resp.json()

    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to the FastAPI server.")
        st.stop()

    # ── KPI row ───────────────────────────────────────────────────────────────
    rate = data["answer_rate"]
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Queries", rate["total"])
    col2.metric("Answered", rate["answered_count"])
    col3.metric("Not Found", rate["unanswered_count"])
    col4.metric("Answer Rate", f"{rate['answer_rate_pct']}%")

    st.metric("Avg Response Latency", f"{data['avg_latency_ms']} ms")

    st.markdown("---")

    # ── Daily query volume chart ───────────────────────────────────────────────
    st.subheader("📈 Query Volume Over Time")
    volume_data = data.get("query_volume_over_time", [])
    if volume_data:
        df_vol = pd.DataFrame(volume_data)
        df_vol["day"] = pd.to_datetime(df_vol["day"])
        df_vol = df_vol.set_index("day")
        st.bar_chart(df_vol["count"])
    else:
        st.info("No query data yet.")

    st.markdown("---")

    # ── Most frequent queries ─────────────────────────────────────────────────
    st.subheader("🔁 Most Frequently Asked Questions")
    frequent = data.get("most_frequent_queries", [])
    if frequent:
        df_freq = pd.DataFrame(frequent)
        st.dataframe(
            df_freq.style.bar(subset=["frequency"], color="#4CAF50"),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No queries logged yet.")

    st.markdown("---")

    # ── Unanswered queries ────────────────────────────────────────────────────
    st.subheader("❓ Queries Without an Answer in Context")
    unanswered = data.get("unanswered_queries", [])
    if unanswered:
        df_un = pd.DataFrame(unanswered)[["id", "query", "created_at"]]
        df_un.columns = ["ID", "Query", "Timestamp"]
        st.dataframe(df_un, use_container_width=True, hide_index=True)
    else:
        st.success("All queries were answered from the document context! 🎉")
