import streamlit as st

def setup_page_config():
    st.set_page_config(
        page_title="OrderOps AI - Autonomous Support",
        page_icon="🤖",
        layout="wide"
    )

def render_sidebar():
    with st.sidebar:
        st.header("OrderOps AI 🧠")
        st.markdown(
            "An autonomous agent powered by **LangGraph** and **RAG** (Qdrant)."
        )
        st.info("💡 Try asking: 'Where is my order?' or 'I need a refund'.")
        
        st.markdown("---")
        st.write("### Debug Info")
        if st.checkbox("Show internal thought process"):
            st.session_state["show_thoughts"] = True
        else:
            st.session_state["show_thoughts"] = False

def render_message(role, content):
    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
    elif role == "assistant":
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(content)
    elif role == "system":
        if st.session_state.get("show_thoughts"):
            with st.chat_message("system", avatar="⚙️"):
                st.markdown(f"*{content}*")

def render_escalation_button():
    st.error("⚠️ Complex Request Detected")
    st.markdown("### The agent cannot process this request automatically.")
    if st.button("🔴 Connect to Human Agent", use_container_width=True):
        st.toast("Connecting to support staff... (Simulation)", icon="👨‍💻")
