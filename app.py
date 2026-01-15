import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from src.agent import app as agent_app
from src.ui_components import setup_page_config, render_sidebar, render_message, render_escalation_button

setup_page_config()
render_sidebar()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        SystemMessage(content="You are OrderOps AI, a helpful support assistant for LMWN (LineMan Wongnai). "
                              "You can check order status, issue refunds (if valid), and answer policy questions. "
                              "Be polite and concise.")
    ]

for msg in st.session_state["messages"]:
    if isinstance(msg, HumanMessage):
        render_message("user", msg.content)
    elif isinstance(msg, AIMessage):
        if msg.tool_calls:
            tools_str = ", ".join([t['name'] for t in msg.tool_calls])
            render_message("system", f"🛠️ Calling tools: {tools_str}...")
        elif msg.content:
            if "FINAL_ANSWER: ESCALATE_TO_AGENT" in msg.content:
                render_escalation_button()
            else:
                render_message("assistant", msg.content)

if prompt := st.chat_input("How can I help you today?"):
    render_message("user", prompt)
    st.session_state["messages"].append(HumanMessage(content=prompt))

    with st.spinner("Processing request..."):
        final_state = agent_app.invoke({"messages": st.session_state["messages"]})
        st.session_state["messages"] = final_state["messages"]
        st.rerun()
