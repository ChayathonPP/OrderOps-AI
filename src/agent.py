import os
import operator
from typing import Annotated, Sequence, TypedDict, Union, Literal

from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from dotenv import load_dotenv

from .tools import get_order_details, issue_refund
from .rag import retrieve_policy

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

tools = [get_order_details, issue_refund, retrieve_policy]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

SYSTEM_PROMPT = """You are a helpful customer support agent for OrderOps AI.
You are authorized to take action, including issuing refunds, if the user's request complies with the refund policy.
If the retrieved policy supports the user's claim (e.g., missing items, wrong items), you MUST call the 'issue_refund' tool.
Do not be hesitant. If the conditions are met, ACT."""

def reasoner(state: AgentState):
    messages = state["messages"]
    response = llm_with_tools.invoke([SystemMessage(content=SYSTEM_PROMPT)] + list(messages))
    return {"messages": [response]}

def guardrail(state: AgentState):
    last_message = state["messages"][-1]
    
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return {}

    for tool_call in last_message.tool_calls:
        if tool_call["name"] == "issue_refund":
            amount = tool_call["args"].get("amount", 0)
            if amount > 500:
                print(f"GUARDRAIL TRIGGERED: Refund amount {amount} > 500")
                return {
                    "messages": [
                        AIMessage(content="FINAL_ANSWER: ESCALATE_TO_AGENT")
                    ]
                }
    
    return {}

workflow = StateGraph(AgentState)

workflow.add_node("reasoner", reasoner)
workflow.add_node("guardrail", guardrail)
workflow.add_node("tools", ToolNode(tools))

workflow.set_entry_point("reasoner")

def should_continue(state: AgentState) -> Literal["guardrail", "__end__"]:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "guardrail"
    return END

workflow.add_conditional_edges(
    "reasoner",
    should_continue
)

def check_guardrail_result(state: AgentState) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]
    
    if "FINAL_ANSWER: ESCALATE_TO_AGENT" in last_message.content:
        return END
    return "tools"

workflow.add_conditional_edges(
    "guardrail",
    check_guardrail_result
)

workflow.add_edge("tools", "reasoner")

app = workflow.compile()
