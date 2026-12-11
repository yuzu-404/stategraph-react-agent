"""Streamlit interface for the checkpointed ReAct agent."""

import os
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.types import Command
from pydantic import SecretStr
from streamlit.errors import StreamlitSecretNotFoundError

repo_root = str(Path(__file__).resolve().parents[1])
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from src.graph import build_graph


@tool
def fail_demo_probe(service_name: str) -> str:
    """Raise a simulated outage for the circuit breaker demo."""
    raise RuntimeError(f"Simulated probe outage for {service_name}.")


class DuplicateCallModel:
    """Repeat the same demo tool call with valid arguments."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": fail_demo_probe.name,
                    "args": {"service_name": "auth-service"},
                    "id": f"demo-{len(messages)}",
                }
            ],
        )


def openai_key():
    load_dotenv()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("OPENAI_API_KEY", "")).strip()
    except StreamlitSecretNotFoundError:
        return ""


def show_checkpoint(snapshot):
    values = snapshot.values
    node = ", ".join(snapshot.next) or ("Turn complete" if values else "Not started")
    label = "Paused node" if snapshot.interrupts else "Current node"
    st.caption(f"{label}: {node} · Reasoning iterations: {values.get('iteration_count', 0)}")
    with st.expander("Checkpoint state"):
        st.json({
            **values,
            "messages": [message.model_dump(mode="json") for message in values.get("messages", [])],
        })


def show_history(snapshot):
    for message in snapshot.values.get("messages", []):
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage) and message.content:
            with st.chat_message("assistant"):
                st.write(message.content)
        elif isinstance(message, ToolMessage):
            status = "Error" if message.status == "error" else "Result"
            with st.expander(f"{status}: {message.name}"):
                st.code(message.content, language=None)


def run_demo():
    st.subheader("Circuit breaker demo")
    st.write("The fake model repeats an intentionally failing probe for the same service.")
    if "demo_graph" not in st.session_state:
        st.session_state.demo_graph = build_graph(DuplicateCallModel(), tools=(fail_demo_probe,))
    graph = st.session_state.demo_graph

    if st.button("Run demo"):
        st.session_state.demo_thread_id = f"demo-{uuid4().hex}"
        run_config: RunnableConfig = {"configurable": {"thread_id": st.session_state.demo_thread_id}}
        graph.invoke({"messages": [HumanMessage(content="Run the duplicate-call demo.")]}, run_config)
    if "demo_thread_id" in st.session_state:
        config: RunnableConfig = {"configurable": {"thread_id": st.session_state.demo_thread_id}}
        snapshot = graph.get_state(config)
        show_checkpoint(snapshot)
        show_history(snapshot)


def main():
    st.set_page_config(page_title="StateGraph Agent")
    st.title("StateGraph Agent")
    st.caption("Scaling and wire transfers are simulated.")
    if "default_thread_id" not in st.session_state:
        st.session_state.default_thread_id = uuid4().hex
    thread_id = st.sidebar.text_input("Thread ID", value=st.session_state.default_thread_id).strip()

    if st.sidebar.toggle("Circuit Breaker Test Trigger"):
        run_demo()

    if not thread_id:
        st.info("Enter a thread ID to start or reopen a chat.")
        return
    if "chat_graph" not in st.session_state:
        key = openai_key()
        if not key:
            st.info("Set OPENAI_API_KEY in the environment, a local .env file, or Streamlit secrets to use chat. The circuit breaker demo needs no key.")
            return
        st.session_state.chat_graph = build_graph(
            ChatOpenAI(model="gpt-4o-mini", api_key=SecretStr(key))
        )

    graph = st.session_state.chat_graph
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    show_checkpoint(snapshot)
    show_history(snapshot)

    paused = bool(snapshot.interrupts)
    ticket = snapshot.values.get("pending_approval")
    if paused and ticket is not None:
        interrupt_id = snapshot.interrupts[0].id
        with st.container(border=True):
            st.subheader("Approval required")
            st.text(ticket["tool_name"])
            st.caption(f"Risk: {ticket['risk_classification']}")
            if ticket["risk_classification"] == "financial":
                arguments = ticket["arguments"]
                st.text(f"Recipient: {arguments.get('recipient_id', 'Not provided')}")
                amount = arguments.get("amount_usd")
                if isinstance(amount, (int, float)) and not isinstance(amount, bool):
                    st.text(f"Amount: ${amount:,.2f} USD")
            st.json(ticket["arguments"])
            approve, reject = st.columns(2)
            approved = approve.button("Approve Action", key=f"approve:{thread_id}:{interrupt_id}")
            rejected = reject.button("Reject Action", key=f"reject:{thread_id}:{interrupt_id}")
        if approved or rejected:
            decision = "APPROVED" if approved else "REJECTED"
            graph.invoke(Command(resume=decision), config)
            st.rerun()

    prompt = st.chat_input("Message the agent", disabled=paused)
    if prompt and not paused:
        graph.invoke({"messages": [HumanMessage(content=prompt)]}, config)
        st.rerun()


if __name__ == "__main__":
    main()
