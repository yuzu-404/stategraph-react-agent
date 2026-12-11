"""Build a checkpointed ReAct graph with per-call human approval."""

import json
from functools import partial
from typing import Any

from langchain_core.messages import AIMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .circuit_breaker import (
    MAX_ITERATIONS,
    fingerprint_tool_call,
    is_consecutive_duplicate,
    start_turn,
)
from .state import AgentState
from .tools import TOOLS

def circuit_breaker_node(state: AgentState, *, tools_by_name: dict[str, BaseTool]) -> AgentState:
    """Check the next call for repetition and prepare approval if needed."""
    calls = state.get("remaining_calls")
    executed = state.get("executed_tool_hashes")
    if not calls or executed is None:
        return {"error": "Cannot check a tool call: missing call queue or fingerprint history."}
    call = calls[0]
    fingerprint = fingerprint_tool_call(call["name"], call["args"])
    if is_consecutive_duplicate(fingerprint, executed):
        return {"error": f"Stopped: consecutive duplicate tool call ({call['name']})."}

    tool = tools_by_name.get(call["name"])
    metadata = tool.metadata or {} if tool is not None else {}
    if metadata.get("is_sensitive"):
        return {
            "pending_approval": {
                "tool_name": call["name"],
                "arguments": call["args"],
                "risk_classification": (
                    "financial" if metadata.get("risk_classification") == "financial" else "sensitive"
                ),
            },
            "approval_status": None,
        }
    return {"pending_approval": None}


def human_approval_gate(state: AgentState) -> AgentState:
    """Pause for a decision; only the exact APPROVED value grants approval."""
    ticket = state.get("pending_approval")
    if ticket is None:
        return {"approval_status": "REJECTED"}
    decision = interrupt(ticket)
    if decision == "APPROVED":
        return {"approval_status": "APPROVED"}
    return {"approval_status": "REJECTED"}


def _tool_message(call: ToolCall, content: str, *, failed: bool = False) -> ToolMessage:
    return ToolMessage(
        content=content,
        name=call["name"],
        tool_call_id=call["id"],
        status="error" if failed else "success",
    )


def tool_executor_node(state: AgentState, *, tools_by_name: dict[str, BaseTool]) -> AgentState:
    """Execute one call and append its matching tool response."""
    calls = state.get("remaining_calls")
    executed = state.get("executed_tool_hashes")
    if not calls or executed is None:
        return {"error": "Cannot execute a tool call: missing call queue or fingerprint history."}
    call, *remaining = calls
    tool = tools_by_name.get(call["name"])
    if tool is None:
        message = _tool_message(call, f"Unknown tool: {call['name']}.", failed=True)
    else:
        try:
            result = tool.invoke(call["args"])
            message = _tool_message(call, json.dumps(result, sort_keys=True))
        except Exception as exc:
            message = _tool_message(call, f"Tool failed: {exc}", failed=True)

    return {
        "messages": [message],
        "remaining_calls": remaining,
        "pending_approval": None,
        "executed_tool_hashes": [
            *executed,
            fingerprint_tool_call(call["name"], call["args"]),
        ],
    }


def error_node(state: AgentState) -> AgentState:
    """Close any unanswered tool calls before ending the turn."""
    reason = state.get("error")
    if reason is None:
        raise RuntimeError("The error node requires a reason.")
    return _cancel_calls(state, reason)


def abort_recovery(state: AgentState) -> AgentState:
    """Record the approval denial, cancel the batch, and end the turn."""
    ticket = state.get("pending_approval")
    if ticket is None:
        reason = "No pending approval. Tool calls canceled."
    else:
        reason = f"Approval denied for {ticket['tool_name']}. Remaining tool calls canceled."
    return _cancel_calls(state, reason)


def _cancel_calls(state: AgentState, reason: str) -> AgentState:
    messages = [
        _tool_message(call, f"Not executed. {reason}", failed=True)
        for call in state.get("remaining_calls", [])
    ]
    return {
        "error": reason,
        "messages": [*messages, AIMessage(content=reason)],
        "remaining_calls": [],
        "pending_approval": None,
    }


def build_graph(model: Any = None, *, tools: tuple[BaseTool, ...] = TOOLS):
    """Compile the graph. Invoke it with a config containing configurable.thread_id.

    Pass a model with bind_tools() and invoke() to run without OpenAI credentials.
    Resume an interrupt on the same thread with Command(resume="APPROVED") or
    Command(resume="REJECTED").
    """
    if model is None:
        model = ChatOpenAI(model="gpt-4o-mini")
    bound_model = model.bind_tools(tools)
    tools_by_name = {tool.name: tool for tool in tools}

    def agent_node(state: AgentState) -> AgentState:
        iterations = state.get("iteration_count")
        messages = state.get("messages")
        if iterations is None or not messages:
            return {"error": "Cannot reason: missing iteration count or conversation history."}
        if iterations >= MAX_ITERATIONS:
            return {"error": f"Stopped: reached the limit of {MAX_ITERATIONS} reasoning iterations."}
        response = bound_model.invoke(messages)
        return {
            "messages": [response],
            "iteration_count": iterations + 1,
            "remaining_calls": list(response.tool_calls),
        }

    def after_agent(state: AgentState) -> str:
        if state.get("error"):
            return "error_node"
        return "circuit_breaker_node" if state.get("remaining_calls") else END

    def after_breaker(state: AgentState) -> str:
        if state.get("error"):
            return "error_node"
        return "human_approval_gate" if state.get("pending_approval") else "tool_executor_node"

    def after_executor(state: AgentState) -> str:
        if state.get("error"):
            return "error_node"
        return "circuit_breaker_node" if state.get("remaining_calls") else "agent_node"

    graph = StateGraph(AgentState)
    graph.add_node("start_turn", start_turn)
    graph.add_node("agent_node", agent_node)
    graph.add_node("circuit_breaker_node", partial(circuit_breaker_node, tools_by_name=tools_by_name))
    graph.add_node("human_approval_gate", human_approval_gate)
    graph.add_node("tool_executor_node", partial(tool_executor_node, tools_by_name=tools_by_name))
    graph.add_node("error_node", error_node)
    graph.add_node("abort_recovery", abort_recovery)

    graph.add_edge(START, "start_turn")
    graph.add_conditional_edges(
        "start_turn", lambda state: "error_node" if state.get("error") else "agent_node",
        ["error_node", "agent_node"],
    )
    graph.add_conditional_edges("agent_node", after_agent, ["error_node", "circuit_breaker_node", END])
    graph.add_conditional_edges(
        "circuit_breaker_node", after_breaker,
        ["error_node", "human_approval_gate", "tool_executor_node"],
    )
    graph.add_conditional_edges(
        "human_approval_gate",
        lambda state: "tool_executor_node" if state.get("approval_status") == "APPROVED" else "abort_recovery",
        ["tool_executor_node", "abort_recovery"],
    )
    graph.add_conditional_edges(
        "tool_executor_node",
        after_executor,
        ["error_node", "circuit_breaker_node", "agent_node"],
    )
    graph.add_edge("error_node", END)
    graph.add_edge("abort_recovery", END)
    return graph.compile(checkpointer=InMemorySaver())
