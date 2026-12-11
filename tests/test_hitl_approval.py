import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from src.graph import build_graph


@pytest.fixture
def start_sensitive(fake_model, config):
    def start(*, batch=False):
        calls = [
            {
                "name": "scale_kubernetes_cluster",
                "args": {"service_name": "api", "replica_count": 3},
                "id": "scale",
            },
        ]
        if batch:
            calls.append({
                "name": "execute_wire_transfer",
                "args": {"recipient_id": "demo", "amount_usd": 5},
                "id": "wire",
            })

        def respond(messages):
            if isinstance(messages[-1], HumanMessage):
                return AIMessage(content="", tool_calls=calls)
            return AIMessage(content="Action complete.")

        graph = build_graph(fake_model(respond))
        graph.invoke({"messages": [HumanMessage(content="Run sensitive action.")]}, config)
        return graph

    return start


def test_sensitive_call_pauses_before_execution(start_sensitive, config):
    graph = start_sensitive()
    paused = graph.get_state(config)
    assert paused.next == ("human_approval_gate",)
    assert len(paused.interrupts) == 1
    assert paused.interrupts[0].value == {
        "tool_name": "scale_kubernetes_cluster",
        "arguments": {"service_name": "api", "replica_count": 3},
        "risk_classification": "sensitive",
    }
    assert paused.values["iteration_count"] == 1
    assert paused.values["executed_tool_hashes"] == []
    assert not any(isinstance(message, ToolMessage) for message in paused.values["messages"])


def test_approval_resumes_same_thread_and_returns_receipt(start_sensitive, config):
    graph = start_sensitive()
    assert graph.get_state(config).next == ("human_approval_gate",)
    result = graph.invoke(Command(resume="APPROVED"), config)
    reply, final = result["messages"][-2:]
    assert result["approval_status"] == "APPROVED"
    assert result["iteration_count"] == 2
    assert isinstance(reply, ToolMessage)
    assert reply.tool_call_id == "scale" and reply.status == "success"
    assert json.loads(reply.content)["receipt"] == "scale:api:3"
    assert final.content == "Action complete."
    finished = graph.get_state(config)
    assert finished.next == ()
    assert not finished.interrupts


def test_rejection_cancels_pending_batch_and_ends(start_sensitive, config):
    graph = start_sensitive(batch=True)
    assert graph.get_state(config).next == ("human_approval_gate",)
    updates = list(graph.stream(Command(resume="REJECTED"), config, stream_mode="updates"))
    assert [node for update in updates for node in update] == ["human_approval_gate", "abort_recovery"]
    finished = graph.get_state(config)
    state = finished.values
    assert state["approval_status"] == "REJECTED"
    assert state["error"] == "Approval denied for scale_kubernetes_cluster. Remaining tool calls canceled."
    assert state["pending_approval"] is None
    assert state["remaining_calls"] == []
    assert state["executed_tool_hashes"] == []
    assert state["iteration_count"] == 1
    replies = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in replies] == [("scale", "error"), ("wire", "error")]
    assert "Approval denied" in state["messages"][-1].content
    assert finished.next == ()
    assert not finished.interrupts
