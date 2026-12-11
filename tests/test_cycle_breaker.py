from hashlib import sha256

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.circuit_breaker import fingerprint_tool_call
from src.graph import build_graph


def test_distinct_tool_failures_stop_at_six_iterations(fake_model, config):
    model_calls = 0

    def respond(messages):
        nonlocal model_calls
        model_calls += 1
        # An integer is invalid for service_name; vary it to keep fingerprints distinct.
        return AIMessage(content="", tool_calls=[
            {
                "name": "query_service_metrics",
                "args": {"service_name": model_calls},
                "id": f"failure-{model_calls}",
            },
        ])

    graph = build_graph(fake_model(respond))
    updates = list(graph.stream(
        {"messages": [HumanMessage(content="Check metrics.")]}, config, stream_mode="updates",
    ))
    assert "error_node" in updates[-1]
    snapshot = graph.get_state(config)
    state = snapshot.values
    assert snapshot.next == ()
    assert model_calls == state["iterations"] == 6
    assert len(set(state["executed_tool_fingerprints"])) == 6
    replies = [message for message in state["messages"] if isinstance(message, ToolMessage)]
    assert len(replies) == 6
    assert all(reply.status == "error" and str(reply.content).startswith("Tool failed:") for reply in replies)
    assert "limit of 6 reasoning iterations" in state["messages"][-1].content


def test_reordered_arguments_route_duplicate_to_error_node(fake_model, config):
    name = "query_service_metrics"
    first = {"service_name": "api", "detail": "health"}
    reordered = {"detail": "health", "service_name": "api"}
    expected = sha256(
        b'{"arguments":{"detail":"health","service_name":"api"},"name":"query_service_metrics"}'
    ).hexdigest()
    assert fingerprint_tool_call(name, first) == fingerprint_tool_call(name, reordered) == expected

    def respond(messages):
        return AIMessage(content="", tool_calls=[
            {"name": name, "args": first, "id": "original"},
            {"name": name, "args": reordered, "id": "duplicate"},
        ])

    graph = build_graph(fake_model(respond))
    updates = list(graph.stream(
        {"messages": [HumanMessage(content="Check metrics twice.")]}, config, stream_mode="updates",
    ))
    assert sum("tool_executor_node" in update for update in updates) == 1
    assert "error_node" in updates[-1]
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert snapshot.values["executed_tool_fingerprints"] == [expected]
    replies = [m for m in snapshot.values["messages"] if isinstance(m, ToolMessage)]
    assert [(m.tool_call_id, m.status) for m in replies] == [
        ("original", "success"), ("duplicate", "error"),
    ]
    assert "consecutive duplicate tool call" in snapshot.values["messages"][-1].content
