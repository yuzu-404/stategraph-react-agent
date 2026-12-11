import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph import build_graph


def test_safe_tool_runs_without_approval(fake_model, config):
    def respond(messages):
        if isinstance(messages[-1], HumanMessage):
            return AIMessage(content="", tool_calls=[
                {"name": "query_service_metrics", "args": {"service_name": "api"}, "id": "metrics"},
            ])
        reply = messages[-1]
        assert isinstance(reply, ToolMessage)
        assert reply.tool_call_id == "metrics"
        assert json.loads(reply.content)["latency_ms"] == 42
        return AIMessage(content="Metrics received.")

    graph = build_graph(fake_model(respond))
    updates = list(graph.stream(
        {"messages": [HumanMessage(content="Check API metrics.")]},
        config,
        stream_mode="updates",
    ))
    assert [node for update in updates for node in update] == [
        "start_turn", "agent_node", "circuit_breaker_node", "tool_executor_node", "agent_node",
    ]
    snapshot = graph.get_state(config)
    assert snapshot.next == ()
    assert not snapshot.interrupts
    assert snapshot.values["iteration_count"] == 2
    assert snapshot.values["messages"][-1].content == "Metrics received."


def test_follow_up_recalls_name_from_checkpoint(fake_model, config):
    def respond(messages):
        if messages[-1].content != "What is my name?":
            return AIMessage(content="I'll remember.")
        for message in messages[:-1]:
            if isinstance(message, HumanMessage) and isinstance(message.content, str):
                if message.content.startswith("My name is "):
                    return AIMessage(content=message.content.removeprefix("My name is "))
        return AIMessage(content="I don't know.")

    graph = build_graph(fake_model(respond))
    graph.invoke({"messages": [HumanMessage(content="My name is Riley")]}, config)
    result = graph.invoke({"messages": [HumanMessage(content="What is my name?")]}, config)
    assert result["messages"][-1].content == "Riley"
    assert result["iteration_count"] == 1
