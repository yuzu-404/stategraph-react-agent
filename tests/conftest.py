"""Offline model and graph configuration shared by the graph tests."""

import pytest
from langchain_core.runnables import RunnableConfig


class FakeModel:
    def __init__(self, respond):
        self.respond = respond

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.respond(messages)


@pytest.fixture
def fake_model():
    return FakeModel


@pytest.fixture
def config() -> RunnableConfig:
    return {"configurable": {"thread_id": "test-thread"}}
