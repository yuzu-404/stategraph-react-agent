"""State shared by the agent, approval gate, and tool executor."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage, ToolCall
from langgraph.graph.message import add_messages

ApprovalStatus = Literal["APPROVED", "REJECTED"]


class ApprovalTicket(TypedDict):
    tool_name: str
    arguments: dict[str, Any]
    risk_classification: Literal["sensitive", "financial"]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    executed_tool_fingerprints: list[str]
    pending_approval: ApprovalTicket | None
    approval_status: ApprovalStatus | None
    remaining_calls: list[ToolCall]
    error: str | None
