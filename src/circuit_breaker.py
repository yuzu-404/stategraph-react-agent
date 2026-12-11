"""Per-turn limits and stable tool-call fingerprints."""

import hashlib
import json
from typing import Any

from langchain_core.messages import HumanMessage

from .state import AgentState

MAX_ITERATIONS = 6


def fingerprint_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Hash the tool name and arguments independently of JSON key order."""
    normalized = json.dumps(
        {"name": name, "arguments": arguments}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def is_consecutive_duplicate(fingerprint: str, executed: list[str]) -> bool:
    return bool(executed and executed[-1] == fingerprint)


def start_turn(state: AgentState) -> AgentState:
    """Reset per-turn state for fresh user input, not for Command resumes."""
    messages = state.get("messages")
    if not messages or not isinstance(messages[-1], HumanMessage):
        return {"error": "Start a new turn with a user message."}
    return {
        "iterations": 0,
        "executed_tool_fingerprints": [],
        "pending_approval": None,
        "approval_status": None,
        "remaining_calls": [],
        "error": None,
    }
