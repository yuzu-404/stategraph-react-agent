# AD 331 Week 6 — Step 2

## Initial prompt

~~~text
Implement Step 2 of my AD 331 Week 6 assignment in the current
stategraph-react-agent repo. Step 1 is complete: Python 3.11, uv,
dependencies, and empty source files are already set up.

Generate the working baseline directly in these files:

1. src/state.py
   Define a typed AgentState with LangGraph's add_messages reducer,
   an iteration counter, executed tool fingerprints, pending approval,
   and an APPROVED/REJECTED status. Add routing fields only as needed.
   Return state updates from nodes without mutating state in place.

2. src/tools.py
   Define four tools:
   - query_service_metrics(service_name): read-only
   - check_billing_balance(account_id): read-only
   - scale_kubernetes_cluster(service_name, replica_count): sensitive
   - execute_wire_transfer(recipient_id, amount_usd): sensitive

   Use deterministic simulated data and simulated action receipts.
   Mark sensitive tools with is_sensitive=True metadata. Do not add
   external Kubernetes, billing, or payment integrations.

3. src/circuit_breaker.py
   Fingerprint tool names and arguments with SHA-256 over normalized
   JSON with sorted keys. Detect identical consecutive tool calls.
   Enforce a hard maximum of six reasoning iterations per user turn.
   Keep conversational messages across turns and reset per-turn
   counters and fingerprints only when a new user turn starts.
   An approval resume must preserve the current turn's counters.

4. src/graph.py
   Build an explicit LangGraph StateGraph with agent_node,
   circuit_breaker_node, human_approval_gate, tool_executor_node,
   and error_node. Use conditional routing and an in-memory
   checkpointer keyed by a caller-supplied thread_id.

   Inject a tool-capable model into the graph builder so it can be
   verified with a fake model and without an API key. Support
   ChatOpenAI for the real app. Process tool calls in order and give
   each call its matching ToolMessage before asking the model to
   reason again. Handle unknown tools and tool errors cleanly.

   Use a dynamic interrupt() for each sensitive call. Include the
   tool name, arguments, and risk classification in the approval
   ticket. Resume on the same thread with Command(resume=...).
   Only APPROVED may reach the executor for that pending call.
   Rejection must record the denial, cancel remaining calls from
   that batch, and terminate with a clear message. If the model
   requests two sensitive calls, each needs its own approval.

Keep the implementation simple and reuse the installed dependencies.
Record this initial prompt and a factual summary of the generated
files in ai_prompt_log.md. Leave app.py, README.md, the test files,
and deployment work for later assignment steps.

Before finishing, run an import check and two small smoke checks with
a fake model: a safe tool call reaches completion, and a sensitive
call pauses then completes after approval on the same thread.
Fix any failures you find. Report the files changed and the exact
verification results. Stop after Step 2.
~~~

## Generated baseline

- [src/state.py](src/state.py) defines the message reducer, per-turn state, approval ticket and decision, and pending-call queue.
- [src/tools.py](src/tools.py) defines two simulated reads and two simulated sensitive actions. Sensitive tools carry `is_sensitive=True`; no external systems are called.
- [src/circuit_breaker.py](src/circuit_breaker.py) defines the six-iteration limit, SHA-256 fingerprints over sorted JSON, consecutive-repeat detection, and per-turn initialization without clearing messages.
- [src/graph.py](src/graph.py) compiles the graph with an in-memory checkpointer and either an injected model or ChatOpenAI. It processes calls in order, emits matching replies, and interrupts separately for each sensitive call. Rejection records the denial and closes all remaining calls without executing them.

## Step 3 — Review and verification

1. **State updates — PASS (source review).** Reviewed all four Step 2 modules. Graph nodes return partial updates instead of modifying checkpointed state in place. Messages use the `add_messages` reducer, and the executor returns new lists for the remaining calls and fingerprint history.
2. **Rejection — PASS (fake model).** Reused the Step 2 rejection scenario and checked the terminal checkpoint. Rejecting the first sensitive call recorded `REJECTED` and an explicit denial, returned matching cancellation messages for that call and both remaining calls, and ended with no pending node, new interrupt, tool execution, or model call.
3. **Normalized fingerprint — PASS (direct check).** Reused the Step 2 key-order assertion and compared both argument orders with the SHA-256 digest of the expected sorted, compact JSON.
4. **Thread isolation — PASS (temporary fake-model check).** Interleaved two caller-supplied thread IDs on one graph. Both paused on distinct calls. Rejecting beta left alpha's pending call intact; approving alpha on its original thread returned `scale:alpha:3`. Both histories stayed separate, and finishing alpha did not change beta's checkpoint.

No issues were found in the four assignment checks. No source or test files changed.

### Step 3 follow-up — Pylance findings

1. **Optional state fields were indexed directly.** Pylance flagged
   reads like `state["messages"]` because `AgentState` allows keys to
   be missing. I changed the code to read and check the value before
   indexing it, and added explicit checks for required node inputs.

2. **The approval ticket could be `None`.** The graph accessed ticket
   fields without first confirming the ticket existed. I added a guard
   so a missing ticket stops the call before prompting or executing.

After the fixes, the VS Code Problems panel was clear. The safe-call,
approval, rejection, and missing-ticket smoke checks passed.

**Before and after (excerpts from the Step 3 fixes):**

```python
# Before: indexed an optional AgentState key.
if not state.get("messages") or not isinstance(state["messages"][-1], HumanMessage):

# After: narrowed the local value before indexing the list.
messages = state.get("messages")
if not messages or not isinstance(messages[-1], HumanMessage):
```

```python
# Before: the ticket could be None when its fields were read.
ticket = state["pending_approval"]
decision = interrupt(ticket)

# After: checked for a ticket before interrupting or reading its fields.
ticket = state.get("pending_approval")
if ticket is None:
    return {"approval_status": "REJECTED", "error": "No pending approval. Tool calls canceled."}
decision = interrupt(ticket)
```

The final conformance pass moved the denial message and batch cancellation
to `abort_recovery`; the approval gate still rejects a missing ticket.

## Step 4 — Streamlit interface

[src/app.py](src/app.py) keeps the compiled chat graph and its in-memory
checkpointer in the browser session. The selected thread's checkpoint supplies
the conversation, node status, iteration count, and JSON inspector. Approval
buttons resume the selected paused thread; new chat input stays disabled until
the turn no longer has an interrupt. The separate demo graph uses a fake model
that repeats a metrics call missing its required argument, so no OpenAI key or
extra tool is needed. Normal chat uses ChatOpenAI; scaling and transfers remain
simulated. The graph and tools were not changed.

Verified from the repository root that
`uv run python -m streamlit run src/app.py` starts and its local health endpoint
returns `ok`. A temporary Streamlit AppTest run without an API key verified:
safe chat returned `latency_ms=42` at iteration 2; switching threads hid the
paused conversation, and switching back allowed approval of the original call;
a second sensitive call required its own approval; rejecting a batch showed the
denial, executed no calls, and re-enabled input. A fresh browser session had a
different default thread ID, displayed the key setup message, and ran the demo:
one validation failure followed by duplicate detection at iteration 2. No formal
test or deployment files were changed.
