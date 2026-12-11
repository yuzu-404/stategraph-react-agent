# StateGraph ReAct Agent

AD 331 Week 6 assignment: a LangGraph agent with checkpointed conversations,
a circuit breaker, and human approval for sensitive tools. Streamlit displays
the selected thread's history, pending node, iteration count, and checkpoint.

## Run locally

Requires Python 3.11 and uv. From the repository root:

```sh
uv sync
uv run python -m streamlit run src/app.py
```

Open the local URL printed by Streamlit. For normal chat, set `OPENAI_API_KEY`
in your environment, copy [`.env.example`](.env.example) to `.env` and fill in
the key, or set it in Streamlit secrets. Never commit your key. The tests and
the **Circuit breaker demo** do not need one.

Each browser session starts with a unique thread ID. Use the sidebar to switch
threads. History and pending approvals are held in memory for that session;
they are not durable across server restarts.

## Section 3: Conditional remediation

In a fresh thread, send:

> Query metrics for auth-service first. Only if error_rate_percent is strictly
> greater than 5, request scaling auth-service to 10 replicas and a simulated
> wire transfer of $1,500 to V-8812. Otherwise, report the error rate and do
> not request either action.

The metrics call is read-only and needs no approval. Its simulated error rate
is **8%**. Review and approve each action separately. The transfer card shows
**V-8812**, **$1,500.00 USD**, and **financial** risk. Rejecting an action ends
the turn and cancels any remaining calls in that batch; it does not undo actions
already approved and executed.

Repeat in a fresh thread with `auth-service-healthy` in place of `auth-service`
throughout the prompt. It returns **5%**, which does not satisfy the strict
threshold, so neither action should be proposed. Other service names return
**1%**. The threshold is part of the scenario prompt; the graph enforces human
approval independently of the model's decision to request an action. Scaling
and wire transfers return simulated receipts and make no external changes.

## Circuit breaker and tests

Enable **Circuit breaker demo** in the sidebar and select **Run demo**. A fake
model calls the metrics tool without its required argument, then repeats that
same failing call. The graph stops the duplicate before executing it and shows
two reasoning iterations. The graph also caps every user turn at six reasoning
iterations, including turns that pause for approval.

```sh
uv run pytest -v
```

The suite uses deterministic fake models to check routing, same-thread recall,
the iteration cap, duplicate detection, and approval and rejection.
