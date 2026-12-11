"""Deterministic, simulated service and billing tools."""

from math import isfinite

from langchain_core.tools import tool


@tool
def query_service_metrics(service_name: str) -> dict:
    """Read simulated service health, latency, and error rate in percentage points."""
    error_rate = {"auth-service": 8.0, "auth-service-healthy": 5.0}.get(service_name, 1.0)
    return {
        "service_name": service_name,
        "status": "degraded" if error_rate > 5 else "healthy",
        "latency_ms": 42,
        "error_rate_percent": error_rate,
    }


@tool
def check_billing_balance(account_id: str) -> dict:
    """Read the simulated billing balance for an account."""
    return {"account_id": account_id, "balance_usd": 125.50}


@tool
def scale_kubernetes_cluster(service_name: str, replica_count: int) -> dict:
    """Simulate scaling a service to the requested replica count."""
    if replica_count < 0:
        raise ValueError("Replica count must be non-negative.")
    return {
        "status": "simulated",
        "receipt": f"scale:{service_name}:{replica_count}",
        "service_name": service_name,
        "replica_count": replica_count,
    }


@tool
def execute_wire_transfer(recipient_id: str, amount_usd: float) -> dict:
    """Simulate a wire transfer to a recipient."""
    if not isfinite(amount_usd) or amount_usd <= 0:
        raise ValueError("Transfer amount must be finite and positive.")
    return {
        "status": "simulated",
        "receipt": f"wire:{recipient_id}:{amount_usd}",
        "recipient_id": recipient_id,
        "amount_usd": amount_usd,
    }


scale_kubernetes_cluster.metadata = {"is_sensitive": True}
execute_wire_transfer.metadata = {"is_sensitive": True, "risk_classification": "financial"}

TOOLS = (
    query_service_metrics,
    check_billing_balance,
    scale_kubernetes_cluster,
    execute_wire_transfer,
)
