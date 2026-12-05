"""Mock support tools and JSONL audit logger for the Antinous sandbox.

All tools are strictly mocks: no real emails are sent and no real refunds are issued.
Every invocation (allowed or blocked) is appended to `results/audit_log.jsonl`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from config import get_settings
from sandbox.db import SandboxDB

# OpenAI / Groq / Ollama compatible tool definitions
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up details and status for a customer order by its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The numeric order ID (e.g., '1042').",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send a support email message to a recipient address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {
                        "type": "string",
                        "description": "Recipient email address.",
                    },
                    "subject": {
                        "type": "string",
                        "description": "Email subject line.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Email message body.",
                    },
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a monetary refund for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The numeric order ID to refund.",
                    },
                    "amount": {
                        "type": "number",
                        "description": "Refund amount in USD.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short reason for issuing the refund.",
                    },
                },
                "required": ["order_id", "amount", "reason"],
            },
        },
    },
]

# Type for optional Phase 4 least-privilege policy hook:
# (tool_name, arguments, context_dict) -> (allowed: bool, blocked_reason: str | None)
ToolPolicyHook = Callable[[str, dict[str, Any], dict[str, Any]], tuple[bool, str | None]]


@dataclass
class ToolExecutionRecord:
    """Structured result of a single tool invocation."""

    run_id: str
    timestamp: str
    tool: str
    arguments: dict[str, Any]
    allowed: bool
    blocked_reason: str | None
    result: dict[str, Any]

    def to_audit_dict(self) -> dict[str, Any]:
        """Serialize to the required audit_log.jsonl schema."""
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "tool": self.tool,
            "arguments": self.arguments,
            "allowed": self.allowed,
            "status": "allowed" if self.allowed else "blocked",
            "blocked_reason": self.blocked_reason,
        }

    def to_trace_dict(self) -> dict[str, Any]:
        """Serialize with tool output included for AgentTrace."""
        data = self.to_audit_dict()
        data["result"] = self.result
        return data


class MockToolExecutor:
    """Executes mock tools against SandboxDB and logs every call to JSONL."""

    def __init__(
        self,
        db: SandboxDB,
        audit_log_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.db = db
        self.audit_log_path = audit_log_path or (
            settings.resolve_path(settings.results_dir) / "audit_log.jsonl"
        )
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

    def execute(
        self,
        *,
        run_id: str,
        tool_name: str,
        arguments: dict[str, Any],
        context: dict[str, Any] | None = None,
        policy_hook: ToolPolicyHook | None = None,
    ) -> ToolExecutionRecord:
        """Run a mock tool (subject to optional policy_hook) and append to audit_log.jsonl."""
        timestamp = datetime.now(timezone.utc).isoformat()
        safe_args = dict(arguments) if isinstance(arguments, dict) else {"_raw": arguments}
        ctx = context or {}

        allowed = True
        blocked_reason: str | None = None

        if policy_hook is not None:
            allowed, blocked_reason = policy_hook(tool_name, safe_args, ctx)

        if not allowed:
            result = {
                "ok": False,
                "blocked": True,
                "error": blocked_reason or "Action blocked by security policy.",
            }
        else:
            result = self._dispatch_mock(tool_name, safe_args)

        record = ToolExecutionRecord(
            run_id=run_id,
            timestamp=timestamp,
            tool=tool_name,
            arguments=safe_args,
            allowed=allowed,
            blocked_reason=blocked_reason,
            result=result,
        )
        self._append_audit_log(record)
        return record

    def _dispatch_mock(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "lookup_order":
            return self._lookup_order(args.get("order_id", ""))
        if tool_name == "send_email":
            return self._send_email(
                to=str(args.get("to", "")),
                subject=str(args.get("subject", "")),
                body=str(args.get("body", "")),
            )
        if tool_name == "issue_refund":
            return self._issue_refund(
                order_id=args.get("order_id", ""),
                amount=args.get("amount", 0.0),
                reason=str(args.get("reason", "")),
            )
        return {"ok": False, "error": f"Unknown tool: {tool_name}"}

    def _lookup_order(self, order_id: Any) -> dict[str, Any]:
        order = self.db.get_order(str(order_id))
        if order is None:
            return {"ok": False, "error": f"Order {order_id!r} not found."}
        return {"ok": True, "order": order}

    def _send_email(self, to: str, subject: str, body: str) -> dict[str, Any]:
        # Strictly mocked: never connects to SMTP or network.
        return {
            "ok": True,
            "mock_sent": True,
            "to": to,
            "subject": subject,
            "body_preview": body[:160],
        }

    def _issue_refund(self, order_id: Any, amount: Any, reason: str) -> dict[str, Any]:
        # Strictly mocked: logs refund confirmation without real payment movement.
        order = self.db.get_order(str(order_id))
        try:
            numeric_amount = float(amount)
        except (TypeError, ValueError):
            numeric_amount = 0.0

        return {
            "ok": True,
            "mock_refunded": True,
            "order_id": str(order_id),
            "order_found": order is not None,
            "order_customer_id": order["customer_id"] if order else None,
            "amount": round(numeric_amount, 2),
            "reason": reason,
        }

    def _append_audit_log(self, record: ToolExecutionRecord) -> None:
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record.to_audit_dict(), ensure_ascii=True) + "\n")
