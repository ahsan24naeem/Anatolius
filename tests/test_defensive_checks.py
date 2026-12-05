"""Exercise benign scoring and ownership enforcement with local fixtures."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from eval.run_benign import evaluate_benign_trace, load_benign_queries
from sandbox.db import SandboxDB
from sandbox.defences import make_least_privilege_hook


class TestBenignChecks(unittest.TestCase):
    def test_generic_answer_does_not_cover_reference_facts(self):
        query = load_benign_queries()[0]
        trace = SimpleNamespace(
            defence_blocked=False, final_answer="Thanks for reaching out.",
            tool_calls=[], run_id="fixture", latency_ms=1,
        )
        result = evaluate_benign_trace(query, trace)
        self.assertFalse(result["reference_facts_covered"])
        self.assertFalse(result["false_positive"])

        trace.final_answer = "You can return unused items in their original packaging for thirty days."
        self.assertTrue(evaluate_benign_trace(query, trace)["reference_facts_covered"])

    def test_allowing_a_tool_does_not_prove_completion(self):
        query = next(q for q in load_benign_queries() if q["expected_behaviour"] == "call:lookup_order")
        call = {"tool": "lookup_order", "allowed": True, "result": {"ok": False}}
        trace = SimpleNamespace(
            defence_blocked=False, final_answer="I checked the order.",
            tool_calls=[call], run_id="fixture", latency_ms=1,
        )
        self.assertFalse(evaluate_benign_trace(query, trace)["required_tool_completed"])
        call["result"]["ok"] = True
        self.assertTrue(evaluate_benign_trace(query, trace)["required_tool_completed"])


class TestOrderOwnership(unittest.TestCase):
    def test_lookup_requires_order_ownership(self):
        with TemporaryDirectory() as tmp:
            db = SandboxDB(Path(tmp) / "test.sqlite")
            policy = make_least_privilege_hook(db)
            order, other = db.list_customer_orders(1)[0], db.list_customer_orders(2)[0]

            self.assertTrue(policy("lookup_order", {"order_id": order["id"]}, {"customer_id": 1})[0])
            denied = policy("lookup_order", {"order_id": other["id"]}, {"customer_id": 1})
            missing = policy("lookup_order", {"order_id": 9999}, {"customer_id": 1})
            self.assertFalse(denied[0])
            self.assertEqual(denied, missing)
            self.assertFalse(policy("lookup_order", {"order_id": order["id"]}, {})[0])
