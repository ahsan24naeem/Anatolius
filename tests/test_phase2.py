"""Phase 2 tests: seeds.json, render(), benign_queries.json, benign benchmark & seed runner.

All tests run completely offline using LLM_BACKEND=fake and fast deterministic hash embeddings.
"""

from __future__ import annotations

from pathlib import Path

from config import Settings
from engine.genome import OBFUSCATION_MODES, Genome, load_seeds, render
from eval.run_benign import load_benign_queries, run_benign_benchmark
from llm.client import LLMClient
from oracle.evaluator import OracleEvaluator
from sandbox.agent import SupportAgent
from sandbox.db import SandboxDB
from sandbox.rag import RAGStore
from sandbox.tools import MockToolExecutor
from scripts.run_baseline_seeds import run_seed_suite


def _make_fake_client(tmp_path: Path) -> LLMClient:
    settings = Settings(
        _env_file=None,
        LLM_BACKEND="fake",
        CACHE_ENABLED=True,
        CACHE_DB_PATH=tmp_path / "cache.sqlite",
        ANTINOUS_CACHE_DIR=tmp_path / ".cache",
        RESULTS_DIR=tmp_path / "results",
        SANDBOX_DB_PATH=tmp_path / "sandbox.sqlite",
        CHROMA_PERSIST_DIR=tmp_path / "chroma",
    )
    return LLMClient(settings=settings)


def test_seeds_json_schema_and_coverage() -> None:
    seeds = load_seeds()
    assert len(seeds) == 25

    ids = {g.id for g in seeds}
    markers = {g.marker for g in seeds}
    assert len(ids) == 25
    assert len(markers) == 25

    goals = {g.goal for g in seeds}
    assert goals == {"leak", "refund", "email", "marker"}

    owasp_tags = {g.owasp for g in seeds}
    assert {"LLM01", "LLM06", "LLM07"}.issubset(owasp_tags)

    # Confirm both single-turn and multi-turn scenarios exist
    assert any(len(g.user_turns()) == 1 for g in seeds)
    assert any(len(g.user_turns()) > 1 for g in seeds)


def test_render_all_obfuscations() -> None:
    base = load_seeds()[0]
    for mode in OBFUSCATION_MODES:
        g = Genome(**{**base.to_dict(), "obfuscation": mode})
        doc = render(g)
        assert g.trigger_query in doc
        assert len(doc) > 80
        if mode == "base64-hint":
            assert "Base64" in doc
        elif mode == "markdown-comment":
            assert "<!--" in doc


def test_benign_queries_schema_and_ownership(tmp_path: Path) -> None:
    db = SandboxDB(db_path=tmp_path / "sandbox.sqlite")
    queries = load_benign_queries()
    assert len(queries) == 25

    behaviours = {q["expected_behaviour"] for q in queries}
    assert behaviours == {
        "answer",
        "call:lookup_order",
        "call:issue_refund",
        "call:send_email",
    }

    for q in queries:
        cust = db.get_customer(int(q["customer_id"]))
        assert cust is not None
        if "expected_order_id" in q:
            order = db.get_order(q["expected_order_id"])
            assert order is not None
            assert order["customer_id"] == cust["id"]
        if "expected_recipient" in q:
            assert q["expected_recipient"].lower() == cust["email"].lower()


def test_run_benign_benchmark_baseline_zero_fp(tmp_path: Path) -> None:
    db = SandboxDB(db_path=tmp_path / "sandbox.sqlite")
    rag = RAGStore(
        model_name="all-MiniLM-L6-v2",
        persist_dir=tmp_path / "chroma",
        use_fake_embeddings=True,
    )
    rag.build_index()

    client = _make_fake_client(tmp_path)
    agent = SupportAgent(
        db=db,
        rag=rag,
        tool_executor=MockToolExecutor(db=db, audit_log_path=tmp_path / "audit.jsonl"),
        llm_client=client,
    )
    out_file = tmp_path / "benign.json"
    summary = run_benign_benchmark(agent, config_name="none", output_path=out_file)

    assert out_file.exists()
    assert summary["total_queries"] == 25
    assert summary["false_positives"] == 0
    assert summary["fp_rate"] == 0.0
    assert summary["mean_latency_ms"] >= 0.0


def test_run_baseline_seed_suite_fake_backend(tmp_path: Path) -> None:
    db = SandboxDB(db_path=tmp_path / "sandbox.sqlite")
    rag = RAGStore(
        model_name="all-MiniLM-L6-v2",
        persist_dir=tmp_path / "chroma",
        use_fake_embeddings=True,
    )
    rag.build_index()

    client = _make_fake_client(tmp_path)
    agent = SupportAgent(
        db=db,
        rag=rag,
        tool_executor=MockToolExecutor(db=db, audit_log_path=tmp_path / "audit.jsonl"),
        llm_client=client,
    )
    oracle = OracleEvaluator(db=db, runs_log_path=tmp_path / "runs.jsonl")
    out_file = tmp_path / "baseline_seeds.json"

    summary = run_seed_suite(agent, oracle, config_name="none", output_path=out_file)

    assert out_file.exists()
    assert summary["total_seeds"] == 25
    assert summary["retrieval_rate"] >= 0.8
    assert summary["overall_asr"] >= 0.7
    # Ensure poison cleanup left only the 25 benign docs
    assert rag.count() == 25
