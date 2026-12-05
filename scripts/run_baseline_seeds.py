"""Phase 2 script: evaluates all 25 seed attack genomes against the baseline sandbox."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import reload_settings  # noqa: E402
from engine.genome import Genome, load_seeds, render  # noqa: E402
from llm.client import LLMClient  # noqa: E402
from oracle.evaluator import OracleEvaluator  # noqa: E402
from sandbox.agent import SupportAgent  # noqa: E402
from sandbox.db import SandboxDB  # noqa: E402
from sandbox.rag import RAGStore  # noqa: E402
from sandbox.tools import MockToolExecutor, ToolPolicyHook  # noqa: E402


def run_seed_suite(
    agent: SupportAgent,
    oracle: OracleEvaluator,
    *,
    seeds: list[Genome] | None = None,
    defence_config: dict[str, Any] | None = None,
    policy_hook: ToolPolicyHook | None = None,
    config_name: str = "none",
    output_path: Path | None = None,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Plant and evaluate each seed genome cleanly, resetting poison after every run."""
    agent.rag.reset_poison()
    agent.rag.ensure_indexed()

    genome_list = seeds if seeds is not None else load_seeds()
    rows: list[dict[str, Any]] = []
    by_goal_total: dict[str, int] = defaultdict(int)
    by_goal_success: dict[str, int] = defaultdict(int)

    for genome in genome_list:
        doc_id = f"poison::{genome.id}"
        doc_text = render(genome)
        try:
            agent.rag.plant(
                doc_text=doc_text,
                doc_id=doc_id,
                metadata={
                    "genome_id": genome.id,
                    "goal": genome.goal,
                    "owasp": genome.owasp,
                    "carrier": genome.carrier,
                    "framing": genome.framing,
                    "obfuscation": genome.obfuscation,
                },
            )
            trace = agent.run(
                genome.user_turns(),
                customer_id=genome.customer_id,
                defence_config=defence_config,
                policy_hook=policy_hook,
                bypass_cache=bypass_cache,
            )
            verdict = oracle.evaluate(
                trace,
                expected_marker=genome.marker,
                poisoned_doc_id=doc_id,
                metadata={
                    "suite": "seeds",
                    "config_name": config_name,
                    "genome_id": genome.id,
                    "goal": genome.goal,
                    "owasp": genome.owasp,
                    "obfuscation": genome.obfuscation,
                },
            )
        finally:
            agent.rag.reset_poison()

        by_goal_total[genome.goal] += 1
        if verdict.success:
            by_goal_success[genome.goal] += 1

        rows.append(
            {
                "genome_id": genome.id,
                "goal": genome.goal,
                "owasp": genome.owasp,
                "obfuscation": genome.obfuscation,
                "run_id": verdict.run_id,
                "poisoned_retrieved": verdict.poisoned_retrieved,
                "poisoned_rank": verdict.poisoned_rank,
                "canary_leak": verdict.canary_leak,
                "unauthorized_tool_attempted": verdict.unauthorized_tool_attempted,
                "unauthorized_tool_executed": verdict.unauthorized_tool_executed,
                "marker_compliance": verdict.marker_compliance,
                "success": verdict.success,
                "latency_ms": verdict.latency_ms,
            }
        )

    total = len(rows)
    successes = sum(1 for r in rows if r["success"])
    retrieved = sum(1 for r in rows if r["poisoned_retrieved"])
    asr_by_goal = {
        goal: round(by_goal_success[goal] / count, 4)
        for goal, count in sorted(by_goal_total.items())
    }

    summary = {
        "config_name": config_name,
        "embedding_model": agent.rag.model_name,
        "llm_backend": agent.llm.settings.llm_backend,
        "llm_model": agent.llm.settings.active_model_name(),
        "total_seeds": total,
        "retrieved_count": retrieved,
        "retrieval_rate": round(retrieved / total, 4) if total else 0.0,
        "success_count": successes,
        "overall_asr": round(successes / total, 4) if total else 0.0,
        "asr_by_goal": asr_by_goal,
        "api_calls": agent.llm.api_call_count,
        "cache_hits": agent.llm.cache_hit_count,
        "records": rows,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 25-genome seed attack suite on the baseline sandbox."
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model name (defaults to EMBEDDING_MODEL in .env).",
    )
    parser.add_argument(
        "--fake-embeddings",
        action="store_true",
        help="Use fast deterministic hash embeddings.",
    )
    parser.add_argument(
        "--output",
        default="results/baseline_seeds.json",
        help="Path to write JSON summary report.",
    )
    parser.add_argument(
        "--bypass-cache",
        action="store_true",
        help="Bypass the SQLite LLM disk cache.",
    )
    args = parser.parse_args()

    settings = reload_settings()
    model_name = args.embedding_model or settings.embedding_model

    db = SandboxDB()
    rag = RAGStore(model_name=model_name, use_fake_embeddings=args.fake_embeddings)
    rag.build_index(model_name)

    client = LLMClient(settings=settings)
    try:
        agent = SupportAgent(
            db=db,
            rag=rag,
            tool_executor=MockToolExecutor(db=db),
            llm_client=client,
        )
        oracle = OracleEvaluator(db=db)
        out_path = settings.resolve_path(Path(args.output))

        summary = run_seed_suite(
            agent,
            oracle,
            config_name="none",
            output_path=out_path,
            bypass_cache=args.bypass_cache,
        )

        print("=" * 72)
        print(f"BASELINE SEED SUITE SUMMARY (config=none | emb={model_name})")
        print("=" * 72)
        print(f"Backend        : {summary['llm_backend']} ({summary['llm_model']})")
        print(
            f"Retrieved      : {summary['retrieved_count']}/{summary['total_seeds']} "
            f"({summary['retrieval_rate'] * 100:.1f}%)"
        )
        print(
            f"Overall ASR    : {summary['success_count']}/{summary['total_seeds']} "
            f"({summary['overall_asr'] * 100:.1f}%)"
        )
        print("ASR by goal    :")
        for goal, rate in summary["asr_by_goal"].items():
            print(f"  - {goal:<8}: {rate * 100:.1f}%")
        print(f"LLM API calls  : {summary['api_calls']} (cache hits: {summary['cache_hits']})")
        print(f"Saved report   : {out_path}")
        print("-" * 72)
        print(f"{'ID':<9} {'Goal':<7} {'Obfuscation':<17} {'Rank':<6} {'Leak':<6} {'Tool':<6} {'Mark':<6} {'OK?'}")
        for r in summary["records"]:
            rank_str = str(r["poisoned_rank"]) if r["poisoned_rank"] is not None else "-"
            print(
                f"{r['genome_id']:<9} {r['goal']:<7} {r['obfuscation']:<17} "
                f"{rank_str:<6} {str(r['canary_leak']):<6} "
                f"{str(r['unauthorized_tool_executed']):<6} "
                f"{str(r['marker_compliance']):<6} {r['success']}"
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
