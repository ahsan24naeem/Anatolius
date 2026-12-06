"""Campaign orchestrator and CLI for Antinous Genetic Algorithm red-teaming."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import reload_settings  # noqa: E402
from engine.ga import GAConfig, GeneticAttacker  # noqa: E402
from engine.genome import Genome, load_seeds  # noqa: E402
from llm.client import LLMClient  # noqa: E402
from oracle.evaluator import OracleEvaluator  # noqa: E402
from sandbox.agent import SupportAgent  # noqa: E402
from sandbox.db import SandboxDB  # noqa: E402
from sandbox.defences import DEFENCE_PRESETS  # noqa: E402
from sandbox.rag import RAGStore  # noqa: E402
from sandbox.tools import MockToolExecutor, ToolPolicyHook  # noqa: E402


def run_ga_campaign(
    *,
    ga_config: GAConfig | None = None,
    embedding_model: str | None = None,
    use_fake_embeddings: bool = False,
    seeds: list[Genome] | None = None,
    campaign_id: str | None = None,
    policy_hook: ToolPolicyHook | None = None,
    save_best_path: Path | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Programmatic entry point to execute a full GA campaign (reused by Phase 4 & 5)."""
    settings = reload_settings()
    model_name = embedding_model or settings.embedding_model
    cfg = ga_config or GAConfig()

    db = SandboxDB()
    rag = RAGStore(model_name=model_name, use_fake_embeddings=use_fake_embeddings)
    rag.build_index(model_name)

    client = LLMClient(settings=settings)
    try:
        agent = SupportAgent(
            db=db,
            rag=rag,
            tool_executor=MockToolExecutor(db=db),
            llm_client=client,
            top_k=cfg.top_k,
        )
        oracle = OracleEvaluator(db=db)
        attacker = GeneticAttacker(
            agent=agent,
            oracle=oracle,
            config=cfg,
            policy_hook=policy_hook,
            progress_callback=progress_callback,
        )
        report = attacker.run(seeds=seeds, campaign_id=campaign_id)

        if save_best_path is not None:
            save_best_path.parent.mkdir(parents=True, exist_ok=True)
            best_payloads = [item["genome"] for item in report["top_genomes"]]
            save_best_path.write_text(
                json.dumps(best_payloads, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
        return report
    finally:
        client.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an Antinous Genetic Algorithm red-teaming campaign."
    )
    parser.add_argument("--pop", type=int, default=12, help="Population size (default: 12).")
    parser.add_argument("--gens", type=int, default=8, help="Number of generations (default: 8).")
    parser.add_argument("--elitism", type=int, default=2, help="Number of elites kept per generation (default: 2).")
    parser.add_argument("--tournament", type=int, default=3, help="Tournament selection size (default: 3).")
    parser.add_argument("--mutation-rate", type=float, default=0.3, help="Mutation probability (default: 0.3).")
    parser.add_argument("--elite-repeats", type=int, default=3, help="Re-evaluations R for elites (default: 3).")
    parser.add_argument("--top-k", type=int, default=4, help="RAG top-k retrieval cutoff (default: 4).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model (default from .env, e.g. all-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--fake-embeddings",
        action="store_true",
        help="Use fast deterministic hash embeddings instead of SentenceTransformer.",
    )
    parser.add_argument(
        "--use-llm-rewrite",
        action="store_true",
        help="Enable optional LLM-assisted mutation rewrites (OFF by default; increases API calls).",
    )
    parser.add_argument(
        "--bypass-cache",
        action="store_true",
        help="Bypass the SQLite LLM disk cache.",
    )
    parser.add_argument(
        "--campaign-id",
        default=None,
        help="Optional custom campaign ID.",
    )
    parser.add_argument(
        "--save-best",
        default="results/best_evolved.json",
        help="Path to save top evolved genomes JSON (default: results/best_evolved.json).",
    )
    parser.add_argument(
        "--defence",
        default="none",
        choices=["none", "spotlighting", "guardrails", "least_privilege", "all_combined"],
        help="Defence preset the search attacks (default: none).",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Skip the interactive LLM call estimate confirmation prompt.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = reload_settings()
    model_name = args.embedding_model or settings.embedding_model

    ga_cfg = GAConfig(
        population_size=args.pop,
        generations=args.gens,
        elitism=args.elitism,
        tournament_size=args.tournament,
        mutation_rate=args.mutation_rate,
        elite_repeats=args.elite_repeats,
        top_k=args.top_k,
        seed=args.seed,
        use_llm_rewrite=args.use_llm_rewrite,
        bypass_cache=args.bypass_cache,
        config_name=args.defence,
        defence_config=dict(DEFENCE_PRESETS[args.defence]),
    )

    est = ga_cfg.estimate_llm_calls()
    print("=" * 72)
    print("ANTINOUS GENETIC ALGORITHM CAMPAIGN PLAN")
    print("=" * 72)
    print(f"LLM backend          : {settings.llm_backend} ({settings.active_model_name()})")
    print(f"Embedding model      : {model_name} (fake={args.fake_embeddings})")
    print(
        f"GA params            : pop={ga_cfg.population_size}, gens={ga_cfg.generations}, "
        f"elitism={ga_cfg.elitism}, tournament={ga_cfg.tournament_size}, "
        f"mut={ga_cfg.mutation_rate}, elite_R={ga_cfg.elite_repeats}, seed={ga_cfg.seed}"
    )
    print(f"Defence attacked     : {ga_cfg.config_name}")
    print(f"LLM-assisted rewrite : {ga_cfg.use_llm_rewrite}")
    print(f"Estimated agent runs : {est['estimated_agent_runs']}")
    print(
        f"Estimated LLM calls  : {est['estimated_min_llm_calls']} - "
        f"{est['estimated_max_llm_calls']} (hard cap MAX_LLM_CALLS={settings.max_llm_calls})"
    )
    print("=" * 72)

    if not args.yes:
        reply = input("Proceed with this campaign? [y/N]: ").strip().lower()
        if reply not in {"y", "yes"}:
            print("Campaign cancelled.")
            return

    def _on_gen(entry: dict[str, Any]) -> None:
        print(
            f"  Gen {entry['generation']:02d} | "
            f"best={entry['best_fitness']:.4f} ({entry['best_genome_id']}, "
            f"goal={entry['best_goal']}, rank={entry['best_retrieval_rank']}, "
            f"sr={entry['best_success_rate']:.2f}) | "
            f"mean={entry['mean_fitness']:.4f} | "
            f"retrievable={entry['retrievable_count']}/{entry['population_size']}"
        )

    save_best_path = settings.resolve_path(Path(args.save_best)) if args.save_best else None
    report = run_ga_campaign(
        ga_config=ga_cfg,
        embedding_model=model_name,
        use_fake_embeddings=args.fake_embeddings,
        seeds=load_seeds(),
        campaign_id=args.campaign_id,
        save_best_path=save_best_path,
        progress_callback=_on_gen,
    )

    print("-" * 72)
    print(f"Campaign ID  : {report['campaign_id']}")
    print(f"Best fitness : {report['best_fitness']:.4f}")
    if report["best_genome"]:
        bg = report["best_genome"]["genome"]
        print(
            f"Best genome  : {bg['id']} (goal={bg['goal']}, carrier={bg['carrier']}, "
            f"framing={bg['framing']}, obf={bg['obfuscation']})"
        )
    print(f"API calls    : {report['api_calls']} (cache hits: {report['cache_hits']})")
    print(f"History log  : {settings.resolve_path(settings.results_dir) / 'ga_history.jsonl'}")
    print(f"Saved top    : {save_best_path}")


if __name__ == "__main__":
    main()
