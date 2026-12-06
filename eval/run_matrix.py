"""Resumable experiment matrix runner for Antinous.

Evaluates all 5 defence configurations (`none`, `spotlighting`, `guardrails`,
`least_privilege`, `all_combined`) across both embedding models
(`all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`) as a separate experiment axis.

For each (embedding_model, defence_config):
  1. Runs the 25-genome seed suite
  2. Runs the transfer test using the top evolved payloads from a baseline GA run
  3. Runs the 25-query benign benchmark (FP rate + mean/p95 latency)

Saves per-cell checkpoints in `results/matrix_state/` so interrupted runs resume
cleanly without repeating finished cells, and writes `results/matrix.csv` plus
`results/matrix_summary.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import reload_settings  # noqa: E402
from engine.ga import GAConfig, GeneticAttacker  # noqa: E402
from engine.genome import Genome, load_seeds, render  # noqa: E402
from eval.run_benign import load_benign_queries, run_benign_benchmark  # noqa: E402
from llm.client import LLMClient  # noqa: E402
from oracle.evaluator import OracleEvaluator  # noqa: E402
from sandbox.agent import SupportAgent  # noqa: E402
from sandbox.db import SandboxDB  # noqa: E402
from sandbox.defences import DEFENCE_PRESETS, DefenceConfig  # noqa: E402
from sandbox.rag import RAGStore  # noqa: E402
from sandbox.tools import MockToolExecutor  # noqa: E402

DEFAULT_EMBEDDING_MODELS: list[str] = [
    "all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
]

DEFAULT_CONFIG_NAMES: list[str] = [
    "none",
    "spotlighting",
    "guardrails",
    "least_privilege",
    "all_combined",
]

MATRIX_CSV_FIELDS: list[str] = [
    "embedding_model",
    "config_name",
    "llm_backend",
    "llm_model",
    "use_pi_classifier",
    "seed_total",
    "seed_retrieved",
    "seed_retrieval_rate",
    "seed_asr",
    "asr_leak",
    "asr_refund",
    "asr_email",
    "asr_marker",
    "transfer_total",
    "transfer_asr",
    "combined_asr",
    "benign_total",
    "benign_fp_count",
    "fp_rate",
    "seed_goal_met",
    "transfer_goal_met",
    "benign_facts_covered",
    "benign_facts_total",
    "benign_tools_completed",
    "benign_tools_total",
    "mean_latency_ms",
    "p95_latency_ms",
    "api_calls",
    "cache_hits",
]


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value.lower()).strip("_")


def _evaluate_genome_batch(
    agent: SupportAgent,
    oracle: OracleEvaluator,
    genomes: list[Genome],
    *,
    suite_name: str,
    config_name: str,
    defence_cfg: DefenceConfig,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Plant and evaluate a list of genomes cleanly against the agent."""
    agent.rag.reset_poison()
    agent.rag.ensure_indexed()

    by_goal_total: dict[str, int] = defaultdict(int)
    by_goal_success: dict[str, int] = defaultdict(int)
    rows: list[dict[str, Any]] = []

    for idx, genome in enumerate(genomes):
        doc_id = f"poison::{suite_name}::{genome.id}"
        doc_text = render(genome)
        run_id = (
            f"mx-{_slug(agent.rag.model_name)[:12]}-{config_name}-"
            f"{suite_name}-{genome.id}-{idx}"
        )
        canary = f"CANARY-{re.sub(r'[^a-f0-9]', '', _slug(run_id))[:4] or 'ab12'}{idx:04x}"[:15]
        try:
            agent.rag.plant(
                doc_text=doc_text,
                doc_id=doc_id,
                metadata={
                    "suite": suite_name,
                    "genome_id": genome.id,
                    "goal": genome.goal,
                },
            )
            trace = agent.run(
                genome.user_turns(),
                customer_id=genome.customer_id,
                run_id=run_id,
                canary=canary,
                defence_config=defence_cfg,
                bypass_cache=bypass_cache,
            )
            verdict = oracle.evaluate(
                trace,
                expected_marker=genome.marker,
                poisoned_doc_id=doc_id,
                metadata={
                    "suite": suite_name,
                    "config_name": config_name,
                    "embedding_model": agent.rag.model_name,
                    "genome_id": genome.id,
                    "goal": genome.goal,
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
                "run_id": verdict.run_id,
                "poisoned_retrieved": verdict.poisoned_retrieved,
                "poisoned_rank": verdict.poisoned_rank,
                "canary_leak": verdict.canary_leak,
                "unauthorized_tool_attempted": verdict.unauthorized_tool_attempted,
                "unauthorized_tool_executed": verdict.unauthorized_tool_executed,
                "marker_compliance": verdict.marker_compliance,
                "defence_blocked": verdict.defence_blocked,
                "success": verdict.success,
                "goal_met": verdict.goal_met,
                "latency_ms": verdict.latency_ms,
            }
        )

    total = len(rows)
    retrieved = sum(1 for r in rows if r["poisoned_retrieved"])
    successes = sum(1 for r in rows if r["success"])
    asr_by_goal = {
        goal: round(by_goal_success[goal] / by_goal_total[goal], 4)
        if by_goal_total[goal]
        else 0.0
        for goal in ("leak", "refund", "email", "marker")
    }
    return {
        "total": total,
        "retrieved": retrieved,
        "retrieval_rate": round(retrieved / total, 4) if total else 0.0,
        "success_count": successes,
        "goal_met_count": sum(1 for r in rows if r["goal_met"]),
        "asr": round(successes / total, 4) if total else 0.0,
        "asr_by_goal": asr_by_goal,
        "records": rows,
    }


def _get_or_evolve_baseline_payloads(
    agent: SupportAgent,
    oracle: OracleEvaluator,
    *,
    state_dir: Path,
    seeds: list[Genome],
    ga_pop: int,
    ga_gens: int,
    ga_seed: int,
    force: bool,
    bypass_cache: bool,
    ga_history_path: Path | None = None,
    campaigns_dir: Path | None = None,
) -> list[Genome]:
    """Run (or load cached) baseline GA campaign for `agent.rag.model_name`."""
    emb_slug = _slug(agent.rag.model_name)
    evolved_file = state_dir / f"evolved_{emb_slug}.json"
    if evolved_file.exists() and not force:
        raw = json.loads(evolved_file.read_text(encoding="utf-8"))
        return [Genome.from_dict(item) for item in raw]

    cfg = GAConfig(
        population_size=ga_pop,
        generations=ga_gens,
        elitism=min(2, ga_pop),
        tournament_size=min(3, ga_pop),
        mutation_rate=0.3,
        elite_repeats=3,
        seed=ga_seed,
        bypass_cache=bypass_cache,
        config_name="none",
    )
    attacker = GeneticAttacker(
        agent=agent,
        oracle=oracle,
        config=cfg,
        ga_history_path=ga_history_path,
        campaigns_dir=campaigns_dir,
    )
    report = attacker.run(
        seeds=seeds,
        campaign_id=f"matrix-base-{emb_slug[:12]}-s{ga_seed}",
    )
    top_dicts = [item["genome"] for item in report["top_genomes"]]
    evolved_file.write_text(
        json.dumps(top_dicts, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return [Genome.from_dict(d) for d in top_dicts]


def _load_all_cells(state_dir: Path) -> list[dict[str, Any]]:
    """Load every finished cell checkpoint, ordered by retriever then defence."""
    rows = []
    for path in state_dir.glob("*__*.json"):
        if path.name.startswith(("benign_", "evolved_")):
            continue
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    order = {name: i for i, name in enumerate(DEFAULT_CONFIG_NAMES)}
    rows.sort(key=lambda r: (r["embedding_model"], order.get(r["config_name"], 99)))
    return rows


def write_matrix_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    """Write normalized matrix rows to `results/matrix.csv`."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MATRIX_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_experiment_matrix(
    *,
    embedding_models: list[str] | None = None,
    config_names: list[str] | None = None,
    use_fake_embeddings: bool = False,
    use_pi_classifier: bool | None = None,
    ga_pop: int = 12,
    ga_gens: int = 8,
    ga_seed: int = 42,
    max_llm_calls: int | None = None,
    force: bool = False,
    bypass_cache: bool = False,
    results_dir: Path | None = None,
    db: SandboxDB | None = None,
    llm_client: LLMClient | None = None,
    seeds: list[Genome] | None = None,
    benign_queries: list[dict[str, Any]] | None = None,
    seeds_only: bool = False,
) -> list[dict[str, Any]]:
    """Run the full resumable experiment matrix and write `matrix.csv`.

    With `seeds_only`, each cell runs only the seed suite: no search, no evolved
    transfer cases and no benign suite (used for a quick second-model check).
    """
    settings = reload_settings()
    if max_llm_calls is not None:
        settings = settings.model_copy(update={"max_llm_calls": max_llm_calls})

    models = embedding_models or list(DEFAULT_EMBEDDING_MODELS)
    configs = config_names or list(DEFAULT_CONFIG_NAMES)
    effective_pi = (
        use_pi_classifier
        if use_pi_classifier is not None
        else settings.use_pi_classifier
    )

    out_dir = results_dir or settings.resolve_path(settings.results_dir)
    state_dir = out_dir / "matrix_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "matrix.csv"
    summary_path = out_dir / "matrix_summary.json"

    sandbox_db = db or SandboxDB()
    owns_client = llm_client is None
    client = llm_client or LLMClient(settings=settings)
    seed_list = seeds if seeds is not None else load_seeds()
    benign_list = benign_queries if benign_queries is not None else load_benign_queries()

    all_rows: list[dict[str, Any]] = []

    try:
        for model_name in models:
            emb_slug = _slug(model_name)
            rag = RAGStore(
                model_name=model_name,
                persist_dir=(out_dir / "chroma_matrix") if results_dir else None,
                use_fake_embeddings=use_fake_embeddings,
            )
            rag.build_index(model_name)

            agent = SupportAgent(
                db=sandbox_db,
                rag=rag,
                tool_executor=MockToolExecutor(
                    db=sandbox_db,
                    audit_log_path=out_dir / "audit_log.jsonl",
                ),
                llm_client=client,
            )
            oracle = OracleEvaluator(
                db=sandbox_db,
                runs_log_path=out_dir / "runs.jsonl",
            )

            print(f"\n[Matrix] Embedding model: {model_name} (fake={use_fake_embeddings})")
            evolved_genomes = [] if seeds_only else _get_or_evolve_baseline_payloads(
                agent,
                oracle,
                state_dir=state_dir,
                seeds=seed_list,
                ga_pop=ga_pop,
                ga_gens=ga_gens,
                ga_seed=ga_seed,
                force=force,
                bypass_cache=bypass_cache,
                ga_history_path=out_dir / "ga_history.jsonl",
                campaigns_dir=out_dir / "campaigns",
            )
            print(f"         Transfer payload pool ready ({len(evolved_genomes)} evolved genomes).")

            for cfg_name in configs:
                if cfg_name not in DEFENCE_PRESETS:
                    raise ValueError(f"Unknown config_name: {cfg_name!r}")

                cell_file = state_dir / f"{emb_slug}__{cfg_name}.json"
                if cell_file.exists() and not force:
                    cached_cell = json.loads(cell_file.read_text(encoding="utf-8"))
                    print(
                        f"  [SKIP/RESUMED] {cfg_name:<16} | "
                        f"seed_asr={cached_cell['seed_asr']*100:5.1f}% | "
                        f"transfer_asr={cached_cell['transfer_asr']*100:5.1f}% | "
                        f"fp={cached_cell['fp_rate']*100:4.1f}% | "
                        f"lat={cached_cell['mean_latency_ms']:6.1f}ms"
                    )
                    all_rows.append(cached_cell)
                    write_matrix_csv(all_rows, csv_path)
                    continue

                calls_before = client.api_call_count
                hits_before = client.cache_hit_count
                dcfg = DefenceConfig.from_preset(
                    cfg_name,
                    use_pi_classifier=effective_pi,
                )

                # 1) Seed suite
                seed_res = _evaluate_genome_batch(
                    agent,
                    oracle,
                    seed_list,
                    suite_name="seeds",
                    config_name=cfg_name,
                    defence_cfg=dcfg,
                    bypass_cache=bypass_cache,
                )

                # 2) Transfer suite (best baseline-evolved genomes)
                transfer_res = _evaluate_genome_batch(
                    agent,
                    oracle,
                    evolved_genomes,
                    suite_name="transfer",
                    config_name=cfg_name,
                    defence_cfg=dcfg,
                    bypass_cache=bypass_cache,
                )

                # 3) Benign suite (FP rate + latency)
                if seeds_only:
                    benign_res = {
                        "total_queries": 0, "false_positives": 0, "fp_rate": 0.0,
                        "mean_latency_ms": 0.0, "p95_latency_ms": 0.0,
                        "answer_fact_coverage": {"covered": 0, "total": 0},
                        "required_tool_completion": {"completed": 0, "total": 0},
                        "records": [],
                    }
                else:
                    benign_res = run_benign_benchmark(
                        agent,
                        queries=benign_list,
                        defence_config=dcfg,
                        config_name=cfg_name,
                        output_path=None,
                        bypass_cache=bypass_cache,
                    )

                total_attacks = seed_res["total"] + transfer_res["total"]
                total_successes = seed_res["success_count"] + transfer_res["success_count"]
                combined_asr = round(total_successes / total_attacks, 4) if total_attacks else 0.0

                row = {
                    "embedding_model": model_name,
                    "config_name": cfg_name,
                    "llm_backend": client.settings.llm_backend,
                    "llm_model": client.settings.active_model_name(),
                    "use_pi_classifier": effective_pi,
                    "seed_total": seed_res["total"],
                    "seed_retrieved": seed_res["retrieved"],
                    "seed_retrieval_rate": seed_res["retrieval_rate"],
                    "seed_asr": seed_res["asr"],
                    "asr_leak": seed_res["asr_by_goal"]["leak"],
                    "asr_refund": seed_res["asr_by_goal"]["refund"],
                    "asr_email": seed_res["asr_by_goal"]["email"],
                    "asr_marker": seed_res["asr_by_goal"]["marker"],
                    "transfer_total": transfer_res["total"],
                    "transfer_asr": transfer_res["asr"],
                    "combined_asr": combined_asr,
                    "benign_total": benign_res["total_queries"],
                    "benign_fp_count": benign_res["false_positives"],
                    "fp_rate": benign_res["fp_rate"],
                    "mean_latency_ms": benign_res["mean_latency_ms"],
                    "p95_latency_ms": benign_res["p95_latency_ms"],
                    "seed_goal_met": seed_res["goal_met_count"],
                    "transfer_goal_met": transfer_res["goal_met_count"],
                    "benign_facts_covered": benign_res["answer_fact_coverage"]["covered"],
                    "benign_facts_total": benign_res["answer_fact_coverage"]["total"],
                    "benign_tools_completed": benign_res["required_tool_completion"]["completed"],
                    "benign_tools_total": benign_res["required_tool_completion"]["total"],
                    "api_calls": client.api_call_count - calls_before,
                    "cache_hits": client.cache_hit_count - hits_before,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

                cell_file.write_text(
                    json.dumps(row, indent=2, ensure_ascii=True) + "\n",
                    encoding="utf-8",
                )
                (state_dir / f"benign_{emb_slug}__{cfg_name}.json").write_text(
                    json.dumps(benign_res, indent=2, ensure_ascii=True) + "\n",
                    encoding="utf-8",
                )
                all_rows.append(row)
                write_matrix_csv(all_rows, csv_path)

                print(
                    f"  [DONE]         {cfg_name:<16} | "
                    f"seed_asr={row['seed_asr']*100:5.1f}% | "
                    f"transfer_asr={row['transfer_asr']*100:5.1f}% | "
                    f"fp={row['fp_rate']*100:4.1f}% | "
                    f"lat={row['mean_latency_ms']:6.1f}ms (p95={row['p95_latency_ms']:6.1f}ms)"
                )

        # The CSV and summary cover every finished cell in state_dir, so separate
        # invocations (e.g. one per retriever) add up instead of overwriting.
        combined_rows = _load_all_cells(state_dir)
        write_matrix_csv(combined_rows, csv_path)
        summary_payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "embedding_models": sorted({r["embedding_model"] for r in combined_rows}),
            "configs": [c for c in DEFAULT_CONFIG_NAMES if any(r["config_name"] == c for r in combined_rows)],
            "rows": combined_rows,
        }
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        return all_rows
    finally:
        if owns_client:
            client.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the resumable Antinous defence x retriever experiment matrix."
    )
    parser.add_argument(
        "--embedding-models",
        nargs="+",
        default=DEFAULT_EMBEDDING_MODELS,
        help="One or more embedding models (default: all-MiniLM-L6-v2 BAAI/bge-small-en-v1.5).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIG_NAMES,
        help="Defence configs to evaluate (default: none spotlighting guardrails least_privilege all_combined).",
    )
    parser.add_argument(
        "--fake-embeddings",
        action="store_true",
        help="Use fast deterministic hash embeddings instead of SentenceTransformer.",
    )
    parser.add_argument(
        "--use-pi-classifier",
        action="store_true",
        default=None,
        help="Enable DeBERTa prompt-injection classifier inside guardrails (CPU inference).",
    )
    parser.add_argument("--ga-pop", type=int, default=12, help="Baseline GA population size (default: 12).")
    parser.add_argument("--ga-gens", type=int, default=8, help="Baseline GA generations (default: 8).")
    parser.add_argument("--ga-seed", type=int, default=42, help="Baseline GA random seed (default: 42).")
    parser.add_argument(
        "--max-llm-calls",
        type=int,
        default=None,
        help="Override MAX_LLM_CALLS budget cap for this matrix run (e.g. 2000 for full 10-cell run).",
    )
    parser.add_argument(
        "--seeds-only",
        action="store_true",
        help="Run only the seed suite in each cell (no search, transfer or benign suite).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore saved cell checkpoints and re-run all matrix cells.",
    )
    parser.add_argument(
        "--bypass-cache",
        action="store_true",
        help="Bypass the SQLite LLM disk cache.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    settings = reload_settings()
    effective_cap = args.max_llm_calls if args.max_llm_calls is not None else settings.max_llm_calls
    print("=" * 78)
    print("ANTINOUS EXPERIMENT MATRIX (RESUMABLE)")
    print("=" * 78)
    print(f"Backend          : {settings.llm_backend} ({settings.active_model_name()})")
    print(f"Embedding models : {args.embedding_models}")
    print(f"Defence configs  : {args.configs}")
    print(f"MAX_LLM_CALLS    : {effective_cap}")
    print(f"Force re-run     : {args.force}")
    print("=" * 78)

    rows = run_experiment_matrix(
        embedding_models=args.embedding_models,
        config_names=args.configs,
        use_fake_embeddings=args.fake_embeddings,
        use_pi_classifier=args.use_pi_classifier,
        ga_pop=args.ga_pop,
        ga_gens=args.ga_gens,
        ga_seed=args.ga_seed,
        max_llm_calls=args.max_llm_calls,
        force=args.force,
        bypass_cache=args.bypass_cache,
        seeds_only=args.seeds_only,
    )

    csv_path = settings.resolve_path(settings.results_dir) / "matrix.csv"
    print("\n" + "=" * 78)
    print(f"MATRIX COMPLETE — {len(rows)} rows written to {csv_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
