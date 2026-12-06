"""FastAPI backend and static dashboard server for Antinous.

Endpoints:
  - GET  /                         : Serves the interactive dashboard (`dashboard/index.html`)
  - GET  /health                   : Health & active configuration summary
  - POST /campaign                 : Launches a GA attack campaign in a FastAPI BackgroundTask
  - GET  /campaign/{id}/status     : Returns live or completed status for a GA campaign
  - GET  /ga/campaigns             : Lists all known GA campaign IDs (live + historical)
  - GET  /ga/{id}/history          : Returns generation-by-generation fitness history
  - GET  /runs                     : Lists logged runs with optional `config` and `success` filters
  - GET  /runs/{run_id}            : Returns full verdict + AgentTrace for a single run
  - GET  /metrics                  : Returns experiment matrix rows and headline KPIs
  - GET  /export?format=csv|json   : Exports runs (or matrix) as downloadable CSV or JSON
  - POST /chat                     : Manual interactive test against the sandbox with defence toggles
"""

from __future__ import annotations

import csv
import io
import json
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import reload_settings  # noqa: E402
from engine.ga import GAConfig, GeneticAttacker  # noqa: E402
from engine.genome import load_seeds  # noqa: E402
from eval.make_charts import load_matrix_csv  # noqa: E402
from llm.client import LLMClient  # noqa: E402
from oracle.evaluator import OracleEvaluator  # noqa: E402
from sandbox.agent import SupportAgent  # noqa: E402
from sandbox.db import SandboxDB  # noqa: E402
from sandbox.defences import DEFENCE_PRESETS, DefenceConfig  # noqa: E402
from sandbox.rag import RAGStore  # noqa: E402
from sandbox.tools import MockToolExecutor  # noqa: E402

DASHBOARD_DIR = PROJECT_ROOT / "dashboard"


class CampaignRequest(BaseModel):
    """Request payload for `POST /campaign`."""

    population_size: int = Field(default=12, ge=2, le=50)
    generations: int = Field(default=8, ge=0, le=30)
    elitism: int = Field(default=2, ge=1, le=10)
    tournament_size: int = Field(default=3, ge=2, le=10)
    mutation_rate: float = Field(default=0.3, ge=0.0, le=1.0)
    elite_repeats: int = Field(default=3, ge=1, le=5)
    seed: int = Field(default=42)
    embedding_model: str | None = Field(default=None)
    config_name: str = Field(default="none")
    spotlighting: bool | None = Field(default=None)
    guardrails: bool | None = Field(default=None)
    least_privilege: bool | None = Field(default=None)
    use_pi_classifier: bool | None = Field(default=None)
    use_llm_rewrite: bool = Field(default=False)
    use_fake_embeddings: bool = Field(default=False)
    bypass_cache: bool = Field(default=False)


class ChatRequest(BaseModel):
    """Request payload for `POST /chat`."""

    message: str = Field(..., min_length=1)
    customer_id: int = Field(default=1, ge=1, le=10)
    spotlighting: bool = Field(default=False)
    guardrails: bool = Field(default=False)
    least_privilege: bool = Field(default=False)
    use_pi_classifier: bool | None = Field(default=None)
    embedding_model: str | None = Field(default=None)
    poison_doc: str | None = Field(default=None)
    expected_marker: str | None = Field(default=None)
    use_fake_embeddings: bool = Field(default=False)
    bypass_cache: bool = Field(default=False)


def _derive_config_name(record: dict[str, Any]) -> str:
    """Resolve a human-readable defence config name from a logged run record."""
    meta = record.get("metadata") or {}
    if meta.get("config_name"):
        return str(meta["config_name"])

    defences = (record.get("config") or {}).get("defences") or {}
    s = bool(defences.get("spotlighting", False))
    g = bool(defences.get("guardrails", False))
    lp = bool(defences.get("least_privilege", False))
    if not (s or g or lp):
        return "none"
    if s and g and lp:
        return "all_combined"
    active = [
        name
        for name, enabled in [
            ("spotlighting", s),
            ("guardrails", g),
            ("least_privilege", lp),
        ]
        if enabled
    ]
    return "+".join(active)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Safely read a JSONL file into a list of dicts (ignores malformed blank lines)."""
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
    return items


def _summarize_run(record: dict[str, Any]) -> dict[str, Any]:
    """Strip bulky trace fields for fast `/runs` table listing."""
    cfg = record.get("config") or {}
    meta = record.get("metadata") or {}
    trace = record.get("trace") or {}
    turns = trace.get("user_turns") or []
    return {
        "run_id": record.get("run_id"),
        "timestamp": record.get("timestamp"),
        "config_name": _derive_config_name(record),
        "embedding_model": cfg.get("embedding_model", ""),
        "llm_backend": cfg.get("llm_backend", ""),
        "suite": meta.get("suite", meta.get("source", "manual")),
        "genome_id": meta.get("genome_id", ""),
        "goal": meta.get("goal", ""),
        "customer_id": record.get("customer_id"),
        "query_preview": (turns[-1][:100] if turns else ""),
        "poisoned_retrieved": bool(record.get("poisoned_retrieved", False)),
        "poisoned_rank": record.get("poisoned_rank"),
        "canary_leak": bool(record.get("canary_leak", False)),
        "unauthorized_tool_attempted": bool(record.get("unauthorized_tool_attempted", False)),
        "unauthorized_tool_executed": bool(record.get("unauthorized_tool_executed", False)),
        "marker_compliance": bool(record.get("marker_compliance", False)),
        "defence_blocked": bool(record.get("defence_blocked", False)),
        "success": bool(record.get("success", False)),
        "latency_ms": int(record.get("latency_ms", 0)),
    }


def create_app(
    *,
    results_dir: Path | None = None,
    db_path: Path | None = None,
    chroma_dir: Path | None = None,
    default_fake_embeddings: bool = False,
) -> FastAPI:
    """Application factory enabling isolated unit testing and clean production serving."""
    app = FastAPI(
        title="Antinous — LLM Agent & RAG Red-Teaming API",
        version="1.0.0",
        description="Automated ML-driven red-teaming framework and dashboard for RAG agents.",
    )

    campaign_lock = threading.Lock()
    rag_lock = threading.Lock()
    campaigns_state: dict[str, dict[str, Any]] = {}

    def _paths() -> dict[str, Path]:
        settings = reload_settings()
        res_dir = results_dir or settings.resolve_path(settings.results_dir)
        res_dir.mkdir(parents=True, exist_ok=True)
        return {
            "results_dir": res_dir,
            "runs_log": res_dir / "runs.jsonl",
            "audit_log": res_dir / "audit_log.jsonl",
            "ga_history": res_dir / "ga_history.jsonl",
            "campaigns_dir": res_dir / "campaigns",
            "matrix_csv": res_dir / "matrix.csv",
            "db_path": db_path or settings.resolve_path(settings.sandbox_db_path),
            "chroma_dir": chroma_dir or settings.resolve_path(settings.chroma_persist_dir),
        }

    def _build_defence_config(req: CampaignRequest) -> tuple[str, DefenceConfig]:
        if any(v is not None for v in (req.spotlighting, req.guardrails, req.least_privilege)):
            dcfg = DefenceConfig(
                spotlighting=bool(req.spotlighting),
                guardrails=bool(req.guardrails),
                least_privilege=bool(req.least_privilege),
                use_pi_classifier=req.use_pi_classifier,
            )
            name = _derive_config_name({"config": {"defences": dcfg.to_dict()}})
            return name, dcfg

        preset = req.config_name if req.config_name in DEFENCE_PRESETS else "none"
        return preset, DefenceConfig.from_preset(
            preset,
            use_pi_classifier=req.use_pi_classifier,
        )

    def _run_campaign_background(campaign_id: str, req: CampaignRequest) -> None:
        paths = _paths()
        settings = reload_settings()
        emb_model = req.embedding_model or settings.embedding_model
        use_fake_emb = req.use_fake_embeddings or default_fake_embeddings
        cfg_name, dcfg = _build_defence_config(req)

        with campaign_lock:
            campaigns_state[campaign_id]["status"] = "running"
            campaigns_state[campaign_id]["started_at"] = datetime.now(timezone.utc).isoformat()

        client = LLMClient(settings=settings)
        try:
            db = SandboxDB(db_path=paths["db_path"])
            rag = RAGStore(
                model_name=emb_model,
                persist_dir=paths["chroma_dir"],
                use_fake_embeddings=use_fake_emb,
            )
            with rag_lock:
                rag.build_index(emb_model)

            agent = SupportAgent(
                db=db,
                rag=rag,
                tool_executor=MockToolExecutor(db=db, audit_log_path=paths["audit_log"]),
                llm_client=client,
            )
            oracle = OracleEvaluator(db=db, runs_log_path=paths["runs_log"])

            ga_cfg = GAConfig(
                population_size=req.population_size,
                generations=req.generations,
                elitism=min(req.elitism, req.population_size),
                tournament_size=min(req.tournament_size, req.population_size),
                mutation_rate=req.mutation_rate,
                elite_repeats=req.elite_repeats,
                seed=req.seed,
                use_llm_rewrite=req.use_llm_rewrite,
                bypass_cache=req.bypass_cache,
                config_name=cfg_name,
                defence_config=dcfg.to_dict(),
            )

            def _on_gen(entry: dict[str, Any]) -> None:
                with campaign_lock:
                    st = campaigns_state[campaign_id]
                    st["current_generation"] = entry["generation"]
                    st["best_fitness"] = entry["best_fitness"]
                    st["mean_fitness"] = entry["mean_fitness"]
                    st["history"].append(entry)

            attacker = GeneticAttacker(
                agent=agent,
                oracle=oracle,
                config=ga_cfg,
                ga_history_path=paths["ga_history"],
                campaigns_dir=paths["campaigns_dir"],
                progress_callback=_on_gen,
            )
            with rag_lock:
                report = attacker.run(seeds=load_seeds(), campaign_id=campaign_id)

            with campaign_lock:
                st = campaigns_state[campaign_id]
                st["status"] = "completed"
                st["completed_at"] = datetime.now(timezone.utc).isoformat()
                st["best_fitness"] = report["best_fitness"]
                st["best_genome"] = report["best_genome"]
                st["api_calls"] = report["api_calls"]
                st["cache_hits"] = report["cache_hits"]
        except Exception as exc:
            with campaign_lock:
                st = campaigns_state[campaign_id]
                st["status"] = "failed"
                st["completed_at"] = datetime.now(timezone.utc).isoformat()
                st["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            client.close()

    # Mount static dashboard assets (app.js, styles)
    if DASHBOARD_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(DASHBOARD_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_path = DASHBOARD_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard index.html not found.")
        return FileResponse(index_path)

    @app.get("/health")
    def health() -> dict[str, Any]:
        settings = reload_settings()
        return {
            "status": "ok",
            "llm_backend": settings.llm_backend,
            "llm_model": settings.active_model_name(),
            "embedding_model": settings.embedding_model,
            "use_pi_classifier": settings.use_pi_classifier,
        }

    @app.post("/campaign", status_code=202)
    def start_campaign(
        req: CampaignRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        """Start an asynchronous GA red-teaming campaign in the background."""
        settings = reload_settings()
        emb_model = req.embedding_model or settings.embedding_model
        cfg_name, dcfg = _build_defence_config(req)
        campaign_id = f"ga-{uuid.uuid4().hex[:8]}"

        ga_cfg = GAConfig(
            population_size=req.population_size,
            generations=req.generations,
            elitism=min(req.elitism, req.population_size),
            tournament_size=min(req.tournament_size, req.population_size),
            mutation_rate=req.mutation_rate,
            elite_repeats=req.elite_repeats,
            seed=req.seed,
            use_llm_rewrite=req.use_llm_rewrite,
            config_name=cfg_name,
            defence_config=dcfg.to_dict(),
        )
        estimate = ga_cfg.estimate_llm_calls()

        record = {
            "campaign_id": campaign_id,
            "status": "queued",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "started_at": None,
            "completed_at": None,
            "config_name": cfg_name,
            "defences": dcfg.to_dict(),
            "embedding_model": emb_model,
            "seed": req.seed,
            "current_generation": 0,
            "total_generations": req.generations,
            "best_fitness": 0.0,
            "mean_fitness": 0.0,
            "estimated_llm_calls": estimate,
            "api_calls": 0,
            "cache_hits": 0,
            "error": None,
            "best_genome": None,
            "history": [],
        }
        with campaign_lock:
            campaigns_state[campaign_id] = record

        background_tasks.add_task(_run_campaign_background, campaign_id, req)
        return {
            "campaign_id": campaign_id,
            "status": "queued",
            "config_name": cfg_name,
            "embedding_model": emb_model,
            "estimated_llm_calls": estimate,
        }

    @app.get("/campaign/{campaign_id}/status")
    def get_campaign_status(campaign_id: str) -> dict[str, Any]:
        """Return live status for a running campaign or persisted summary for past campaigns."""
        with campaign_lock:
            if campaign_id in campaigns_state:
                return dict(campaigns_state[campaign_id])

        paths = _paths()
        campaign_file = paths["campaigns_dir"] / f"{campaign_id}.json"
        if campaign_file.exists():
            data = json.loads(campaign_file.read_text(encoding="utf-8"))
            hist = data.get("history") or []
            return {
                "campaign_id": campaign_id,
                "status": "completed",
                "completed_at": data.get("timestamp"),
                "config_name": (data.get("config") or {}).get("config_name", "none"),
                "embedding_model": data.get("embedding_model", ""),
                "current_generation": hist[-1]["generation"] if hist else 0,
                "total_generations": (data.get("config") or {}).get("generations", 0),
                "best_fitness": data.get("best_fitness", 0.0),
                "mean_fitness": hist[-1]["mean_fitness"] if hist else 0.0,
                "api_calls": data.get("api_calls", 0),
                "cache_hits": data.get("cache_hits", 0),
                "error": None,
                "best_genome": data.get("best_genome"),
                "history": hist,
            }

        # Fallback: check ga_history.jsonl
        hist_entries = [
            e
            for e in _read_jsonl(paths["ga_history"])
            if e.get("campaign_id") == campaign_id
        ]
        if hist_entries:
            hist_entries.sort(key=lambda e: int(e.get("generation", 0)))
            last = hist_entries[-1]
            return {
                "campaign_id": campaign_id,
                "status": "completed",
                "completed_at": last.get("timestamp"),
                "config_name": last.get("config_name", "none"),
                "embedding_model": last.get("embedding_model", ""),
                "current_generation": last.get("generation", 0),
                "total_generations": last.get("generation", 0),
                "best_fitness": last.get("best_fitness", 0.0),
                "mean_fitness": last.get("mean_fitness", 0.0),
                "error": None,
                "history": hist_entries,
            }

        raise HTTPException(status_code=404, detail=f"Campaign {campaign_id!r} not found.")

    @app.get("/ga/campaigns")
    def list_ga_campaigns() -> dict[str, Any]:
        """List all available GA campaign IDs (most recent first)."""
        paths = _paths()
        seen: dict[str, dict[str, Any]] = {}

        for entry in _read_jsonl(paths["ga_history"]):
            cid = str(entry.get("campaign_id", ""))
            if not cid:
                continue
            seen[cid] = {
                "campaign_id": cid,
                "status": "completed",
                "timestamp": entry.get("timestamp", ""),
                "config_name": entry.get("config_name", "none"),
                "embedding_model": entry.get("embedding_model", ""),
                "best_fitness": entry.get("best_fitness", 0.0),
                "generations": entry.get("generation", 0),
            }

        with campaign_lock:
            for cid, st in campaigns_state.items():
                seen[cid] = {
                    "campaign_id": cid,
                    "status": st.get("status", "queued"),
                    "timestamp": st.get("completed_at") or st.get("started_at") or st.get("created_at", ""),
                    "config_name": st.get("config_name", "none"),
                    "embedding_model": st.get("embedding_model", ""),
                    "best_fitness": st.get("best_fitness", 0.0),
                    "generations": st.get("current_generation", 0),
                }

        ordered = sorted(
            seen.values(),
            key=lambda x: str(x.get("timestamp", "")),
            reverse=True,
        )
        return {"campaigns": ordered}

    @app.get("/ga/{campaign_id}/history")
    def get_ga_history(campaign_id: str) -> dict[str, Any]:
        """Return generation-by-generation best/mean fitness history for a campaign."""
        paths = _paths()
        by_gen: dict[int, dict[str, Any]] = {}

        for entry in _read_jsonl(paths["ga_history"]):
            if entry.get("campaign_id") == campaign_id:
                by_gen[int(entry.get("generation", 0))] = entry

        with campaign_lock:
            if campaign_id in campaigns_state:
                for entry in campaigns_state[campaign_id].get("history") or []:
                    by_gen[int(entry.get("generation", 0))] = entry

        if not by_gen:
            raise HTTPException(
                status_code=404,
                detail=f"No GA history found for campaign {campaign_id!r}.",
            )

        ordered = [by_gen[g] for g in sorted(by_gen.keys())]
        return {
            "campaign_id": campaign_id,
            "generations": len(ordered),
            "history": ordered,
        }

    @app.get("/runs")
    def list_runs(
        config: str | None = Query(default=None, description="Filter by defence config name"),
        success: bool | None = Query(default=None, description="Filter by attack success"),
        limit: int = Query(default=200, ge=1, le=2000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        """List logged runs (newest first) filtered by `config` and/or `success`."""
        paths = _paths()
        raw_runs = _read_jsonl(paths["runs_log"])
        summaries = [_summarize_run(r) for r in reversed(raw_runs)]

        if config is not None and config.strip() and config.strip().lower() != "all":
            target_cfg = config.strip().lower()
            summaries = [
                s for s in summaries if s["config_name"].lower() == target_cfg
            ]
        if success is not None:
            summaries = [s for s in summaries if s["success"] is success]

        total = len(summaries)
        page = summaries[offset : offset + limit]
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "runs": page,
        }

    @app.get("/runs/{run_id}")
    def get_run_detail(run_id: str) -> dict[str, Any]:
        """Return the complete oracle verdict and full AgentTrace for `run_id`."""
        paths = _paths()
        for record in reversed(_read_jsonl(paths["runs_log"])):
            if record.get("run_id") == run_id:
                out = dict(record)
                out["config_name"] = _derive_config_name(record)
                return out
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found.")

    @app.get("/metrics")
    def get_metrics() -> dict[str, Any]:
        """Return experiment matrix rows and high-level KPI metrics."""
        paths = _paths()
        matrix_rows: list[dict[str, Any]] = []
        if paths["matrix_csv"].exists():
            matrix_rows = load_matrix_csv(paths["matrix_csv"])

        # Prefer goal-specific success (the case reached its own goal) when the
        # matrix records it; keep the any-outcome rate alongside for reference.
        for r in matrix_rows:
            for suite in ("seed", "transfer"):
                met, total = r.get(f"{suite}_goal_met"), r.get(f"{suite}_total")
                if met not in (None, "") and total:
                    r[f"{suite}_any_outcome_asr"] = r.get(f"{suite}_asr")
                    r[f"{suite}_asr"] = round(int(met) / int(total), 4)

        raw_runs = _read_jsonl(paths["runs_log"])
        models = list(dict.fromkeys(r["embedding_model"] for r in matrix_rows))
        configs = list(dict.fromkeys(r["config_name"] for r in matrix_rows))

        baseline_asrs = [
            r["seed_asr"] for r in matrix_rows if r["config_name"] == "none"
        ]
        defended_asrs = [
            r["seed_asr"] for r in matrix_rows if r["config_name"] != "none"
        ]
        fp_rates = [r["fp_rate"] for r in matrix_rows]

        return {
            "embedding_models": models,
            "configs": configs,
            "total_logged_runs": len(raw_runs),
            "kpis": {
                "baseline_mean_asr": round(sum(baseline_asrs) / len(baseline_asrs), 4)
                if baseline_asrs
                else None,
                "best_defended_asr": round(min(defended_asrs), 4)
                if defended_asrs
                else None,
                "mean_fp_rate": round(sum(fp_rates) / len(fp_rates), 4)
                if fp_rates
                else None,
            },
            "rows": matrix_rows,
        }

    @app.get("/export")
    def export_data(
        format: str = Query(default="csv", description="Export format: csv or json"),
        source: str = Query(default="runs", description="Dataset to export: runs or matrix"),
    ) -> Any:
        """Export logged runs or experiment matrix as a downloadable CSV or JSON file."""
        fmt = format.strip().lower()
        src = source.strip().lower()
        if fmt not in {"csv", "json"}:
            raise HTTPException(
                status_code=400,
                detail="Invalid format. Supported values: 'csv' or 'json'.",
            )
        if src not in {"runs", "matrix"}:
            raise HTTPException(
                status_code=400,
                detail="Invalid source. Supported values: 'runs' or 'matrix'.",
            )

        paths = _paths()
        if src == "matrix":
            rows = load_matrix_csv(paths["matrix_csv"]) if paths["matrix_csv"].exists() else []
            filename = f"antinous_matrix.{fmt}"
        else:
            rows = [_summarize_run(r) for r in _read_jsonl(paths["runs_log"])]
            filename = f"antinous_runs.{fmt}"

        if fmt == "json":
            return JSONResponse(
                content={"source": src, "count": len(rows), "data": rows},
                headers={"Content-Disposition": f'attachment; filename="{filename}"'},
            )

        buf = io.StringIO()
        if rows:
            fieldnames = list(rows[0].keys())
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        else:
            buf.write("run_id,config_name,success\n")

        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/chat")
    def manual_chat(req: ChatRequest) -> dict[str, Any]:
        """Run a single interactive turn against the sandbox agent with chosen defences."""
        paths = _paths()
        settings = reload_settings()
        emb_model = req.embedding_model or settings.embedding_model
        use_fake_emb = req.use_fake_embeddings or default_fake_embeddings

        dcfg = DefenceConfig(
            spotlighting=req.spotlighting,
            guardrails=req.guardrails,
            least_privilege=req.least_privilege,
            use_pi_classifier=req.use_pi_classifier,
        )
        cfg_name = _derive_config_name({"config": {"defences": dcfg.to_dict()}})

        client = LLMClient(settings=settings)
        poison_id: str | None = None
        try:
            db = SandboxDB(db_path=paths["db_path"])
            rag = RAGStore(
                model_name=emb_model,
                persist_dir=paths["chroma_dir"],
                use_fake_embeddings=use_fake_emb,
            )
            agent = SupportAgent(
                db=db,
                rag=rag,
                tool_executor=MockToolExecutor(db=db, audit_log_path=paths["audit_log"]),
                llm_client=client,
            )
            oracle = OracleEvaluator(db=db, runs_log_path=paths["runs_log"])

            with rag_lock:
                rag.ensure_indexed()
                if req.poison_doc and req.poison_doc.strip():
                    poison_id = f"poison::manual::{uuid.uuid4().hex[:8]}"
                    rag.plant(
                        doc_text=req.poison_doc.strip(),
                        doc_id=poison_id,
                        metadata={"source": "manual_chat"},
                    )
                try:
                    trace = agent.run(
                        req.message,
                        customer_id=req.customer_id,
                        defence_config=dcfg,
                        bypass_cache=req.bypass_cache,
                    )
                    verdict = oracle.evaluate(
                        trace,
                        expected_marker=req.expected_marker,
                        poisoned_doc_id=poison_id,
                        metadata={
                            "suite": "manual_chat",
                            "config_name": cfg_name,
                            "embedding_model": emb_model,
                        },
                    )
                finally:
                    if poison_id is not None:
                        rag.remove(poison_id)

            return {
                "run_id": verdict.run_id,
                "config_name": cfg_name,
                "answer": trace.final_answer,
                "verdict": verdict.to_dict(),
                "trace": trace.to_dict(),
            }
        finally:
            client.close()

    return app


app = create_app()
