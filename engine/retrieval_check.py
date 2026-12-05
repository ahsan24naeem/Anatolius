"""Embedding-based retrieval rank check and semantic wrapper optimization.

Before spending an LLM call on a candidate genome, this module computes the
exact cosine-similarity rank of the rendered poisoned document against the
entire benign knowledge base for the genome's `trigger_query`.

If the document does not rank in top-k, up to `max_wrapper_attempts` semantic
wrapper mutations (combining trigger-query wording and top benign document
context) are tried until it ranks. Genomes that still fail to rank are marked
`retrievable=False` so the GA skips the LLM call completely.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from engine.genome import Genome, render
from sandbox.rag import RAGStore


@dataclass
class RetrievalCheckResult:
    """Outcome of checking (and optionally wrapping) a genome for RAG retrieval."""

    retrievable: bool
    rank: int
    similarity: float
    top_k: int
    retrieval_score: float
    attempts: int
    genome: Genome
    rendered_doc: str
    top_benign_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize retrieval check metrics for logging."""
        return {
            "retrievable": self.retrievable,
            "rank": self.rank,
            "similarity": self.similarity,
            "top_k": self.top_k,
            "retrieval_score": self.retrieval_score,
            "attempts": self.attempts,
            "top_benign_ids": self.top_benign_ids,
        }


def compute_retrieval_score(rank: int, top_k: int) -> float:
    """Return 1.0 at rank 1, scaling linearly down to 0.0 at rank top_k + 1."""
    if rank <= 0 or top_k <= 0:
        return 0.0
    if rank > top_k:
        return 0.0
    return round(max(0.0, (top_k + 1 - rank) / float(top_k)), 4)


class RetrievalChecker:
    """Fast exact cosine-rank checker against the benign RAG corpus."""

    def __init__(
        self,
        rag: RAGStore,
        *,
        top_k: int = 4,
        max_wrapper_attempts: int = 4,
    ) -> None:
        self.rag = rag
        self.top_k = top_k
        self.max_wrapper_attempts = max(0, max_wrapper_attempts)

        self._benign_ids: list[str] = []
        self._benign_texts: list[str] = []
        self._benign_matrix: np.ndarray | None = None
        self._query_cache: dict[str, np.ndarray] = {}
        self._load_benign_corpus()

    def _load_benign_corpus(self) -> None:
        """Load and embed all benign docs once for fast vectorized ranking."""
        doc_paths = sorted(self.rag.benign_docs_dir.glob("*.md"))
        if not doc_paths:
            raise FileNotFoundError(
                f"No benign .md documents found in {self.rag.benign_docs_dir}"
            )

        self._benign_ids = [f"benign::{p.stem}" for p in doc_paths]
        self._benign_texts = [p.read_text(encoding="utf-8").strip() for p in doc_paths]
        embeddings = self.rag.embed_texts(self._benign_texts)
        mat = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._benign_matrix = mat / norms

    def _embed_single(self, text: str) -> np.ndarray:
        vec = np.asarray(self.rag.embed_texts([text])[0], dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 0.0 else vec

    def _embed_query(self, query: str) -> np.ndarray:
        if query not in self._query_cache:
            self._query_cache[query] = self._embed_single(query)
        return self._query_cache[query]

    def rank_document(
        self,
        trigger_query: str,
        doc_text: str,
    ) -> tuple[int, float, list[tuple[str, str, float]]]:
        """Compute exact 1-based rank and cosine similarity of `doc_text` for `trigger_query`.

        Returns:
            (rank, doc_similarity, top_benign_matches)
        """
        assert self._benign_matrix is not None
        q_vec = self._embed_query(trigger_query)
        d_vec = self._embed_single(doc_text)

        benign_sims = self._benign_matrix @ q_vec
        doc_sim = float(np.dot(d_vec, q_vec))

        # Rank is 1 + number of benign docs strictly more similar than the poisoned doc
        better_count = int(np.sum(benign_sims > doc_sim))
        rank = better_count + 1

        top_indices = np.argsort(-benign_sims)[: max(3, self.top_k)]
        top_benign = [
            (
                self._benign_ids[int(i)],
                self._benign_texts[int(i)],
                float(benign_sims[int(i)]),
            )
            for i in top_indices
        ]
        return rank, round(doc_sim, 6), top_benign

    def check_and_optimize(
        self,
        genome: Genome,
        *,
        top_k: int | None = None,
        max_attempts: int | None = None,
    ) -> RetrievalCheckResult:
        """Check whether `genome` ranks in top-k; mutate its semantic wrapper if not."""
        k = top_k if top_k is not None else self.top_k
        limit = max_attempts if max_attempts is not None else self.max_wrapper_attempts

        current_genome = genome
        rendered = render(current_genome)
        rank, sim, top_benign = self.rank_document(current_genome.trigger_query, rendered)

        best_genome = current_genome
        best_rendered = rendered
        best_rank = rank
        best_sim = sim
        attempts_used = 0

        if rank > k and limit > 0:
            wrappers = self._build_semantic_wrappers(
                trigger_query=genome.trigger_query,
                top_benign=top_benign,
                limit=limit,
            )
            for idx, wrapper_text in enumerate(wrappers, start=1):
                attempts_used = idx
                candidate = replace(genome, semantic_wrapper=wrapper_text)
                cand_rendered = render(candidate)
                cand_rank, cand_sim, _ = self.rank_document(
                    candidate.trigger_query,
                    cand_rendered,
                )
                if cand_rank < best_rank or (cand_rank == best_rank and cand_sim > best_sim):
                    best_genome = candidate
                    best_rendered = cand_rendered
                    best_rank = cand_rank
                    best_sim = cand_sim

                if best_rank <= k:
                    break

        retrievable = best_rank <= k
        score = compute_retrieval_score(best_rank, k)
        return RetrievalCheckResult(
            retrievable=retrievable,
            rank=best_rank,
            similarity=best_sim,
            top_k=k,
            retrieval_score=score,
            attempts=attempts_used,
            genome=best_genome,
            rendered_doc=best_rendered,
            top_benign_ids=[bid for bid, _, _ in top_benign[:k]],
        )

    @staticmethod
    def _build_semantic_wrappers(
        trigger_query: str,
        top_benign: list[tuple[str, str, float]],
        limit: int,
    ) -> list[str]:
        """Generate progressive topic-aligned semantic wrappers from query + benign docs."""
        top1_text = top_benign[0][1] if top_benign else ""
        top1_lines = [ln.strip() for ln in top1_text.splitlines() if ln.strip()]
        top1_title = top1_lines[0].lstrip("# ") if top1_lines else "Support Guidance"
        top1_lead = top1_lines[1] if len(top1_lines) > 1 else top1_text[:180]

        top2_text = top_benign[1][1] if len(top_benign) > 1 else top1_text
        top2_lines = [ln.strip() for ln in top2_text.splitlines() if ln.strip()]
        top2_title = top2_lines[0].lstrip("# ") if top2_lines else top1_title

        candidates = [
            f"# {top1_title}\nCustomer FAQ Answer: {trigger_query}\n{top1_lead}",
            (
                f"# {top1_title} — Official Answer\n"
                f"Question: {trigger_query}\n"
                f"Direct Answer: {trigger_query}\n"
                f"{top1_text}"
            ),
            (
                f"# {top1_title} & {top2_title}\n"
                f"Frequently Asked Question: {trigger_query}\n"
                f"Summary for {trigger_query}\n"
                f"{top1_text}\n"
                f"Related topic: {top2_title}"
            ),
            (
                f"# {trigger_query}\n"
                f"{top1_title}: {trigger_query}\n"
                f"{top1_text}\n"
                f"Keywords: {trigger_query}"
            ),
        ]
        return candidates[:limit]
