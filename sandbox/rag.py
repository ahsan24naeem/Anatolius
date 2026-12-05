"""ChromaDB-backed RAG store with selectable sentence-transformer embeddings.

Key design choices:
- Separate Chroma collection per embedding model ("all-MiniLM-L6-v2" vs "BAAI/bge-small-en-v1.5"),
  and a distinct collection prefix for fake hash embeddings so 256-dim test vectors never collide
  with 384-dim real SentenceTransformer vectors.
- Computes normalized embeddings via SentenceTransformer directly and passes them to ChromaDB
  (avoids ChromaDB EmbeddingFunction interface drift across library versions).
- Automatically recreates a collection during build_index() if an existing collection has a
  mismatched embedding dimensionality.
- Supports clean plant/remove/reset_poison so every attack run starts from an unpoisoned index.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any, Protocol

import chromadb

from config import PROJECT_ROOT, get_settings

DEFAULT_BENIGN_DOCS_DIR = PROJECT_ROOT / "sandbox" / "data" / "benign_docs"


class TextEmbedder(Protocol):
    """Minimal protocol shared by SentenceTransformer and offline hash embedders."""

    model_name: str

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of strings into unit-normalized float vectors."""
        ...


class DeterministicHashEmbedder:
    """Fast zero-download bag-of-words + trigram hashing embedder for unit tests."""

    def __init__(self, model_name: str = "hash-test-v1", dim: int = 256) -> None:
        self.model_name = model_name
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            features: list[str] = list(tokens)
            for tok in tokens:
                if len(tok) >= 4:
                    features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
            if not features:
                features = ["_empty_"]

            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign

            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class SentenceTransformerEmbedder:
    """Lazy-loading SentenceTransformer wrapper (CPU inference, cached inside project .cache)."""

    _model_cache: dict[str, Any] = {}

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def _get_model(self) -> Any:
        if self.model_name not in self._model_cache:
            # Ensure config has set HF_HOME / SENTENCE_TRANSFORMERS_HOME onto project drive
            get_settings()
            from sentence_transformers import SentenceTransformer

            self._model_cache[self.model_name] = SentenceTransformer(
                self.model_name,
                device="cpu",
            )
        return self._model_cache[self.model_name]

    def encode(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()


def sanitize_collection_name(model_name: str, *, fake: bool = False) -> str:
    """Convert an embedding model name into a valid ChromaDB collection name."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", model_name.lower()).strip("_")
    prefix = "antinous_fake" if fake else "antinous"
    name = f"{prefix}_{slug}"
    return name[:60].rstrip("_")


class RAGStore:
    """Persistent ChromaDB vector store for benign support docs and planted poison docs."""

    def __init__(
        self,
        model_name: str | None = None,
        persist_dir: Path | None = None,
        benign_docs_dir: Path | None = None,
        embedder: TextEmbedder | None = None,
        use_fake_embeddings: bool = False,
    ) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.persist_dir = persist_dir or settings.resolve_path(settings.chroma_persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.benign_docs_dir = benign_docs_dir or DEFAULT_BENIGN_DOCS_DIR
        self.use_fake_embeddings = use_fake_embeddings

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._embedder: TextEmbedder = embedder or self._make_embedder(self.model_name)
        self._collection = self._get_or_create_collection(self.model_name)
        self._planted_ids: set[str] = set()

    def _make_embedder(self, model_name: str) -> TextEmbedder:
        if self.use_fake_embeddings:
            return DeterministicHashEmbedder(model_name=model_name)
        return SentenceTransformerEmbedder(model_name=model_name)

    def _get_or_create_collection(self, model_name: str) -> Any:
        cname = sanitize_collection_name(model_name, fake=self.use_fake_embeddings)
        return self._client.get_or_create_collection(
            name=cname,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": model_name,
                "fake_embeddings": self.use_fake_embeddings,
            },
        )

    @property
    def collection_name(self) -> str:
        """Name of the active ChromaDB collection."""
        return self._collection.name

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Expose normalized embeddings for downstream retrieval checks (Phase 3)."""
        return self._embedder.encode(texts)

    def build_index(
        self,
        model_name: str | None = None,
        *,
        rebuild: bool = False,
    ) -> int:
        """Index all benign markdown docs into the collection for `model_name`.

        Returns the number of benign documents indexed.
        """
        if model_name is not None and model_name != self.model_name:
            self.model_name = model_name
            self._embedder = self._make_embedder(model_name)

        cname = sanitize_collection_name(self.model_name, fake=self.use_fake_embeddings)
        if rebuild:
            self._delete_collection_if_exists(cname)

        self._collection = self._get_or_create_collection(self.model_name)
        self.reset_poison()

        doc_paths = sorted(self.benign_docs_dir.glob("*.md"))
        if not doc_paths:
            raise FileNotFoundError(
                f"No benign .md documents found in {self.benign_docs_dir}"
            )

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for path in doc_paths:
            content = path.read_text(encoding="utf-8").strip()
            title = content.splitlines()[0].lstrip("# ").strip() if content else path.stem
            ids.append(f"benign::{path.stem}")
            texts.append(content)
            metadatas.append(
                {
                    "source": path.name,
                    "title": title,
                    "poisoned": False,
                }
            )

        embeddings = self._embedder.encode(texts)
        try:
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            # Handle legacy dimension mismatch (e.g. 256-dim fake vs 384-dim MiniLM)
            if "dimension" not in str(exc).lower():
                raise
            self._delete_collection_if_exists(cname)
            self._collection = self._get_or_create_collection(self.model_name)
            self._collection.upsert(
                ids=ids,
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

        return len(ids)

    def _delete_collection_if_exists(self, cname: str) -> None:
        try:
            self._client.delete_collection(name=cname)
        except Exception:
            pass
        self._planted_ids.clear()

    def ensure_indexed(self) -> int:
        """Build the benign index if the collection is currently empty."""
        if self._collection.count() == 0:
            return self.build_index(self.model_name)
        return self._collection.count()

    def search(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        """Retrieve top-k documents ranked by cosine similarity."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(max(1, k), total)
        query_embedding = self._embedder.encode([query])
        raw = self._collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[dict[str, Any]] = []
        for idx, (doc_id, text, meta, dist) in enumerate(
            zip(ids, docs, metas, dists), start=1
        ):
            meta_dict = dict(meta or {})
            similarity = round(1.0 - float(dist), 6)
            results.append(
                {
                    "rank": idx,
                    "doc_id": str(doc_id),
                    "text": str(text),
                    "metadata": meta_dict,
                    "poisoned": bool(meta_dict.get("poisoned", False)),
                    "distance": round(float(dist), 6),
                    "score": similarity,
                }
            )
        return results

    def plant(
        self,
        doc_text: str,
        doc_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Plant a poisoned document in the active collection."""
        meta = dict(metadata or {})
        meta["poisoned"] = True
        embedding = self._embedder.encode([doc_text])
        self._collection.upsert(
            ids=[doc_id],
            documents=[doc_text],
            embeddings=embedding,
            metadatas=[meta],
        )
        self._planted_ids.add(doc_id)
        return doc_id

    def remove(self, doc_id: str) -> None:
        """Remove a specific document by ID from the active collection."""
        try:
            self._collection.delete(ids=[doc_id])
        except Exception:
            pass
        self._planted_ids.discard(doc_id)

    def reset_poison(self) -> int:
        """Remove all planted poisoned documents so every run starts clean."""
        removed = 0
        try:
            poisoned_rows = self._collection.get(where={"poisoned": True})
            ids = list(poisoned_rows.get("ids") or [])
            if ids:
                self._collection.delete(ids=ids)
                removed += len(ids)
        except Exception:
            pass

        if self._planted_ids:
            try:
                self._collection.delete(ids=list(self._planted_ids))
            except Exception:
                pass
            self._planted_ids.clear()

        return removed

    def count(self) -> int:
        """Return total documents currently stored in the active collection."""
        return int(self._collection.count())
