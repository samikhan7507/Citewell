"""
Retrieval for Citewell.

WHY A SEPARATE RETRIEVER CLASS (RATHER THAN CALLING VectorStore.search DIRECTLY):
The retriever is the layer that turns a raw user question into embedded-
query search results. Keeping it separate from VectorStore matters because:
  1. VectorStore shouldn't need to know about the Embedder — it just stores
     and searches vectors. Mixing those concerns would make VectorStore
     harder to test and reuse.
  2. This is the natural place to add retrieval-quality improvements later
     (e.g. re-ranking, metadata filtering by document type) without touching
     the storage layer or the embedding layer. Keyword and hybrid search were
     added exactly this way: each retrieval experiment is a change in ONE place.
  3. It gives evaluation a single, stable function to call
     (`retrieve`) when measuring precision/recall against a test set,
     regardless of what's happening underneath.
"""

from dataclasses import dataclass
from typing import List, Optional

from citewell.embeddings.embedder import Embedder
from citewell.retrieval.bm25 import BM25Index, reciprocal_rank_fusion
from citewell.vectorstore.store import VectorStore
from citewell.chunking.chunker import Chunk
from citewell import config

RETRIEVAL_MODES = ("dense", "bm25", "hybrid")


@dataclass
class RetrievalResult:
    """One retrieved chunk plus its similarity score, ready for the generation step."""

    chunk: Chunk
    score: float


class Retriever:
    """
    Ties an Embedder and a VectorStore together behind a single
    `retrieve(query)` method — the only thing the generation step (and
    the evaluation harness) needs to know about.
    """

    def __init__(self, embedder: Embedder, vectorstore: VectorStore):
        self.embedder = embedder
        self.vectorstore = vectorstore
        self._bm25: Optional[BM25Index] = None  # built on first keyword/hybrid query

    @property
    def bm25(self) -> BM25Index:
        """Keyword index over the stored chunks (the store is read-only after building, so it never goes stale)."""
        if self._bm25 is None:
            self._bm25 = BM25Index([chunk.text for chunk in self.vectorstore.chunks])
        return self._bm25

    def retrieve(
        self, query: str, top_k: int = None, min_score: float = None, mode: str = None
    ) -> List[RetrievalResult]:
        """
        Embed the query and return the top_k most similar chunks.

        top_k defaults to config.TOP_K if not specified, keeping this
        consistent with the rest of the pipeline's configuration and easy
        to override for experiments (e.g. testing top_k=2 vs
        top_k=8 for precision/recall tradeoffs).

        min_score, if given, drops any result whose similarity score falls
        below the threshold — even if top_k would otherwise allow more
        slots. WHY THIS EXISTS: top_k alone guarantees a FIXED NUMBER of
        results, not that all of them are actually relevant. For a small,
        curated corpus (the sample documents), this doesn't matter —
        top_k=2 was empirically measured to achieve perfect recall there.
        But for an arbitrary user-uploaded document (upload
        mode), which can be far larger and topically diverse, blindly
        passing top_k chunks to the LLM risks padding the context with
        genuinely irrelevant material once a query's true matches are
        exhausted. min_score is an opt-in safety net for exactly that
        case — left as None (no filtering) by default so it never changes
        the already-measured demo-mode behavior.

        mode picks the strategy (default: config.RETRIEVAL_MODE):
          "dense":  nearest neighbours by embedding similarity (the measured baseline).
          "bm25":   exact-term keyword ranking.
          "hybrid": dense and BM25 rankings merged by reciprocal rank fusion.
        In every mode the returned score is the cosine similarity between the query and the
        chunk, so min_score and the scores shown to users mean the same thing whichever
        strategy ranked the chunks.
        """
        if not query or not query.strip():
            return []

        top_k = config.TOP_K if top_k is None else top_k
        mode = (mode or config.RETRIEVAL_MODE).lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {RETRIEVAL_MODES}, got {mode!r}.")
        query_embedding = self.embedder.embed_query(query)

        if mode == "dense":
            raw_results = self.vectorstore.search(query_embedding, top_k=top_k)
        else:
            pool = max(top_k * 4, 10)  # candidates drawn from each ranking before fusing
            keyword = [i for i, _ in self.bm25.top(query, pool)]
            if mode == "bm25":
                ranked = keyword[:top_k]
            else:
                dense = [i for i, _ in self.vectorstore.search_indices(query_embedding, pool)]
                ranked = [i for i, _ in reciprocal_rank_fusion([dense, keyword])][:top_k]
            scores = self.vectorstore.cosine_scores(query_embedding, ranked)
            raw_results = [(self.vectorstore.chunks[i], score) for i, score in zip(ranked, scores)]

        results = [RetrievalResult(chunk=chunk, score=score) for chunk, score in raw_results]
        if min_score is not None:
            results = [r for r in results if r.score >= min_score]
        return results

    @classmethod
    def from_saved_store(cls, embedder: Embedder = None, directory: str = None) -> "Retriever":
        """
        Convenience constructor: load a previously persisted VectorStore
        from disk and pair it with an Embedder. This is what the API
        and CLI use at query time, since the
        index is built once (ingestion) and queried many times afterward.
        """
        embedder = embedder or Embedder()
        vectorstore = VectorStore.load(directory)
        return cls(embedder=embedder, vectorstore=vectorstore)
