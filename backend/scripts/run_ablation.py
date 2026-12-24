"""
Retrieval ablation: which design choices actually help? No API key needed (retrieval only).

    python scripts/run_ablation.py                 # default grid, top_k = 1, 2, 4
    python scripts/run_ablation.py --top-k 2 4 --output storage/eval_results/ablation.json

Compares, on the labelled questions:
  * chunking:  clause-aware (CiteWell's strategy) vs plain recursive splitting (the usual default)
  * retrieval: dense (embeddings) vs bm25 (keywords) vs hybrid (both, rank-fused)

Relevance is judged by content, the same way for every chunking strategy: a retrieved passage is
relevant when it comes from the right document AND contains the expected keywords. (The
clause-number test used elsewhere cannot be applied to recursive chunks, which carry none.)
Each cell reports MRR and Recall@k with a 95% bootstrap interval over questions, because with a
couple of dozen questions a gap smaller than the interval is not evidence of a real difference.
"""

import _bootstrap  # noqa: F401

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from citewell import config
from citewell.embeddings.embedder import Embedder
from citewell.evaluation.stats import bootstrap_ci
from citewell.evaluation.test_sets_loader import load_all_test_sets
from citewell.pipeline import load_and_chunk_documents
from citewell.retrieval.retriever import RETRIEVAL_MODES, Retriever
from citewell.vectorstore.store import VectorStore


def content_relevant(chunk, item) -> bool:
    text = chunk.text.lower()
    return chunk.source == item.expected_source_doc and all(k.lower() in text for k in item.expected_keywords)


def run_cell(retriever, items, mode, top_k):
    reciprocal, hits = [], []
    for item in items:
        results = retriever.retrieve(item.question, top_k=top_k, mode=mode)
        rank = next((r for r, res in enumerate(results, start=1) if content_relevant(res.chunk, item)), None)
        reciprocal.append(1.0 / rank if rank else 0.0)
        hits.append(1.0 if rank else 0.0)
    mrr, mrr_lo, mrr_hi = bootstrap_ci(reciprocal)
    rec, rec_lo, rec_hi = bootstrap_ci(hits)
    return {"mrr": mrr, "mrr_ci": [mrr_lo, mrr_hi], "recall": rec, "recall_ci": [rec_lo, rec_hi]}


def main() -> None:
    parser = argparse.ArgumentParser(description="CiteWell retrieval ablation (chunking x retrieval mode)")
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--output", type=str, default=str(config.EVAL_RESULTS_DIR / "ablation.json"))
    args = parser.parse_args()

    config.configure_logging()
    items = load_all_test_sets()
    embedder = Embedder()
    print(f"{len(items)} answerable questions | embedder: {embedder.model_name} ({embedder.backend})\n")

    rows = []
    for strategy in ("clause", "recursive"):
        chunks = load_and_chunk_documents(verbose=False, strategy=strategy)
        store = VectorStore(embedding_dim=embedder.embedding_dim, embedding_model=embedder.model_name)
        store.add(chunks, embedder.embed_texts([c.text for c in chunks]))
        retriever = Retriever(embedder=embedder, vectorstore=store)
        for mode in RETRIEVAL_MODES:
            for k in args.top_k:
                cell = run_cell(retriever, items, mode, k)
                rows.append({"chunking": strategy, "mode": mode, "top_k": k, "num_chunks": len(chunks), **cell})

    header = f"{'chunking':<10}{'retrieval':<9}{'k':>3} {'chunks':>6}  {'MRR (95% CI)':<24}{'Recall@k (95% CI)':<24}"
    print(header + "\n" + "-" * len(header))
    for r in rows:
        print(
            f"{r['chunking']:<10}{r['mode']:<9}{r['top_k']:>3} {r['num_chunks']:>6}  "
            f"{r['mrr']:.3f} ({r['mrr_ci'][0]:.2f}-{r['mrr_ci'][1]:.2f})".ljust(48)
            + f"{r['recall']:.3f} ({r['recall_ci'][0]:.2f}-{r['recall_ci'][1]:.2f})"
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"timestamp": datetime.now(timezone.utc).isoformat(), "embedding_model": embedder.model_name,
             "embedding_backend": embedder.backend, "num_questions": len(items), "rows": rows}, indent=2)
    )
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
