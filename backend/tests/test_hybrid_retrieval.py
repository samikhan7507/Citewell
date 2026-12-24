"""Keyword search, rank fusion, hybrid retrieval, bootstrap stats and the unanswerable-question set."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from citewell.chunking.chunker import Chunk
from citewell.evaluation.stats import bootstrap_ci
from citewell.evaluation.unanswerable import (
    answer_has_keywords, is_abstention, load_unanswerable,
)
from citewell.retrieval.bm25 import BM25Index, reciprocal_rank_fusion, tokenize
from citewell.retrieval.retriever import Retriever

DOCS = [
    "3. RENT. Tenant shall pay monthly rent of $2,400.00 due on the first day of each month.",
    "7. PETS. No pets are permitted without written consent. An additional pet deposit of $500.00 applies.",
    "2. TERM. The lease term commences on January 1, 2025 and ends on December 31, 2025.",
    "2. INTEREST RATE. The loan bears interest at a fixed annual rate of 6.75%.",
]


class TokenizeTests(unittest.TestCase):
    def test_amounts_and_percentages(self):
        self.assertEqual(tokenize("$2,400.00 at 6.75%"), ["2400.00", "2400", "6.75"])
        self.assertEqual(tokenize("The rent, and the fee"), ["rent", "fee"])  # stopwords dropped

    def test_empty(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize(None), [])


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index(DOCS)

    def test_finds_exact_terms(self):
        self.assertEqual(self.index.top("What is the monthly rent?", 1)[0][0], 0)
        self.assertEqual(self.index.top("pet deposit", 1)[0][0], 1)
        self.assertEqual(self.index.top("6.75%", 1)[0][0], 3)

    def test_whole_dollar_amount_matches_with_or_without_decimals(self):
        for query in ("2,400", "$2,400.00"):
            self.assertEqual(self.index.top(query, 1)[0][0], 0, query)

    def test_no_match_returns_nothing(self):
        self.assertEqual(self.index.top("zebra", 3), [])
        self.assertEqual(BM25Index([]).top("rent", 3), [])

    def test_rare_terms_outweigh_common_ones(self):
        index = BM25Index(["rent rent rent rent", "rent deposit", "the deposit zebra"])
        self.assertEqual(index.top("zebra rent", 1)[0][0], 2)


class FusionTests(unittest.TestCase):
    def test_items_in_both_lists_rise(self):
        fused = [i for i, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 1, 9]])]
        self.assertEqual(fused[:2], [1, 3])
        self.assertIn(9, fused)

    def test_empty(self):
        self.assertEqual(reciprocal_rank_fusion([[], []]), [])


class _FakeStore:
    """Stores unit vectors; mimics the VectorStore methods the retriever uses."""

    def __init__(self, texts, vectors):
        self.chunks = [Chunk(t, "doc.pdf", 1, f"c{i}", "clause_aware") for i, t in enumerate(texts)]
        self.vectors = np.array(vectors, dtype="float32")

    def search_indices(self, query, top_k=None):
        scores = self.vectors @ query
        order = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in order]

    def search(self, query, top_k=None):
        return [(self.chunks[i], s) for i, s in self.search_indices(query, top_k)]

    def cosine_scores(self, query, indices):
        return [float(self.vectors[i] @ query) for i in indices]


class _FakeEmbedder:
    def embed_query(self, query):
        return np.array([1.0, 0.0], dtype="float32")


class HybridRetrieverTests(unittest.TestCase):
    def setUp(self):
        # Chunk 0 holds the answer ($2,400.00) but sits far from the query in embedding space.
        texts = [DOCS[0], "General notes about tenants and premises.", "Unrelated governing law text.", "More general lease prose."]
        vectors = [[0.10, 0.995], [0.99, 0.14], [0.95, 0.31], [0.97, 0.24]]
        self.retriever = Retriever(_FakeEmbedder(), _FakeStore(texts, vectors))

    def sources(self, mode, query="What is $2,400?"):
        return [r.chunk.chunk_id for r in self.retriever.retrieve(query, top_k=2, mode=mode)]

    def test_dense_misses_the_exact_figure_but_hybrid_and_bm25_find_it(self):
        self.assertNotIn("c0", self.sources("dense"))
        self.assertIn("c0", self.sources("bm25"))
        self.assertIn("c0", self.sources("hybrid"))

    def test_scores_are_cosine_in_every_mode(self):
        for mode in ("dense", "bm25", "hybrid"):
            for result in self.retriever.retrieve("What is $2,400?", top_k=2, mode=mode):
                expected = float(self.retriever.vectorstore.vectors[int(result.chunk.chunk_id[1:])] @ np.array([1.0, 0.0]))
                self.assertAlmostEqual(result.score, expected, places=5)

    def test_min_score_still_filters_in_hybrid_mode(self):
        results = self.retriever.retrieve("What is $2,400?", top_k=2, min_score=0.5, mode="hybrid")
        self.assertTrue(all(r.score >= 0.5 for r in results))
        self.assertNotIn("c0", [r.chunk.chunk_id for r in results])  # its cosine is only 0.10

    def test_invalid_mode_and_blank_query(self):
        with self.assertRaises(ValueError):
            self.retriever.retrieve("rent", mode="magic")
        self.assertEqual(self.retriever.retrieve("   ", mode="hybrid"), [])

    def test_explicit_zero_top_k_is_respected(self):
        self.assertEqual(self.retriever.retrieve("rent", top_k=0, mode="dense"), [])


class StatsTests(unittest.TestCase):
    def test_interval_brackets_the_mean_and_is_reproducible(self):
        values = [1, 1, 1, 0.5, 0, 1, 1, 0.33, 1, 1]
        mean, low, high = bootstrap_ci(values)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)
        self.assertEqual(bootstrap_ci(values), (mean, low, high))

    def test_degenerate_inputs(self):
        self.assertEqual(bootstrap_ci([]), (0.0, 0.0, 0.0))
        self.assertEqual(bootstrap_ci([0.7]), (0.7, 0.7, 0.7))
        self.assertEqual(bootstrap_ci([1, 1, 1, 1]), (1.0, 1.0, 1.0))


class UnanswerableTests(unittest.TestCase):
    def test_shipped_set_loads_with_unique_ids(self):
        items = load_unanswerable()
        self.assertGreaterEqual(len(items), 10)
        self.assertEqual(len({i.id for i in items}), len(items))

    def test_abstention_detection(self):
        for text in (
            "The retrieved documents don't contain enough information to answer this question.",
            "The retrieved documents don\u2019t contain enough information to answer this question.",
            "The lease does not mention parking.",
            "I cannot find the CEO in the context.",
            "No information is provided about dividends.",
        ):
            self.assertTrue(is_abstention(text), text)
        for text in ("The monthly rent is $2,400.00 (Source 1).", "Meridian Properties LLC (Source 1).", ""):
            self.assertFalse(is_abstention(text), text)

    def test_keyword_proxy(self):
        self.assertTrue(answer_has_keywords("Rent is $2,400.00 per month (Source 1).", ["$2,400.00"]))
        self.assertTrue(answer_has_keywords("net  revenue was $3,150 million", ["$3,150"]))
        self.assertFalse(answer_has_keywords("Rent is $2,500.", ["$2,400.00"]))

    def test_malformed_file_is_rejected(self):
        folder = Path(tempfile.mkdtemp())
        (folder / "bad.json").write_text(json.dumps([{"id": "x"}]))
        with self.assertRaises(ValueError):
            load_unanswerable(folder)


if __name__ == "__main__":
    unittest.main()
