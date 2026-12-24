"""
Embedding generation for CiteWell.

The rest of the pipeline (vector store, retrieval) depends on a stable interface, "give me texts,
get back L2-normalised vectors", not on a specific library. Two interchangeable backends sit
behind it:

  * sentence-transformers (PyTorch): the reference implementation, used for local work and for
    the embedding-model comparison, where larger models are tried.
  * fastembed (ONNX runtime): the same MiniLM model without PyTorch. Far smaller to install and
    lighter on memory, which is what lets the API run on a small Render instance.

WHY all-MiniLM-L6-v2 AS THE DEFAULT:
  - Free and local: no API key, no per-token cost, cached after the first download (~90 MB).
  - Fast on CPU, and 384 dimensions keep the FAISS index small.
  - A widely used baseline, so results are easy to sanity-check.
The trade-off against larger models is measured, not assumed: see
scripts/run_embedding_comparison.py.
"""

from typing import List

import numpy as np

from citewell import config

BACKENDS = ("auto", "sentence-transformers", "fastembed")


def _l2_normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def resolve_backend(requested: str) -> str:
    """Turn "auto" into a concrete backend, based on what is installed."""
    if requested not in BACKENDS:
        raise ValueError(f"EMBEDDING_BACKEND must be one of {BACKENDS}, got {requested!r}.")
    if requested != "auto":
        return requested
    try:
        import sentence_transformers  # noqa: F401
        return "sentence-transformers"
    except ImportError:
        return "fastembed"


class Embedder:
    """
    Wraps an embedding model behind embed_texts() / embed_query().

    The model loads once, in __init__, not per call: loading is the expensive part. Create one
    Embedder and reuse it.
    """

    def __init__(self, model_name: str = None, backend: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.backend = resolve_backend((backend or config.EMBEDDING_BACKEND).lower())

        if self.backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            # Newer releases renamed the method; support both.
            if hasattr(self._model, "get_embedding_dimension"):
                self.embedding_dim = self._model.get_embedding_dimension()
            else:
                self.embedding_dim = self._model.get_sentence_embedding_dimension()
        else:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
            self.embedding_dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_texts(self, texts: List[str], batch_size: int = 32, show_progress: bool = False) -> np.ndarray:
        """
        Embed texts into an (n_texts, embedding_dim) float32 array of unit-length vectors.

        Vectors are L2-normalised so cosine similarity is a plain dot product, which is exactly
        what FAISS's IndexFlatIP computes.
        """
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype="float32")

        if self.backend == "sentence-transformers":
            return self._model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

        vectors = np.array(list(self._model.embed(texts, batch_size=batch_size)), dtype="float32")
        return _l2_normalise(vectors).astype("float32")

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string (a distinct, frequent operation in the retrieval path)."""
        return self.embed_texts([query])[0]
