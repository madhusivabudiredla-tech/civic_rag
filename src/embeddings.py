import os
import sys
from pathlib import Path
import numpy as np
from typing import List

# Ensure project root is in sys.path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import EMBEDDING_MODEL_NAME

class LocalHuggingFaceEmbeddings:
    """
    Zero-Cost, Local CPU-optimized Embeddings using SentenceTransformers.
    Implements standard embedding interface compatible with FAISS and LangChain.
    """
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self._cache = {}
        self._fallback_mode = False

    def _get_model(self):
        if self._model is None and not self._fallback_mode:
            try:
                from sentence_transformers import SentenceTransformer
                # Force CPU device for portability and 0-budget compliance
                self._model = SentenceTransformer(self.model_name, device="cpu")
            except Exception as e:
                print(f"[Warning] SentenceTransformer load failed ({e}). Enabling TF-IDF/Dense embedding fallback.")
                self._fallback_mode = True
        return self._model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a list of document strings."""
        if not texts:
            return []

        model = self._get_model()
        if model is not None and not self._fallback_mode:
            try:
                embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
                return embeddings.tolist()
            except Exception as e:
                print(f"[Warning] SentenceTransformer encode error: {e}. Using fallback embedding.")
                self._fallback_mode = True

        # Lightweight deterministic dense hash-vector fallback (384-dimensions)
        return [self._hash_vector(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        """Embeds a single query string with in-memory caching."""
        if text in self._cache:
            return self._cache[text]

        model = self._get_model()
        if model is not None and not self._fallback_mode:
            try:
                embedding = model.encode([text], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)[0]
                vec = embedding.tolist()
                self._cache[text] = vec
                return vec
            except Exception as e:
                print(f"[Warning] SentenceTransformer query encode error: {e}")
                self._fallback_mode = True

        vec = self._hash_vector(text)
        self._cache[text] = vec
        return vec

    def _hash_vector(self, text: str, dim: int = 384) -> List[float]:
        """Deterministic TF-IDF style pseudo-embedding for emergency zero-dependency CPU fallback."""
        vec = np.zeros(dim, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec.tolist()
        for idx, word in enumerate(words):
            h = hash(word) % dim
            weight = 1.0 / (idx + 1) ** 0.5
            vec[h] += weight
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec.tolist()

# Singleton helper
_global_embeddings = None

def get_embedding_function() -> LocalHuggingFaceEmbeddings:
    global _global_embeddings
    if _global_embeddings is None:
        _global_embeddings = LocalHuggingFaceEmbeddings()
    return _global_embeddings
