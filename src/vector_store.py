import os
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

# Ensure project root is in sys.path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import VECTOR_INDEX_DIR, TOP_K_RETRIEVAL
from src.document_loader import Document
from src.embeddings import get_embedding_function, LocalHuggingFaceEmbeddings

class CivicVectorStore:
    """
    High-performance, zero-cost local vector database powered by FAISS
    with automatic CPU optimization and serializable persistence.
    """
    def __init__(self, index_dir: Path = VECTOR_INDEX_DIR, embedding_fn: Optional[LocalHuggingFaceEmbeddings] = None):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_fn = embedding_fn or get_embedding_function()
        self.faiss_index = None
        self.documents: List[Document] = []
        self.faiss_file = self.index_dir / "index.faiss"
        self.meta_file = self.index_dir / "documents.pkl"
        self.numpy_fallback_file = self.index_dir / "embeddings.npy"

    def build_from_documents(self, documents: List[Document]) -> bool:
        """Computes embeddings for all document chunks and builds the index."""
        if not documents:
            print("No documents provided for indexing.")
            return False

        print(f"Embedding {len(documents)} document chunks locally...")
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_fn.embed_documents(texts)
        emb_matrix = np.array(embeddings, dtype=np.float32)

        # Normalize for cosine similarity
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        emb_matrix = emb_matrix / norms

        self.documents = documents

        # Try building native FAISS IndexFlatIP (Inner Product = Cosine Similarity for normalized vectors)
        try:
            import faiss
            dim = emb_matrix.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(emb_matrix)
            self.faiss_index = index
            print(f"FAISS Index FlatIP constructed with {index.ntotal} vectors (dimension {dim}).")
        except Exception as e:
            print(f"[Info] FAISS direct build note ({e}). Using optimized matrix cosine search.")
            self.faiss_index = None

        # Save to disk
        self.save()
        return True

    def save(self):
        """Persists index and document chunks to disk."""
        # 1. Save document objects
        with open(self.meta_file, "wb") as f:
            pickle.dump(self.documents, f)

        # 2. Save FAISS index if available
        if self.faiss_index is not None:
            try:
                import faiss
                faiss.write_index(self.faiss_index, str(self.faiss_file))
                print(f"Saved FAISS index to {self.faiss_file}")
            except Exception as e:
                print(f"Error saving FAISS index: {e}")

        # 3. Always save numpy normalized embeddings as robust portable backup
        texts = [doc.page_content for doc in self.documents]
        raw_embs = np.array(self.embedding_fn.embed_documents(texts), dtype=np.float32)
        norms = np.linalg.norm(raw_embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        np.save(self.numpy_fallback_file, raw_embs / norms)
        print(f"Persisted vector database & {len(self.documents)} document chunks to {self.index_dir}")

    def load(self) -> bool:
        """Loads serialized index and documents from disk."""
        if not self.meta_file.exists():
            return False

        try:
            with open(self.meta_file, "rb") as f:
                self.documents = pickle.load(f)

            if self.faiss_file.exists():
                try:
                    import faiss
                    self.faiss_index = faiss.read_index(str(self.faiss_file))
                    print(f"Loaded FAISS index with {self.faiss_index.ntotal} vectors.")
                    return True
                except Exception as e:
                    print(f"FAISS index load note: {e}")

            if self.numpy_fallback_file.exists():
                print(f"Loaded {len(self.documents)} documents with cached embedding matrix.")
                return True

            return len(self.documents) > 0
        except Exception as e:
            print(f"Failed to load vector store from {self.index_dir}: {e}")
            return False

    def similarity_search_with_score(
        self,
        query: str,
        k: int = TOP_K_RETRIEVAL,
        category_filter: Optional[str] = None
    ) -> List[Tuple[Document, float]]:
        """
        Performs Top-K similarity search on policy documents.
        Returns list of (Document, score) where score is similarity in [0, 1].
        """
        if not self.documents:
            loaded = self.load()
            if not loaded or not self.documents:
                return []

        query_vec = np.array(self.embedding_fn.embed_query(query), dtype=np.float32)
        q_norm = np.linalg.norm(query_vec)
        if q_norm > 0:
            query_vec /= q_norm
        query_vec = np.expand_dims(query_vec, axis=0)

        # 1. FAISS Search
        if self.faiss_index is not None:
            try:
                # Retrieve slightly more to allow category filtering
                fetch_k = min(len(self.documents), k * 3 if category_filter and category_filter != "All Categories" else k)
                scores, indices = self.faiss_index.search(query_vec, fetch_k)
                
                results = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0 or idx >= len(self.documents):
                        continue
                    doc = self.documents[idx]
                    if category_filter and category_filter != "All Categories":
                        if doc.metadata.get("category") != category_filter:
                            continue
                    # Scale cosine score from [-1, 1] to [0, 1]
                    norm_score = float(max(0.0, min(1.0, (score + 1.0) / 2.0)))
                    results.append((doc, norm_score))
                    if len(results) >= k:
                        break
                return results
            except Exception as e:
                print(f"FAISS search warning ({e}), falling back to matrix dot-product.")

        # 2. Numpy Matrix Dot-Product Search (100% Reliable CPU Fallback)
        if self.numpy_fallback_file.exists():
            emb_matrix = np.load(self.numpy_fallback_file)
        else:
            texts = [d.page_content for d in self.documents]
            emb_matrix = np.array(self.embedding_fn.embed_documents(texts), dtype=np.float32)
            norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            emb_matrix = emb_matrix / norms

        sims = np.dot(emb_matrix, query_vec.T).squeeze()
        sorted_indices = np.argsort(-sims)

        results = []
        for idx in sorted_indices:
            doc = self.documents[idx]
            if category_filter and category_filter != "All Categories":
                if doc.metadata.get("category") != category_filter:
                    continue
            raw_score = float(sims[idx])
            norm_score = float(max(0.0, min(1.0, (raw_score + 1.0) / 2.0)))
            results.append((doc, norm_score))
            if len(results) >= k:
                break

        return results

    def similarity_search(self, query: str, k: int = TOP_K_RETRIEVAL, category_filter: Optional[str] = None) -> List[Document]:
        """Convenience wrapper returning just Document chunks."""
        results = self.similarity_search_with_score(query, k=k, category_filter=category_filter)
        return [doc for doc, _ in results]

# Singleton helper
_global_vector_store = None

def get_vector_store() -> CivicVectorStore:
    global _global_vector_store
    if _global_vector_store is None:
        _global_vector_store = CivicVectorStore()
        _global_vector_store.load()
    return _global_vector_store
