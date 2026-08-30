import sys
import time
from pathlib import Path

# Fix Windows console UTF-8 encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import POLICIES_DIR, VECTOR_INDEX_DIR
from src.data_generator import generate_policy_files
from src.document_loader import load_and_chunk_documents
from src.vector_store import CivicVectorStore
from src.embeddings import get_embedding_function

def run_ingestion():
    print("=" * 65)
    print("[*] CIVIC-CONNECT: DATA INGESTION & INDEXING PIPELINE")
    print("=" * 65)

    start_time = time.time()

    # Step 1: Generate / Ensure Policy Documents
    print("\n[Step 1/3] Generating & Verifying Government Policy Documents...")
    created_files = generate_policy_files()
    print(f"[OK] Created/Verified {len(created_files)} policy documents in {POLICIES_DIR}")

    # Step 2: Document Parsing and Semantic Chunking
    print("\n[Step 2/3] Parsing PDFs and Splitting into Semantic Chunks...")
    chunks = load_and_chunk_documents(POLICIES_DIR)
    print(f"[OK] Generated {len(chunks)} contextual chunks with detailed policy metadata.")

    # Step 3: Embeddings Computation and FAISS Vector Store Indexing
    print("\n[Step 3/3] Computing Local CPU Embeddings & Building FAISS Vector Index...")
    embedding_fn = get_embedding_function()
    vector_store = CivicVectorStore(index_dir=VECTOR_INDEX_DIR, embedding_fn=embedding_fn)
    success = vector_store.build_from_documents(chunks)

    elapsed = round(time.time() - start_time, 2)
    if success:
        print("\n" + "=" * 65)
        print(f"[SUCCESS] INGESTION COMPLETE! Indexed {len(chunks)} chunks in {elapsed}s.")
        print(f"[INFO] Vector Index persisted to: {VECTOR_INDEX_DIR}")
        print("=" * 65)
    else:
        print("\n[ERROR] Ingestion encountered an issue during vector storage.")

if __name__ == "__main__":
    run_ingestion()
