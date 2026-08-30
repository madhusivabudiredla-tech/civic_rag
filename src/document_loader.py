import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Ensure project root is in sys.path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import POLICIES_DIR, CHUNK_SIZE, CHUNK_OVERLAP

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        # Fallback text splitter if langchain is still importing
        class RecursiveCharacterTextSplitter:
            def __init__(self, chunk_size=1000, chunk_overlap=200, separators=None):
                self.chunk_size = chunk_size
                self.chunk_overlap = chunk_overlap
            
            def split_text(self, text: str) -> List[str]:
                chunks = []
                start = 0
                while start < len(text):
                    end = start + self.chunk_size
                    chunks.append(text[start:end])
                    start = end - self.chunk_overlap
                    if start >= len(text) - self.chunk_overlap:
                        break
                return chunks

class Document:
    def __init__(self, page_content: str, metadata: Dict[str, Any] = None):
        self.page_content = page_content
        self.metadata = metadata or {}

    def __repr__(self):
        return f"Document(page_content='{self.page_content[:50]}...', metadata={self.metadata})"

def load_pdf_file(filepath: Path) -> str:
    """Extracts raw text from a PDF file using pypdf or PyPDF2."""
    text = ""
    try:
        import pypdf
        reader = pypdf.PdfReader(str(filepath))
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    except Exception as e:
        print(f"pypdf extraction error for {filepath}: {e}")
    return text

def load_txt_file(filepath: Path) -> str:
    """Reads raw text from a .txt file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def parse_header_metadata(text: str, filename: str) -> Dict[str, str]:
    """Extracts header metadata (Title, Ministry, Category) from document content."""
    metadata = {
        "scheme_name": filename.replace(".pdf", "").replace(".txt", "").replace("_", " ").title(),
        "ministry": "Government of India",
        "category": "Public Welfare",
        "source": filename
    }
    
    lines = text.split("\n")
    for line in lines[:10]:
        line_clean = line.strip()
        if line_clean.startswith("TITLE:"):
            metadata["scheme_name"] = line_clean.replace("TITLE:", "").strip()
        elif line_clean.startswith("MINISTRY:"):
            metadata["ministry"] = line_clean.replace("MINISTRY:", "").strip()
        elif line_clean.startswith("CATEGORY:"):
            metadata["category"] = line_clean.replace("CATEGORY:", "").strip()
            
    return metadata

def load_and_chunk_documents(policies_dir: Path = POLICIES_DIR) -> List[Document]:
    """
    Loads all policy PDFs and text documents from the policies directory,
    extracts metadata, and splits them into semantically rich chunks.
    """
    if not policies_dir.exists():
        policies_dir.mkdir(parents=True, exist_ok=True)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks: List[Document] = []
    
    # Check for PDF files first, then fallback to TXT files
    pdf_files = list(policies_dir.glob("*.pdf"))
    txt_files = list(policies_dir.glob("*.txt"))

    # Track schemes to avoid duplicate indexing if both PDF and TXT exist
    processed_schemes = set()

    for pdf_path in pdf_files:
        scheme_id = pdf_path.stem
        raw_text = load_pdf_file(pdf_path)
        
        # If PDF was empty or unreadable, check if corresponding TXT exists
        if not raw_text.strip():
            matching_txt = policies_dir / f"{scheme_id}.txt"
            if matching_txt.exists():
                raw_text = load_txt_file(matching_txt)

        if raw_text.strip():
            meta = parse_header_metadata(raw_text, pdf_path.name)
            splits = text_splitter.split_text(raw_text)
            for idx, split_text in enumerate(splits):
                chunk_meta = {
                    **meta,
                    "chunk_id": f"{scheme_id}_{idx}",
                    "chunk_index": idx,
                    "total_chunks": len(splits)
                }
                all_chunks.append(Document(page_content=split_text.strip(), metadata=chunk_meta))
            processed_schemes.add(scheme_id)

    # Process remaining txt files if any scheme was not covered
    for txt_path in txt_files:
        scheme_id = txt_path.stem
        if scheme_id not in processed_schemes:
            raw_text = load_txt_file(txt_path)
            if raw_text.strip():
                meta = parse_header_metadata(raw_text, txt_path.name)
                splits = text_splitter.split_text(raw_text)
                for idx, split_text in enumerate(splits):
                    chunk_meta = {
                        **meta,
                        "chunk_id": f"{scheme_id}_{idx}",
                        "chunk_index": idx,
                        "total_chunks": len(splits)
                    }
                    all_chunks.append(Document(page_content=split_text.strip(), metadata=chunk_meta))
                processed_schemes.add(scheme_id)

    return all_chunks

if __name__ == "__main__":
    docs = load_and_chunk_documents()
    print(f"Loaded and chunked {len(docs)} document chunks across schemes.")
    if docs:
        print(f"Sample chunk metadata: {docs[0].metadata}")
        print(f"Sample chunk snippet: {docs[0].page_content[:200]}...")
