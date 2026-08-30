import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Base Directories and path resolution
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Load environment variables from .env if present
load_dotenv()

DATA_DIR = BASE_DIR / "data"
POLICIES_DIR = DATA_DIR / "policies"
VECTOR_INDEX_DIR = BASE_DIR / "vector_index"
EVAL_DATA_PATH = DATA_DIR / "eval_dataset.json"

# Ensure essential directories exist
POLICIES_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_INDEX_DIR.mkdir(parents=True, exist_ok=True)

# API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# LLM Models
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL_NAME", "gemini-3.6-flash")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL_NAME", "openai/gpt-oss-120b")
GROQ_SECONDARY_MODEL = "qwen/qwen3.8-27b"

AVAILABLE_MODELS = {
    "Gemini Flash": {
        "display_name": "Gemini Flash",
        "provider": "google",
        "model_id": "gemini-3.6-flash",
        "description": "Google Gemini 3.6 Flash (Default, Fast Grounding & Multilingual)"
    },
    "Pro Extended": {
        "display_name": "Pro Extended",
        "provider": "google",
        "model_id": "gemini-3.6-flash",
        "description": "Google Gemini Core with deep multilingual grounding"
    },
    "Groq GPT-OSS": {
        "display_name": "Groq GPT-OSS",
        "provider": "groq",
        "model_id": "openai/gpt-oss-120b",
        "description": "OpenAI GPT-OSS 120B via Groq LPU engine"
    },
    "Groq Qwen": {
        "display_name": "Groq Qwen",
        "provider": "groq",
        "model_id": "qwen/qwen3.8-27b",
        "description": "Qwen 3.8 27B Multilingual via Groq"
    },
    "Offline Local": {
        "display_name": "Offline Local",
        "provider": "offline",
        "model_id": "offline-grounded",
        "description": "Local Grounded Engine ($0.00 Cost Zero API)"
    }
}


# Embeddings & Vector Store
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
FAISS_INDEX_NAME = "civic_faiss_index"

# Chunking & Retrieval Parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_RETRIEVAL = 4
SIMILARITY_THRESHOLD = 0.25

# Supported Languages
SUPPORTED_LANGUAGES = {
    "en": {"name": "English", "native": "English", "code": "en"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "code": "hi"},
    "te": {"name": "Telugu", "native": "తెలుగు", "code": "te"},
    "ta": {"name": "Tamil", "native": "தமிழ்", "code": "ta"},
    "bn": {"name": "Bengali", "native": "বাংলা", "code": "bn"},
    "mr": {"name": "Marathi", "native": "मराठी", "code": "mr"},
    "gu": {"name": "Gujarati", "native": "ગુજરાતી", "code": "gu"},
    "kn": {"name": "Kannada", "native": "ಕನ್ನಡ", "code": "kn"}
}

# Scheme Categories
CATEGORIES = [
    "All Categories",
    "Agriculture & Rural Development",
    "Healthcare & Sanitation",
    "Housing & Infrastructure",
    "Women & Child Development",
    "Financial Inclusion & Micro-Loans",
    "Social Security & Pensions",
    "Education & Scholarships"
]
