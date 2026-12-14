"""Centralized configuration for the AeroVantage X9 Technical Manual Assistant."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DB_DIR = Path(os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "chroma_db"))).resolve()
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "aerovantage_x9_manual")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")

CHUNK_SIZE = 900
CHUNK_OVERLAP = 200
TOP_K = 5


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key or raise an explicit setup error."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise EnvironmentError(
            "GEMINI_API_KEY is missing or unset. "
            "Copy .env.example to .env and set a valid GEMINI_API_KEY."
        )
    return api_key
