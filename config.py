import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

PDF_PATH = ROOT / os.getenv(
    "PDF_PATH", "data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf"
)
INDEX_PATH = ROOT / "storage" / "gale_index.zip"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
