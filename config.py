import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── Provider selection ────────────────────────────
    # Set LLM_PROVIDER in .env to "ollama" or "groq"
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    # ── PostgreSQL / pgvector (deprecated - kept for reference) ──
    # POSTGRES_USER     = os.getenv("POSTGRES_USER")
    # POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD")
    # POSTGRES_HOST     = os.getenv("POSTGRES_HOST")
    # POSTGRES_PORT     = os.getenv("POSTGRES_PORT")
    # POSTGRES_DB       = os.getenv("POSTGRES_DB")

    # ── Qdrant VectorDB (Cloud) ───────────────────────
    QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
    QDRANT_COLLECTION_NAME = "Spring-MicroServices-InAction"

    # ── MCP Server ────────────────────────────────────
    MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8000")

    # ── Ollama settings ───────────────────────────────
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "all-minilm")
    OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")

    # ── GROQ settings ─────────────────────────────────
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    # ── HuggingFace / SentenceTransformer embeddings ──
    HF_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    # ── Convenience aliases (picked up by the engine) ─
    @classmethod
    def is_ollama(cls) -> bool:
        return cls.LLM_PROVIDER == "ollama"

    @classmethod
    def is_groq(cls) -> bool:
        return cls.LLM_PROVIDER == "groq"