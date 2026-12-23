import os
from config import Config
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)
import ollama
from groq import Groq
from sentence_transformers import SentenceTransformer
from uuid import uuid4


def before_llm(user_query):
    print("User asked:", user_query)
    if len(user_query) < 3:
        raise ValueError("Question too short")


class RAGEngine:

    def __init__(self):
        # ── Qdrant client (Cloud) ──────────────────────
        self.qdrant = QdrantClient(
            url=Config.QDRANT_URL,
            api_key=Config.QDRANT_API_KEY,
        )
        self.collection_name = Config.QDRANT_COLLECTION_NAME
        self._ensure_collection()

        # ── Embedding model ───────────────────────────
        if Config.is_ollama():
            self.ollama_client = ollama.Client(host=Config.OLLAMA_BASE_URL)
            self._embed = self._embed_ollama
        else:
            self.hf_model = SentenceTransformer(Config.HF_EMBEDDING_MODEL)
            self._embed = self._embed_hf

        # ── LLM provider ──────────────────────────────
        if Config.is_ollama():
            self.llm_client = ollama.Client(host=Config.OLLAMA_BASE_URL)
            self._generate = self._generate_ollama
        else:
            self.groq_client = Groq(api_key=Config.GROQ_API_KEY)
            self._generate = self._generate_groq

    # ── Auto-create collection if missing ────────────
    def _ensure_collection(self):
        collections = self.qdrant.get_collections().collections
        existing = [c.name for c in collections]
        if self.collection_name in existing:
            # Ensure the keyword index on "title" exists (required for filtered scroll)
            try:
                self.qdrant.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="title",
                    field_type="keyword",
                )
            except Exception:
                # Index may already exist — ignore
                pass
            return

        # Determine embedding dimension based on provider
        if Config.is_ollama():
            # all-minilm produces 384-dim embeddings
            dim = 384
        else:
            # all-MiniLM-L6-v2 produces 384-dim embeddings
            dim = 384

        self.qdrant.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        # Create a keyword index on "title" for filtered scroll queries
        self.qdrant.create_payload_index(
            collection_name=self.collection_name,
            field_name="title",
            field_type="keyword",
        )
        print(f"Qdrant collection '{self.collection_name}' created successfully.")

    # ── Embedding methods ────────────────────────────
    def _embed_ollama(self, text: str) -> list:
        response = self.ollama_client.embed(
            model=Config.OLLAMA_EMBEDDING_MODEL, input=text
        )
        return response["embeddings"][0]

    def _embed_hf(self, text: str) -> list:
        return self.hf_model.encode(text).tolist()

    # ── LLM generation methods ───────────────────────
    def _generate_ollama(self, prompt: str) -> str:
        completion = self.llm_client.chat(
            model=Config.OLLAMA_LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion["message"]["content"]

    def _generate_groq(self, prompt: str) -> str:
        completion = self.groq_client.chat.completions.create(
            model=Config.GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content

    # ── Public API ───────────────────────────────────
    def hybrid_search(self, query: str, top_k: int = 5):
        embedding = self._embed(query)
        results = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=embedding,
            limit=top_k,
            with_payload=True,
        )
        return [r.payload.get("content", "") for r in results.points]

    def generate_response(self, query: str, context: list):
        before_llm(query)
        prompt = f"Context: {' '.join(context)}\n\nQuestion: {query}"
        return self._generate(prompt)

    def summarize_document(self, filename: str):
        content = None

        # Try to find the document in Qdrant by title
        results = self.qdrant.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="title",
                        match=MatchValue(value=filename),
                    )
                ]
            ),
            limit=1,
            with_payload=True,
        )
        if results[0]:
            content = results[0][0].payload.get("content", "")

        if not content:
            file_path = os.path.join("./documents", filename)
            if os.path.isfile(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()

        if not content:
            return {"error": f"Document '{filename}' not found"}

        prompt = f"Summarize the following document:\n\n{content[:8000]}"
        return self._generate(prompt)

    def list_documents(self):
        # Scroll through all points to collect unique titles
        all_titles = set()
        offset = None
        while True:
            results, offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            for point in results:
                title = point.payload.get("title")
                if title:
                    all_titles.add(title)
            if offset is None:
                break

        docs = sorted(all_titles)
        if not docs:
            docs_dir = "./documents"
            if os.path.isdir(docs_dir):
                docs = [
                    f
                    for f in os.listdir(docs_dir)
                    if os.path.isfile(os.path.join(docs_dir, f))
                ]
        return docs