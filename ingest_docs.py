import os
from config import Config
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
)
from sentence_transformers import SentenceTransformer
import ollama
from uuid import uuid4


# ── Embedding helper ───────────────────────────────
def get_embedding(text: str, client, use_ollama: bool) -> list:
    if use_ollama:
        response = client.embed(model=Config.OLLAMA_EMBEDDING_MODEL, input=text)
        return response["embeddings"][0]
    else:
        return client.encode(text).tolist()


def ensure_collection(qdrant_client: QdrantClient, collection_name: str):
    """Create the Qdrant collection if it does not exist."""
    collections = qdrant_client.get_collections().collections
    existing = [c.name for c in collections]
    if collection_name not in existing:
        dim = 384  # both all-minilm and all-MiniLM-L6-v2 produce 384-dim vectors
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"Qdrant collection '{collection_name}' created successfully.")


def ingest_file(file_path, qdrant_client, collection_name, embed_client, use_ollama):
    filename = os.path.basename(file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Simple chunking (500 chars)
    chunks = [content[i : i + 500] for i in range(0, len(content), 400)]

    points = []
    for chunk in chunks:
        embedding = get_embedding(chunk, embed_client, use_ollama)
        point = PointStruct(
            id=str(uuid4()),
            vector=embedding,
            payload={
                "title": filename,
                "content": chunk,
            },
        )
        points.append(point)

    # Upsert all chunks in one batch
    qdrant_client.upsert(
        collection_name=collection_name,
        points=points,
    )
    print(f"Upserted {len(points)} chunks for '{filename}'")


# Run for all files in a folder
if __name__ == "__main__":
    # ── Initialization ─────────────────────────────────
    qdrant = QdrantClient(
        url=Config.QDRANT_URL,
        api_key=Config.QDRANT_API_KEY,
    )
    collection_name = Config.QDRANT_COLLECTION_NAME
    ensure_collection(qdrant, collection_name)

    use_ollama = Config.is_ollama()

    if use_ollama:
        embed_client = ollama.Client(host=Config.OLLAMA_BASE_URL)
    else:
        embed_client = SentenceTransformer(Config.HF_EMBEDDING_MODEL)

    provider = "Ollama" if use_ollama else "HuggingFace (SentenceTransformer)"
    print(
        f"Using embedding provider: {provider}"
        f" ({Config.OLLAMA_EMBEDDING_MODEL if use_ollama else Config.HF_EMBEDDING_MODEL})"
    )

    docs_dir = "./documents"
    if not os.path.isdir(docs_dir):
        print(
            f"Directory '{docs_dir}' does not exist. "
            f"Create it and place documents there."
        )
    else:
        for filename in os.listdir(docs_dir):
            ingest_file(
                os.path.join(docs_dir, filename),
                qdrant,
                collection_name,
                embed_client,
                use_ollama,
            )
            print(f"Processed {filename}")