# AI Hybrid RAG Agent — RAG with Qdrant VectorDB & MCP Architecture

A Retrieval-Augmented Generation (RAG) system that answers questions, searches, and summarizes documents using semantic search over a **Qdrant Cloud** vector database combined with an LLM (Ollama or Groq). The application follows a **3‑tier MCP-style architecture**:

```
┌──────────────────┐      HTTP/JSON       ┌──────────────────┐      Python calls      ┌──────────────────────┐
│  Streamlit UI    │ ──────────────────▶  │  FastAPI Server  │ ────────────────────▶  │    RAGEngine         │
│  (user_interface │  POST /tools/*       │  (mcp_server.py) │    query_points()      │  (modelRag.py)       │
│   .py)           │ ◀──────────────────  │                 │ ◀────────────────────  │                      │
│                  │  JSON response       │                 │    search results      │  ┌────────────────┐  │
│  ┌────────────┐  │                      │  ┌───────────┐  │                        │  │   Qdrant Cloud  │  │
│  │ MCPClient  │  │                      │  │ 4 Tool    │  │                        │  │   Vector DB     │  │
│  │ (mcp_client│  │                      │  │ Endpoints │  │                        │  └────────────────┘  │
│  │  .py)      │  │                      │  └───────────┘  │                        │  ┌────────────────┐  │
│  └────────────┘  │                      │                 │                        │  │  LLM Provider   │  │
└──────────────────┘                      └──────────────────┘                        │  │ (Ollama / Groq) │  │
                                                                                      │  └────────────────┘  │
                                                                                      └──────────────────────┘
```

---

## 📂 File-by-File Breakdown

### 1. `config.py` — Central Configuration
Reads environment variables from `.env` and exposes them as class attributes.

| Setting | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `"ollama"` | `"ollama"` or `"groq"` |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant Cloud cluster URL |
| `QDRANT_API_KEY` | `""` | Qdrant API key |
| `QDRANT_COLLECTION_NAME` | `"Spring-MicroServices-InAction"` | Collection name in Qdrant |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server |
| `OLLAMA_EMBEDDING_MODEL` | `"all-minilm"` | Embedding model (Ollama) |
| `OLLAMA_LLM_MODEL` | `"llama3.2"` | LLM model (Ollama) |
| `GROQ_API_KEY` | `""` | Groq API key |
| `GROQ_MODEL` | `"llama-3.1-8b-instant"` | LLM model (Groq) |
| `HF_EMBEDDING_MODEL` | `"sentence-transformers/all-MiniLM-L6-v2"` | HF embedding model (384-dim) |
| `MCP_SERVER_URL` | `http://localhost:8000` | Where the FastAPI server listens |

**Helper methods:**
- `Config.is_ollama()` / `Config.is_groq()` — returns `True`/`False` based on `LLM_PROVIDER`

---

### 2. `modelRag.py` — The RAG Engine (Core Logic)

**Class: `RAGEngine`**

This is the brain of the application. It connects to **Qdrant Cloud** for vector search and to an **LLM provider** (Ollama or Groq) for text generation.

**Initialization (`__init__`):**
1. Creates a `QdrantClient` using `QDRANT_URL` + `QDRANT_API_KEY`.
2. Calls `_ensure_collection()` — checks if the Qdrant collection exists; if not, creates it with a 384‑dim vector config and a **keyword index on the `title` payload field** (required for filtered `scroll()` operations).
3. Picks the embedding method:
   - **Ollama mode:** uses `ollama.Client.embed()` with `all-minilm`.
   - **Groq/HF mode:** uses `SentenceTransformer` (`all-MiniLM-L6-v2`).
4. Picks the LLM generation method:
   - **Ollama mode:** `ollama.Client.chat()`.
   - **Groq mode:** `groq.chat.completions.create()`.

**Key Methods:**

| Method | Purpose |
|---|---|
| `hybrid_search(query, top_k=5)` | Embeds the query, searches Qdrant via `query_points()`, returns `[chunk_text, ...]` |
| `generate_response(query, context)` | Builds a prompt `"Context: ... Question: ..."`, calls the LLM, returns the answer string |
| `summarize_document(filename)` | Tries to find the document in Qdrant by `title` filter via `scroll()`, falls back to reading from `./documents/` on disk, then asks the LLM to summarise the content |
| `list_documents()` | Scrolls all points in Qdrant collecting unique `title` values; falls back to listing files in `./documents/` if empty |

**Embedding pipeline:**
```
User Query  ──▶  _embed(text)  ──▶  384‑dim vector  ──▶  Qdrant query_points()
```

**Generation pipeline:**
```
Retrieved chunks + Query  ──▶  Prompt string  ──▶  _generate(prompt)  ──▶  Answer string
```

---

### 3. `mcp_server.py` — FastAPI Tool Server

Exposes `RAGEngine` methods as HTTP endpoints. Each endpoint is a **tool** following the MCP (Model Context Protocol) pattern.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /tools/search_documents` | `{"query": "...", "top_k": 5}` | `[chunk, chunk, ...]` |
| `POST /tools/answer_question` | `{"query": "..."}` | `{"answer": "...", "sources": [...]}` |
| `POST /tools/summarize_document` | `{"filename": "..."}` | `{"answer": "..."}` or `{"error": "..."}` |
| `POST /tools/list_documents` | `{}` | `["doc1.txt", ...]` |

**Error handling:** Catches `ValueError` (e.g. query too short) and generic `Exception` returning a user‑friendly error JSON instead of a 500 crash.

Runs on `0.0.0.0:8000` by default (configurable via `MCP_PORT` env var).

---

### 4. `mcp_client.py` — HTTP Client for the Server

**Class: `MCPClient`**

A lightweight HTTP client that calls the FastAPI server.

**Method `call_tool(tool_name, arguments)`:**
1. Sends `POST {url}/tools/{tool_name}` with JSON body.
2. Handles:
   - `httpx.ConnectError` → raises `RuntimeError("Could not connect to MCP server...")`
   - HTTP 4xx/5xx → raises `RuntimeError` with status + body snippet
   - Non‑JSON `content-type` → raises `RuntimeError`
   - `JSONDecodeError` → raises `RuntimeError`
3. Returns parsed JSON dict/list on success.

---

### 5. `user_interface.py` — Streamlit Frontend

A chat‑style UI with a sidebar for skill selection.

**UI Layout:**
- **Sidebar:**
  - Document selector (lists files from `./documents/`)
  - Skill selector dropdown: `answer_question`, `search_documents`, `summarize_document`, `list_documents`
- **Main area:**
  - Chat history (stored in `st.session_state.messages`)
  - Chat input box
  - Response from the MCP server
  - Expandable "Retrieved Sources" section (when sources are returned)

**Flow per user message:**
1. Appends user message to chat history.
2. Calls `client.call_tool(skill, arguments)`.
3. Parses the response based on the skill type.
4. Appends assistant response to chat history.
5. Displays response + any source documents.

**Caching:** `RAGEngine` is instantiated once via `@st.cache_resource` to avoid re‑initialising on every rerun.

---

### 6. `ingest_docs.py` — Document Ingestion Script

Standalone script that:
1. Connects to Qdrant Cloud (same `Config` settings).
2. Creates the collection if it doesn't exist (384‑dim, COSINE distance).
3. Reads every file from `./documents/`.
4. Chunks each file into **500‑character segments** (with 100‑char overlap: stride = 400).
5. Generates an embedding for each chunk.
6. Upserts all chunks as `PointStruct` objects with payload `{title, content}`.

**Usage:** `python ingest_docs.py`

---

### 7. `databases/schema.sql` — PostgreSQL Schema (Legacy / Reference)

The project originally used PostgreSQL with the `pgvector` extension. This schema is kept for reference but is **not actively used** — all vector storage is now in Qdrant Cloud.

```
Tables:
  documents    — id, title, content, embedding(384), created_at, search_vector
  chat_history — id, question, answer, timestamp
```

---

### 8. `requirements.txt` — Python Dependencies

| Package | Purpose |
|---|---|
| `streamlit` | Frontend UI framework |
| `sentence-transformers` | Local embedding model (fallback) |
| `groq` | Groq LLM API client |
| `ollama` | Local Ollama LLM client |
| `python-dotenv` | Load `.env` file |
| `qdrant-client` | Qdrant vector database client |
| `fastapi` / `uvicorn` | MCP Tool Server |
| `httpx` | HTTP client (MCP client) |
| `mcp` | Model Context Protocol helpers |
| `pandas` / `langchain` / `torchvision` | Auxiliary / future use |

---

## 🔄 Application Dataflow (Step‑by‑Step)

```
                  ┌─────────────────────────────────────────────────────────┐
                  │                    USER INTERFACE                       │
                  │                (Streamlit / user_interface.py)           │
                  │                                                          │
                  │  1. User selects skill + types a message                 │
                  │  2. Input appended to chat history                       │
                  │  3. Calls MCPClient.call_tool(skill, args)               │
                  └───────────────┬─────────────────────────────────────────┘
                                  │  HTTP POST /tools/{skill}
                                  ▼
                  ┌─────────────────────────────────────────────────────────┐
                  │                  MCP SERVER (FastAPI)                    │
                  │                      mcp_server.py                      │
                  │                                                          │
                  │  4. Routes to endpoint function                          │
                  │  5. Calls corresponding RAGEngine method                 │
                  └───────────────┬─────────────────────────────────────────┘
                                  │  Internal Python call
                                  ▼
                  ┌─────────────────────────────────────────────────────────┐
                  │                   RAG ENGINE (modelRag.py)               │
                  │                                                          │
                  │  6. _embed(query) ──▶ 384‑dim vector                     │
                  │  7. qdrant.query_points(embedding) ──▶ top‑3 chunks      │
                  │  8. _generate("Context: ... Question: ...") ──▶ answer   │
                  │  9. Returns {"answer": "...", "sources": [...]}          │
                  └───────────────┬─────────────────────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │                           │
                    ▼                           ▼
          ┌──────────────────┐       ┌──────────────────┐
          │  Qdrant Cloud    │       │  LLM Provider     │
          │  (Vector Search) │       │  Ollama / Groq    │
          │  Returns chunks  │       │  Returns answer   │
          └──────────────────┘       └──────────────────┘

                  The response travels back through the same layers:
                  RAGEngine ▶ MCP Server ▶ MCPClient ▶ Streamlit UI
```

---

## 🚀 Setup & Running

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed locally (if using `LLM_PROVIDER=ollama`) — pull `all-minilm` and `llama3.2`
- A [Qdrant Cloud](https://cloud.qdrant.io/) cluster (free tier works)

### 1. Clone & Environment
```bash
git clone https://github.com/mukeshkumar76/RAG-with-postgreSQL-with-Streamlit-UI.git
cd RAG-with-postgreSQL-with-Streamlit-UI
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy the template below into `.env`:
```ini
LLM_PROVIDER="ollama"
QDRANT_URL="https://your-cluster.cloud.qdrant.io:6333"
QDRANT_API_KEY="your-api-key"

# If using Groq instead:
# LLM_PROVIDER="groq"
# GROQ_API_KEY="gsk_..."
```

### 3. Ingest Documents
Place text files in the `./documents/` folder, then run:
```bash
python ingest_docs.py
```
This chunks each file, embeds every chunk, and uploads them to Qdrant.

### 4. Start the MCP Server
```bash
python mcp_server.py
```
Listens on `http://0.0.0.0:8000`.

### 5. Start the Streamlit UI
In a separate terminal:
```bash
streamlit run user_interface.py
```
Opens in your browser at `http://localhost:8501`.

---

## 🧪 API Endpoints (Direct Testing)

You can test the MCP server directly with `curl` or any HTTP client:

```bash
# Search documents
curl -X POST http://localhost:8000/tools/search_documents \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Spring Boot?", "top_k": 3}'

# Answer a question
curl -X POST http://localhost:8000/tools/answer_question \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Spring Boot?"}'

# Summarize a document
curl -X POST http://localhost:8000/tools/summarize_document \
  -H "Content-Type: application/json" \
  -d '{"filename": "Spring microservices in action.txt"}'

# List available documents
curl -X POST http://localhost:8000/tools/list_documents \
  -H "Content-Type: application/json" \
  -d '{}'
```

---

## 🧠 Model & Provider Details

| Component | Ollama Mode | Groq Mode |
|---|---|---|
| Embedding model | `all-minilm` (384‑dim) | `all-MiniLM-L6-v2` (384‑dim via SentenceTransformers) |
| LLM | `llama3.2` (local) | `llama-3.1-8b-instant` (cloud API) |
| Vector DB | Qdrant Cloud | Qdrant Cloud |

Switch between providers by changing `LLM_PROVIDER` in `.env`.

---

## 🏗 Architecture Choices

- **MCP‑style separation** — The UI never talks directly to the RAG engine. All calls go through a tool server, making the engine reusable and testable independently.
- **Qdrant Cloud** — Eliminates the need to self‑host a vector database. The `query_points()` API handles both exact and approximate nearest‑neighbour search.
- **Dual provider support** — Works fully offline with Ollama or with Groq for higher‑throughput cloud inference.
- **Fallback logic** — If a document is not found in Qdrant, the engine falls back to reading the raw file from disk, ensuring robustness during development.

---

## 📁 Project Structure

```
RAG-with-postgreSQL-with-Streamlit-UI/
├── .env                          # Environment variables (git‑ignored)
├── config.py                     # Configuration class (reads .env)
├── modelRag.py                   # RAGEngine — core AI logic
├── mcp_server.py                 # FastAPI tool server
├── mcp_client.py                 # HTTP client for the server
├── user_interface.py             # Streamlit chat UI
├── ingest_docs.py                # Document ingestion script
├── requirements.txt              # Python dependencies
├── APPLICATION_FUNCTIONALITY.md  # Detailed design doc
├── README.md                     # This file
├── image.png                     # Architecture diagram
├── databases/
│   └── schema.sql                # PostgreSQL schema (legacy)
└── documents/
    └── Spring microservices in action.txt  # Sample document
```

---

## 🐞 Known Issues & Fixes

| Issue | Cause | Fix |
|---|---|---|
| `AttributeError: 'QdrantClient' object has no attribute 'search'` | `qdrant-client` ≥1.18 removed `.search()` | Use `.query_points()` instead |
| `Index required but not found for "title"` | Qdrant needs a keyword index for filtered scroll | `create_payload_index(field_name="title", field_type="keyword")` |

---