"""Central configuration. Change values here to experiment."""
from pathlib import Path

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"          # put your PDFs / .txt / .md files here
DB_DIR = BASE_DIR / "chroma_db"       # persisted vector store
COLLECTION_NAME = "docs"

# Chunking
CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150     # characters shared between neighbouring chunks

# Embeddings
EMBED_MODEL = "all-MiniLM-L6-v2"

# Retrieval
TOP_K = 4

# Generation (Ollama must be running: `ollama pull llama3.2:3b`)
LLM_MODEL = "llama3.2:3b"   # or "mistral:7b"
TEMPERATURE = 0.1