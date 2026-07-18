import os

# Paths relative to the app root (Task 25 workspace directory)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
CHROMA_DB_DIR = os.path.join(BASE_DIR, "chroma_db")

# Ensure directories exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

# Embedding model - used for creating vector embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# LLM settings
LLM_MODEL = "google/flan-t5-small"
LLM_TASK = "text2text-generation"

# Chunk settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Collection name
COLLECTION_NAME = "rag_documents"
