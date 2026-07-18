from langchain_chroma import Chroma
from functools import lru_cache
import os
from config import CHROMA_DB_DIR, COLLECTION_NAME
from embeddings import get_embedding_function


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """Get or create the ChromaDB vector store (cached, singleton)."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        persist_directory=CHROMA_DB_DIR,
    )


def add_documents_to_store(documents: list) -> int:
    """Add documents to the vector store and return the count."""
    get_vector_store().add_documents(documents)
    return len(documents)


def query_vector_store(query: str, k: int = 4) -> tuple[list, int]:
    """Retrieve relevant documents and count in a single call."""
    vs = get_vector_store()
    try:
        count = vs._collection.count()
    except Exception:
        # If collection does not exist yet (e.g. after deletion)
        count = 0

    if count == 0:
        return [], 0

    results = vs.similarity_search(query, k=k)
    return results, count


def clear_vector_store():
    """Clear all documents from the vector store."""
    vs = get_vector_store()
    try:
        vs.delete_collection()
    except Exception:
        pass
    get_vector_store.cache_clear()


def get_unique_sources() -> list[str]:
    """Get list of unique source filenames from the vector store."""
    vs = get_vector_store()
    try:
        result = vs.get()
        if result and 'metadatas' in result:
            sources = {os.path.basename(m['source']) for m in result['metadatas'] if m and 'source' in m}
            return sorted(list(sources))
    except Exception:
        pass
    return []
