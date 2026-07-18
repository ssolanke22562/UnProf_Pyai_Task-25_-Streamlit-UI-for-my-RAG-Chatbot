import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config import UPLOAD_DIR, CHUNK_SIZE, CHUNK_OVERLAP


def _save_pdf(content: bytes, filename: str) -> str:
    """Save uploaded PDF and return the file path."""
    path = os.path.join(UPLOAD_DIR, filename)
    with open(path, "wb") as f:
        f.write(content)
    return path


def process_pdf(file_content: bytes, filename: str) -> list[Document]:
    """Full pipeline: save PDF, load, chunk, and return Document list."""
    filepath = _save_pdf(file_content, filename)
    documents = PyPDFLoader(filepath).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk"] = i

    return chunks
