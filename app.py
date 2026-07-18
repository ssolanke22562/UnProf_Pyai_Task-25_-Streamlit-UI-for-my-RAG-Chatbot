import os
import shutil
import streamlit as st
from config import UPLOAD_DIR
from pdf_processor import process_pdf
from vector_store import (
    add_documents_to_store,
    query_vector_store,
    clear_vector_store,
    get_unique_sources,
)
from llm import generate_answer

# --- PAGE SETUP ---
st.set_page_config(
    page_title="RAG Chatbot Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- PREMIUM STYLING ---
st.markdown(
    """
    <style>
        /* Modern font & background styling */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Outfit', sans-serif;
            background-color: #0b0d13;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #07090e !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }

        /* Main Header Card */
        .header-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.5) 0%, rgba(15, 23, 42, 0.8) 100%);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 24px 32px;
            margin-bottom: 24px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            backdrop-filter: blur(8px);
        }

        .header-title {
            font-size: 2.4rem;
            font-weight: 700;
            background: linear-gradient(90deg, #6366f1 0%, #22d3ee 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 8px 0;
        }

        .header-subtitle {
            font-size: 1rem;
            color: #94a3b8;
            margin: 0;
        }

        /* Document file badge styling in sidebar */
        .doc-badge {
            background: rgba(99, 102, 241, 0.1);
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 8px;
            font-size: 0.85rem;
            color: #cbd5e1;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Sources formatting in Chat */
        .source-container {
            background: rgba(15, 23, 42, 0.4);
            border-left: 3px solid #6366f1;
            padding: 10px 16px;
            margin-top: 10px;
            border-radius: 0 8px 8px 0;
            font-size: 0.85rem;
        }

        /* Custom buttons styling */
        div.stButton > button {
            background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
            color: #ffffff;
            border: none;
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            transition: all 0.2s ease-in-out;
        }

        div.stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
            color: #ffffff;
        }

        /* Clear DB button red tint */
        div.stButton > button.clear-db-btn {
            background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%) !important;
        }
        div.stButton > button.clear-db-btn:hover {
            box-shadow: 0 4px 12px rgba(220, 38, 38, 0.4) !important;
            background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- HELPERS ---
def reset_system():
    """Reset vector database, uploaded files, and chat history."""
    clear_vector_store()
    if os.path.exists(UPLOAD_DIR):
        try:
            shutil.rmtree(UPLOAD_DIR)
        except Exception:
            pass
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your RAG Chatbot assistant. Upload some PDF documents in the sidebar, and I'll answer your questions based on them.",
        }
    ]
    st.session_state.uploaded_filenames = []
    st.success("System reset completed successfully!")
    st.rerun()

# --- STATE INITIALIZATION ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! I am your RAG Chatbot assistant. Upload some PDF documents in the sidebar, and I'll answer your questions based on them.",
        }
    ]

# Synced list of unique sources currently in DB
indexed_sources = get_unique_sources()
if "uploaded_filenames" not in st.session_state:
    st.session_state.uploaded_filenames = indexed_sources

# --- SIDEBAR (UPLOAD & CONTROLS) ---
with st.sidebar:
    st.markdown("### 📚 Document Library")
    st.markdown("Upload documents to index them into the local Chroma vector store.")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
    )

    if uploaded_files:
        new_files_added = False
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.uploaded_filenames:
                with st.spinner(f"Processing and indexing {uploaded_file.name}..."):
                    file_bytes = uploaded_file.getvalue()
                    try:
                        chunks = process_pdf(file_bytes, uploaded_file.name)
                        if chunks:
                            add_documents_to_store(chunks)
                            st.session_state.uploaded_filenames.append(uploaded_file.name)
                            st.toast(f"Successfully indexed {uploaded_file.name}!", icon="✅")
                            new_files_added = True
                        else:
                            st.error(f"Could not extract text from {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {str(e)}")
        
        if new_files_added:
            # Refresh list of indexed sources
            indexed_sources = get_unique_sources()
            st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Database Status")
    
    # Check total indexed chunks
    try:
        from vector_store import get_vector_store
        total_chunks = get_vector_store()._collection.count()
    except Exception:
        total_chunks = 0

    st.metric(label="Total Document Chunks", value=total_chunks)

    if st.session_state.uploaded_filenames:
        st.markdown("**Indexed Documents:**")
        for f in st.session_state.uploaded_filenames:
            st.markdown(
                f'<div class="doc-badge">📄 {f}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No documents uploaded yet.")

    st.markdown("---")
    st.markdown("### ⚙️ System Actions")
    st.markdown("Reset the chat memory and delete the document index.")
    
    # Custom class for styling clear button via CSS inject
    if st.button("Reset System", help="Delete vector database, files, and chat history"):
        reset_system()

# --- MAIN CHAT INTERFACE ---
# Header Container
st.markdown(
    """
    <div class="header-card">
        <h1 class="header-title">🤖 Premium RAG Chatbot Assistant</h1>
        <p class="header-subtitle">Interact with your local documents using HuggingFace LLM & Embeddings</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Display Chat History
for message in st.session_state.messages:
    avatar = "🤖" if message["role"] == "assistant" else "👤"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("🔍 View Sources Used"):
                sources_html = "".join([f"<li>{src}</li>" for src in message["sources"]])
                st.markdown(
                    f'<div class="source-container"><p style="margin: 0 0 6px 0; font-weight: 600;">Retrieved Context Sources:</p><ul style="margin: 0; padding-left: 20px;">{sources_html}</ul></div>',
                    unsafe_allow_html=True,
                )

# Accept Chat Input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Display user message in chat
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)
    
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Generate Response
    with st.chat_message("assistant", avatar="🤖"):
        message_placeholder = st.empty()
        
        with st.spinner("Retrieving relevant context and generating answer..."):
            # 1. Search vector database
            docs, count = query_vector_store(prompt, k=4)
            
            response_sources = []
            if count == 0:
                response_content = (
                    "It seems there are no documents uploaded yet. "
                    "Please upload a PDF document in the sidebar so I can help answer your questions!"
                )
            elif not docs:
                response_content = "I search the database but couldn't find any relevant context matching your query."
            else:
                # Format sources list
                for doc in docs:
                    src = doc.metadata.get("source", "Unknown")
                    src_filename = os.path.basename(src)
                    page = doc.metadata.get("page")
                    label = f"{src_filename} (page {page + 1})" if page is not None else src_filename
                    if label not in response_sources:
                        response_sources.append(label)
                
                # Assemble context and generate LLM answer
                context = "\n\n".join(d.page_content for d in docs)
                response_content = generate_answer(prompt, context)
            
            message_placeholder.markdown(response_content)
            
            if response_sources:
                with st.expander("🔍 View Sources Used"):
                    sources_html = "".join([f"<li>{src}</li>" for src in response_sources])
                    st.markdown(
                        f'<div class="source-container"><p style="margin: 0 0 6px 0; font-weight: 600;">Retrieved Context Sources:</p><ul style="margin: 0; padding-left: 20px;">{sources_html}</ul></div>',
                        unsafe_allow_html=True,
                    )
        
    # Append assistant response to history
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response_content,
            "sources": response_sources,
        }
    )
    # Refresh to lock changes into state and update chat logs
    st.rerun()
