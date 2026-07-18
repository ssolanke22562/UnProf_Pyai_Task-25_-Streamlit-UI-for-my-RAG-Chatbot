# 🤖 Streamlit RAG Chatbot UI

A premium, modern Streamlit UI for a local Retrieval-Augmented Generation (RAG) chatbot. This application allows users to upload PDF documents, parse and index them into a local vector database, and chat with a local Large Language Model to query document contents with full citation referencing.

## ✨ Features

- 💬 **Clean Chat Interface**: Polished UI styled with custom glassmorphism components and modern typography.
- 📝 **Interactive Querying**: Users can ask natural language questions, and the assistant responds using retrieved document context.
- 🤖 **Local LLM & Embeddings**: Uses `google/flan-t5-small` and `sentence-transformers/all-MiniLM-L6-v2` locally via the HuggingFace Transformers pipeline.
- 💾 **Persistent Chat History**: Maintains chat logs throughout the session using Streamlit `st.session_state`.
- 📁 **Document Uploader**: A sidebar file uploader (`st.file_uploader`) to upload, index, and list currently active documents.
- 🔍 **Source Referencing**: Highlights exactly which pages and documents were used to generate the responses.
- 🔄 **State Synchronization**: Automatically checks and syncs existing database records on startup.

---

## 🛠️ Project Structure

```text
├── app.py              # Main Streamlit UI and state controller
├── config.py           # Configuration parameters and directories
├── embeddings.py       # Local HuggingFace embeddings loader
├── llm.py              # HuggingFace pipeline runner & context fallback
├── pdf_processor.py    # PDF text extraction and character splitting
├── vector_store.py     # ChromaDB client & indexing operations
├── requirements.txt    # Application dependencies
└── .gitignore          # Ignored files (venv, chroma_db, uploads, etc.)
```

---

## 🚀 Getting Started

### 📋 Prerequisites

Make sure you have **Python 3.10+** installed on your local machine.

### ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ssolanke22562/UnProf_Pyai_Task-25_-Streamlit-UI-for-my-RAG-Chatbot.git
   cd UnProf_Pyai_Task-25_-Streamlit-UI-for-my-RAG-Chatbot
   ```

2. **Create a virtual environment (inheriting global packages for quick setup):**
   ```bash
   python -m venv venv --system-site-packages
   ```

3. **Activate the virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     venv\Scripts\Activate.ps1
     ```
   - **Windows (CMD):**
     ```cmd
     venv\Scripts\activate.bat
     ```
   - **Linux / macOS:**
     ```bash
     source venv/bin/activate
     ```

4. **Install dependency packages:**
   ```bash
   pip install -r requirements.txt
   ```

### 🖥️ Running the Application

Start the Streamlit application server:
```bash
streamlit run app.py
```

The application will start, and you can open the dashboard in your web browser at:
`http://localhost:8501`

---

## 🧠 Technical Workflow

1. **PDF Processing**: Uploaded PDF files are saved locally and parsed using `PyPDFLoader`. Text is then chunked into blocks of 500 characters with a 50-character overlap using a `RecursiveCharacterTextSplitter`.
2. **Vector Indexing**: Text chunks are embedded using the local `sentence-transformers/all-MiniLM-L6-v2` model and saved into a local `ChromaDB` collection.
3. **Context Retrieval**: User queries trigger a similarity search matching against document chunks in ChromaDB. The top 4 matching segments are retrieved.
4. **Answer Generation**: The prompt is formulated by combining the retrieved context and user query. The answer is synthesized using the local `google/flan-t5-small` model. If model loading fails, a robust keyword sentences parser extracts context answers.
