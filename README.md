# SHL RAG System - Setup and Usage Guide

## Overview
This RAG (Retrieval-Augmented Generation) system allows you to query your SHL assessment documents using natural language.

## Files Created
- `rag_system.py` - Core RAG system implementation
- `query_interface.py` - Interactive command-line interface
- `streamlit_app.py` - Beautiful web interface (Recommended!)
- `requirements.txt` - Python dependencies
- `README.md` - This file

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API Keys (Optional)

Create a `.env` file in the project root (D:\shl_rag\.env):
```bash
# Copy the example file
copy .env.example .env  # Windows
cp .env.example .env    # Linux/Mac
```

Then edit `.env` and add your API keys:
```
GOOGLE_API_KEY=your_actual_google_api_key_here
OPENAI_API_KEY=your_actual_openai_api_key_here
```

**Get API Keys:**
- Google Gemini: https://aistudio.google.com/apikey
- OpenAI: https://platform.openai.com/api-keys

**Note:** You only need to add the API key for the service you plan to use. For local Ollama, no API key is needed.

### 3. Run the System

#### ⭐ Option A: Streamlit Web Interface (RECOMMENDED!)
```bash
streamlit run streamlit_app.py
```
This will open a beautiful web interface in your browser at http://localhost:8501

**Features:**
- Clean, intuitive UI
- Real-time query results
- Easy LLM configuration
- Source highlighting
- Example queries
- No command-line knowledge needed!

#### Option B: Command-Line Interface

**Simple Search (No LLM):**
```bash
python query_interface.py
```
Choose "n" when asked about using an LLM.

**With Google Gemini:**
```bash
python query_interface.py
```
Choose "y" and option 2. API key loads automatically from `.env`.

**With OpenAI:**
```bash
python query_interface.py
```
Choose "y" and option 1. API key loads automatically from `.env`.

**With Ollama (Local):**
1. Install Ollama: https://ollama.ai
2. Pull model: `ollama pull llama2`
3. Run: `python query_interface.py`
4. Choose "y" and option 3

### 4. Quick Test
```bash
python rag_system.py
```
This runs a quick test with example queries.

## How It Works

### 1. Document Processing
- Loads all `*_extracted.json` files
- Extracts text from each page
- Preserves metadata (folder, filename, page numbers)

### 2. Text Chunking
- Splits documents into manageable chunks (default: 1000 characters)
- Maintains overlap between chunks (default: 200 characters)
- Preserves context across chunk boundaries

### 3. Embedding & Vector Storage
- Uses `sentence-transformers/all-MiniLM-L6-v2` for embeddings
- Stores vectors in ChromaDB (local database)
- Enables fast similarity search

### 4. Retrieval
- Converts your query to a vector
- Finds most similar document chunks
- Returns top-k relevant results (default: 5)

### 5. Generation (Optional)
- Sends query + relevant chunks to LLM
- LLM generates answer based on context
- Returns answer with source citations

## Example Queries

```
> What is the Accounts Receivable Simulation about?
> What job roles are relevant for the ADO.NET assessment?
> How long does the Accounts Payable test take?
> What competencies are measured in the Global Skills Development Report?
> Tell me about all the .NET assessments available
```

## Advanced Usage

### Programmatic Usage

```python
from rag_system import SHLRAGSystem

# Initialize
rag = SHLRAGSystem()

# Load or create vector store
rag.load_existing_vectorstore()  # Or create new with load_json_files()

# Simple search (no LLM)
results = rag.simple_search("your query", top_k=5)

# With LLM
rag.setup_qa_chain(llm_type="openai", model_name="gpt-4")
result = rag.query("your question")
print(result['answer'])
```

### Customize Parameters

```python
rag = SHLRAGSystem(
    data_dir=".",
    persist_directory="./my_custom_db",
    embedding_model="sentence-transformers/all-mpnet-base-v2",  # Better but slower
    chunk_size=500,  # Smaller chunks
    chunk_overlap=100
)
```

## Troubleshooting

### "No documents found"
- Make sure you've run `process_pdfs.py` first
- Check that `*_extracted.json` files exist in subfolders

### ChromaDB errors
- Delete the `chroma_db` folder and rebuild: `rm -rf chroma_db`

### LLM not working
- **OpenAI**: Check your API key and billing
- **Ollama**: Make sure Ollama is running (`ollama serve`)

### Slow performance
- First run is slow (creating embeddings)
- Subsequent runs are fast (loads from disk)
- Use GPU if available (change `device='cpu'` to `device='cuda'`)

## Architecture

```
JSON Files → Document Loader → Text Splitter → Embeddings → Vector Store
                                                                  ↓
User Query → Query Embedding → Similarity Search → Top-K Results
                                                         ↓
                                                    [Optional LLM]
                                                         ↓
                                                    Final Answer
```

## Cost Considerations

- **Embeddings**: Free (local model)
- **Vector DB**: Free (local ChromaDB)
- **OpenAI API**: ~$0.001 per query (gpt-3.5-turbo)
- **Ollama**: Free but requires good hardware (8GB+ RAM recommended)

## Next Steps

1. **Improve Embeddings**: Try better models like `all-mpnet-base-v2`
2. **Add Metadata Filtering**: Filter by folder, date, or assessment type
3. **Web Interface**: Create a Flask/Streamlit UI
4. **Hybrid Search**: Combine vector search with keyword search
5. **Fine-tuning**: Fine-tune embeddings on your specific documents

## Support

For issues or questions:
- Check the code comments in `rag_system.py`
- Review LangChain documentation: https://python.langchain.com
- ChromaDB docs: https://docs.trychroma.com
