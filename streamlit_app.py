"""
Streamlit Web Interface for SHL RAG System
Beautiful, interactive web interface to query the RAG system.
"""

import os
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv
from rag_system import SHLRAGSystem

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="SHL Assessment RAG System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .answer-box {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #28a745;
    }
    .stTextInput > div > div > input {
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_rag():
    """Initialize the RAG system (cached for performance)."""
    rag = SHLRAGSystem(
        data_dir=".",
        persist_directory="./chroma_db",
        chunk_size=1000,
        chunk_overlap=200
    )

    # Load or create vector store
    if Path("./chroma_db").exists() and any(Path("./chroma_db").iterdir()):
        rag.load_existing_vectorstore()
    else:
        st.warning("Creating vector store for the first time. This may take a few minutes...")
        documents = rag.load_json_files()
        if not documents:
            st.error("No documents found! Please ensure JSON files exist.")
            return None
        rag.create_vectorstore(documents)
        st.success("Vector store created successfully!")

    return rag


def setup_llm(rag, llm_type, model_name, api_key=None):
    """Setup the LLM for the RAG system."""
    try:
        if llm_type == "gemini":
            if api_key:
                os.environ["GOOGLE_API_KEY"] = api_key
            rag.setup_qa_chain(llm_type="gemini", model=model_name, temperature=0, top_k=5)
        elif llm_type == "openai":
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            rag.setup_qa_chain(llm_type="openai", model_name=model_name, temperature=0, top_k=5)
        elif llm_type == "ollama":
            rag.setup_qa_chain(llm_type="ollama", model=model_name, top_k=5)
        return True
    except Exception as e:
        st.error(f"Error setting up LLM: {str(e)}")
        return False


def display_search_results(results):
    """Display similarity search results."""
    st.markdown("### 🔍 Search Results")

    for i, result in enumerate(results, 1):
        with st.expander(f"📄 Result {i}: {result['source']} (Page {result['page']})"):
            st.markdown(f"**Folder:** {result['folder']}")
            st.markdown(f"**Page:** {result['page']}")
            st.markdown("**Content:**")
            st.text_area(
                "Content",
                result['content'],
                height=200,
                key=f"result_{i}",
                label_visibility="collapsed"
            )


def display_qa_result(result):
    """Display QA result with answer and sources."""
    # Display answer
    st.markdown("### 💡 Answer")
    st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

    # Display sources
    st.markdown("### 📚 Sources")
    for i, source in enumerate(result['sources'], 1):
        with st.expander(f"📄 Source {i}: {source['source']} (Page {source['page']})"):
            st.markdown(f"**Folder:** {source['folder']}")
            st.markdown(f"**Page:** {source['page']}")
            st.markdown("**Content Preview:**")
            st.text(source['content'])


def main():
    """Main Streamlit application."""

    # Header
    st.markdown('<div class="main-header">📚 SHL Assessment RAG System</div>', unsafe_allow_html=True)

    # Initialize RAG system
    with st.spinner("Initializing RAG system..."):
        rag = initialize_rag()

    if rag is None:
        st.stop()

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Mode selection
        use_llm = st.checkbox("Use LLM for answers", value=True, help="Enable AI-powered answers")

        if use_llm:
            st.subheader("LLM Settings")

            # LLM type selection
            llm_type = st.selectbox(
                "Select LLM Provider",
                ["gemini", "openai", "ollama"],
                format_func=lambda x: {
                    "gemini": "🤖 Google Gemini (Recommended)",
                    "openai": "🧠 OpenAI",
                    "ollama": "💻 Ollama (Local)"
                }[x]
            )

            # Model selection based on LLM type
            if llm_type == "gemini":
                model_name = st.text_input("Model Name", value="gemini-2.0-flash-exp")
                api_key_from_env = os.getenv("GOOGLE_API_KEY")
                if api_key_from_env:
                    st.success("✓ API key loaded from .env")
                    api_key = api_key_from_env
                else:
                    api_key = st.text_input("Google API Key", type="password", help="Get from https://aistudio.google.com/apikey")

                st.info("⚡ Free tier: ~15 requests/minute. Wait if you hit rate limits.")

            elif llm_type == "openai":
                model_name = st.text_input("Model Name", value="gpt-3.5-turbo")
                api_key_from_env = os.getenv("OPENAI_API_KEY")
                if api_key_from_env:
                    st.success("✓ API key loaded from .env")
                    api_key = api_key_from_env
                else:
                    api_key = st.text_input("OpenAI API Key", type="password", help="Get from https://platform.openai.com/api-keys")

            else:  # ollama
                model_name = st.text_input("Model Name", value="llama2")
                api_key = None
                st.info("Make sure Ollama is running locally")

            # Setup LLM button
            if st.button("🔧 Setup LLM", use_container_width=True, type="primary"):
                with st.spinner("Setting up LLM..."):
                    if setup_llm(rag, llm_type, model_name, api_key):
                        st.session_state['llm_configured'] = True
                        st.session_state['llm_type'] = llm_type
                        st.success("✅ LLM configured successfully! You can now ask questions.")
                        st.balloons()
                    else:
                        st.session_state['llm_configured'] = False

            # Show status
            if st.session_state.get('llm_configured', False):
                st.success(f"✅ {llm_type.upper()} is ready!")
            else:
                st.warning("⚠️ Click 'Setup LLM' to enable AI answers")
        else:
            st.info("Using similarity search only (no LLM)")
            st.session_state['llm_configured'] = False

        # Search settings
        st.subheader("Search Settings")
        top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)

        st.markdown("---")
        st.markdown("### 📖 Example Queries")
        st.markdown("""
        - What is the Accounts Receivable Simulation about?
        - What job roles are relevant for ADO.NET?
        - Tell me about .NET assessments
        - What competencies are measured?
        """)

    # Main content area
    st.markdown("### 💬 Ask a Question")

    # Query input
    query = st.text_input(
        "Enter your question:",
        placeholder="e.g., What is the Accounts Receivable Simulation about?",
        label_visibility="collapsed"
    )

    # Search button
    col1, col2, col3 = st.columns([1, 1, 3])
    with col1:
        search_button = st.button("🔍 Search", use_container_width=True, type="primary")
    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)

    if clear_button:
        st.rerun()

    # Process query
    if search_button and query:
        # Check if LLM is required but not configured
        if use_llm and not st.session_state.get('llm_configured', False):
            st.error("⚠️ Please click 'Setup LLM' button in the sidebar first!")
            st.info("💡 Or uncheck 'Use LLM for answers' to use similarity search only.")
        else:
            with st.spinner("Processing your query..." if use_llm else "Searching documents..."):
                try:
                    if use_llm and st.session_state.get('llm_configured', False):
                        # QA with LLM
                        result = rag.query(query)
                        display_qa_result(result)
                    else:
                        # Simple similarity search
                        st.info("📝 Note: Showing raw document matches. Enable LLM for formatted answers.")
                        results = rag.simple_search(query, top_k=top_k)
                        if results:
                            display_search_results(results)
                        else:
                            st.warning("No results found. Try a different query.")

                except Exception as e:
                    error_msg = str(e)
                    if "429" in error_msg or "ResourceExhausted" in error_msg:
                        st.error("⚠️ **Rate Limit Exceeded**")
                        st.warning("""
                        Google Gemini's free tier has been exceeded. Please try one of these options:

                        1. **Wait a few minutes** and try again
                        2. **Use similarity search** (uncheck "Use LLM for answers")
                        3. **Switch to OpenAI** (if you have an API key)
                        4. **Use Ollama locally** (free, no rate limits)

                        The free tier typically resets after a short wait period.
                        """)
                    else:
                        st.error(f"Error processing query: {error_msg}")
                        with st.expander("Show full error details"):
                            st.exception(e)

    elif search_button and not query:
        st.warning("Please enter a question first!")

    # Footer
    st.markdown("---")
    st.markdown(
        '<div style="text-align: center; color: #666;">Built with Streamlit • Powered by LangChain & ChromaDB</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
