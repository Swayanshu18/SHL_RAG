"""
Interactive Query Interface for SHL RAG System
Simple command-line interface to query the RAG system.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from rag_system import SHLRAGSystem

# Load environment variables from .env file
load_dotenv()


def print_header():
    """Print the application header."""
    print("\n" + "=" * 70)
    print("  SHL Assessment RAG System - Interactive Query Interface")
    print("=" * 70)


def print_search_result(result, index):
    """Pretty print a search result."""
    print(f"\n[Result {index}]")
    print(f"Source: {result['source']}")
    print(f"Folder: {result['folder']}")
    print(f"Page: {result['page']}")
    print("-" * 70)
    print(result['content'][:500])
    if len(result['content']) > 500:
        print("...")
    print("-" * 70)


def print_qa_result(result):
    """Pretty print a QA result."""
    print("\n" + "=" * 70)
    print("ANSWER:")
    print("=" * 70)
    print(result['answer'])
    print("\n" + "=" * 70)
    print("SOURCES:")
    print("=" * 70)
    for i, source in enumerate(result['sources'], 1):
        print(f"\n{i}. {source['source']} (Page {source['page']}) - {source['folder']}")
        print(f"   {source['content']}")
    print("=" * 70)


def main():
    """Main interactive interface."""
    print_header()

    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag = SHLRAGSystem(
        data_dir=".",
        persist_directory="./chroma_db",
        chunk_size=1000,
        chunk_overlap=200
    )

    # Load or create vector store
    if Path("./chroma_db").exists() and any(Path("./chroma_db").iterdir()):
        print("Loading existing vector store...")
        rag.load_existing_vectorstore()
    else:
        print("Creating new vector store...")
        documents = rag.load_json_files()
        if not documents:
            print("Error: No documents found!")
            return
        rag.create_vectorstore(documents)

    print("\n" + "=" * 70)
    print("System ready!")
    print("=" * 70)

    # Check for LLM availability
    use_llm = False
    llm_choice = input("\nDo you want to use an LLM for answers? (y/n): ").strip().lower()

    if llm_choice == 'y':
        print("\nChoose LLM option:")
        print("1. OpenAI (requires API key)")
        print("2. Google Gemini 2.5 Flash (requires API key)")
        print("3. Ollama (requires local installation)")
        print("4. Skip LLM (just do similarity search)")

        llm_option = input("Enter choice (1-4): ").strip()

        try:
            if llm_option == "1":
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    api_key = input("Enter your OpenAI API key: ").strip()
                    os.environ["OPENAI_API_KEY"] = api_key

                model = input("Enter model name (default: gpt-3.5-turbo): ").strip() or "gpt-3.5-turbo"
                rag.setup_qa_chain(llm_type="openai", model_name=model, temperature=0, top_k=5)
                use_llm = True
                print("✓ OpenAI LLM configured")

            elif llm_option == "2":
                api_key = os.environ.get("GOOGLE_API_KEY")
                if not api_key:
                    api_key = input("Enter your Google API key: ").strip()
                    os.environ["GOOGLE_API_KEY"] = api_key

                model = input("Enter model name (default: gemini-2.0-flash-exp): ").strip() or "gemini-2.0-flash-exp"
                rag.setup_qa_chain(llm_type="gemini", model=model, temperature=0, top_k=5)
                use_llm = True
                print("✓ Google Gemini LLM configured")

            elif llm_option == "3":
                model = input("Enter Ollama model name (default: llama2): ").strip() or "llama2"
                rag.setup_qa_chain(llm_type="ollama", model=model, top_k=5)
                use_llm = True
                print("✓ Ollama LLM configured")

            else:
                print("Using similarity search only (no LLM)")

        except Exception as e:
            print(f"Error setting up LLM: {e}")
            print("Falling back to similarity search only")
            use_llm = False

    # Interactive query loop
    print("\n" + "=" * 70)
    print("You can now ask questions about the SHL assessments!")
    print("Commands:")
    print("  - Type your question to search")
    print("  - Type 'quit' or 'exit' to leave")
    print("  - Type 'help' for more commands")
    print("=" * 70)

    while True:
        try:
            query = input("\n> ").strip()

            if not query:
                continue

            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break

            if query.lower() == 'help':
                print("\nAvailable commands:")
                print("  quit/exit - Exit the program")
                print("  help - Show this help message")
                print("  search <query> - Force similarity search (no LLM)")
                print("  Just type your question for a query")
                continue

            # Handle explicit search command
            if query.lower().startswith('search '):
                query = query[7:].strip()
                use_llm_for_this_query = False
            else:
                use_llm_for_this_query = use_llm

            # Perform query
            if use_llm_for_this_query:
                print("\nQuerying with LLM...")
                result = rag.query(query)
                print_qa_result(result)
            else:
                print("\nPerforming similarity search...")
                results = rag.simple_search(query, top_k=5)
                print(f"\nFound {len(results)} relevant documents:")
                for i, result in enumerate(results, 1):
                    print_search_result(result, i)

        except KeyboardInterrupt:
            print("\n\nInterrupted. Type 'quit' to exit.")
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again.")


if __name__ == "__main__":
    main()
