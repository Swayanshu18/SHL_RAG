"""
RAG System for SHL Assessment Documents
This system creates a Retrieval-Augmented Generation pipeline for querying PDF content.
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any
from tqdm import tqdm

# Import LangChain components
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI


class SHLRAGSystem:
    """RAG System for SHL Assessment Documents."""

    def __init__(
        self,
        data_dir: str = ".",
        persist_directory: str = "./chroma_db",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """
        Initialize the RAG system.

        Args:
            data_dir: Directory containing the extracted JSON files
            persist_directory: Directory to store the vector database
            embedding_model: Name of the sentence-transformer model to use
            chunk_size: Size of text chunks for processing
            chunk_overlap: Overlap between chunks
        """
        self.data_dir = Path(data_dir)
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        print("Initializing RAG system...")
        print(f"Loading embedding model: {embedding_model}")

        # Initialize embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={'device': 'cpu'},  # Change to 'cuda' if GPU available
            encode_kwargs={'normalize_embeddings': True}
        )

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        self.vectorstore = None
        self.qa_chain = None

    def load_json_files(self) -> List[Document]:
        """Load all JSON files and convert to LangChain documents."""
        print("\nLoading JSON files...")
        documents = []

        # Find all extracted JSON files
        json_files = list(self.data_dir.glob("**/*_extracted.json"))
        print(f"Found {len(json_files)} JSON files")

        for json_file in tqdm(json_files, desc="Processing JSON files"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                folder_name = data.get("folder_name", "Unknown")

                # Process each PDF in the JSON
                for pdf_data in data.get("pdfs", []):
                    pdf_filename = pdf_data.get("filename", "Unknown")

                    # Process each page
                    for page_data in pdf_data.get("pages", []):
                        page_num = page_data.get("page_number", 0)
                        text = page_data.get("text", "")

                        if text.strip():  # Only add if there's actual content
                            # Create metadata for better retrieval
                            metadata = {
                                "source": pdf_filename,
                                "folder": folder_name,
                                "page": page_num,
                                "total_pages": pdf_data.get("total_pages", 0),
                                "filepath": pdf_data.get("filepath", ""),
                            }

                            # Add PDF metadata if available
                            if "metadata" in pdf_data:
                                metadata.update(pdf_data["metadata"])

                            # Create document
                            doc = Document(
                                page_content=text,
                                metadata=metadata
                            )
                            documents.append(doc)

            except Exception as e:
                print(f"Error processing {json_file}: {e}")

        print(f"Loaded {len(documents)} document pages")
        return documents

    def create_vectorstore(self, documents: List[Document]):
        """Create and persist the vector store."""
        print("\nCreating vector store...")

        # Split documents into chunks
        print("Splitting documents into chunks...")
        chunks = self.text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} text chunks")

        # Create vector store
        print("Creating embeddings and storing in ChromaDB...")
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name="shl_assessments"
        )

        print(f"Vector store created and persisted to {self.persist_directory}")

    def load_existing_vectorstore(self):
        """Load an existing vector store."""
        print("\nLoading existing vector store...")
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
            collection_name="shl_assessments"
        )
        print("Vector store loaded successfully")

    def setup_qa_chain(self, llm_type: str = "openai", **llm_kwargs):
        """
        Set up the QA chain with an LLM.

        Args:
            llm_type: Type of LLM to use ("openai", "gemini", or "ollama")
            **llm_kwargs: Additional arguments for the LLM
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or load_existing_vectorstore first.")

        print(f"\nSetting up QA chain with {llm_type} LLM...")

        # Initialize LLM based on type
        if llm_type == "openai":
            # Requires OPENAI_API_KEY environment variable
            llm = ChatOpenAI(
                model_name=llm_kwargs.get("model_name", "gpt-3.5-turbo"),
                temperature=llm_kwargs.get("temperature", 0),
                **{k: v for k, v in llm_kwargs.items() if k not in ["model_name", "temperature"]}
            )
        elif llm_type == "gemini":
            # Requires GOOGLE_API_KEY environment variable
            llm = ChatGoogleGenerativeAI(
                model=llm_kwargs.get("model", "gemini-2.0-flash-exp"),
                temperature=llm_kwargs.get("temperature", 0),
                **{k: v for k, v in llm_kwargs.items() if k not in ["model", "temperature"]}
            )
        elif llm_type == "ollama":
            # Requires Ollama to be running locally
            llm = Ollama(
                model=llm_kwargs.get("model", "llama2"),
                **{k: v for k, v in llm_kwargs.items() if k != "model"}
            )
        else:
            raise ValueError(f"Unknown llm_type: {llm_type}")

        # Create retriever
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": llm_kwargs.get("top_k", 5)}
        )

        # Create prompt template
        template = """You are a helpful assistant that answers questions about SHL assessments based on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer the question clearly and concisely based ONLY on the context provided
- If the context contains relevant information, summarize it in a natural, easy-to-understand way
- If the context doesn't contain enough information to answer the question, say so
- Format your answer in a readable way with bullet points or paragraphs as appropriate
- Do not make up information that is not in the context

Answer:"""

        prompt = ChatPromptTemplate.from_template(template)

        # Create RAG chain using LCEL
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        self.qa_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

        self.llm = llm  # Store for query method

        print("QA chain set up successfully")

    def query(self, question: str) -> Dict[str, Any]:
        """
        Query the RAG system.

        Args:
            question: The question to ask

        Returns:
            Dictionary containing the answer and source documents
        """
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized. Call setup_qa_chain first.")

        print(f"\nQuery: {question}")

        # Get relevant documents using invoke instead of deprecated method
        source_docs = self.retriever.invoke(question)

        # Get answer from chain
        answer = self.qa_chain.invoke(question)

        return {
            "question": question,
            "answer": answer,
            "sources": [
                {
                    "source": doc.metadata.get("source", "Unknown"),
                    "folder": doc.metadata.get("folder", "Unknown"),
                    "page": doc.metadata.get("page", 0),
                    "content": doc.page_content[:200] + "..."  # First 200 chars
                }
                for doc in source_docs
            ]
        }

    def simple_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Perform a simple similarity search without LLM.

        Args:
            query: The search query
            top_k: Number of results to return

        Returns:
            List of matching documents with metadata
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized.")

        results = self.vectorstore.similarity_search(query, k=top_k)

        return [
            {
                "source": doc.metadata.get("source", "Unknown"),
                "folder": doc.metadata.get("folder", "Unknown"),
                "page": doc.metadata.get("page", 0),
                "content": doc.page_content,
                "score": doc.metadata.get("score", None)
            }
            for doc in results
        ]


def main():
    """Example usage of the RAG system."""

    # Initialize the RAG system
    rag = SHLRAGSystem(
        data_dir=".",
        persist_directory="./chroma_db",
        chunk_size=1000,
        chunk_overlap=200
    )

    # Check if vector store already exists
    if Path("./chroma_db").exists() and any(Path("./chroma_db").iterdir()):
        print("Found existing vector store. Loading...")
        rag.load_existing_vectorstore()
    else:
        print("No existing vector store found. Creating new one...")
        # Load documents
        documents = rag.load_json_files()

        if not documents:
            print("No documents found. Please ensure JSON files exist.")
            return

        # Create vector store
        rag.create_vectorstore(documents)

    print("\n" + "=" * 60)
    print("RAG System Ready!")
    print("=" * 60)

    # Example: Simple search without LLM
    print("\n--- Simple Search Example ---")
    query = "What is the Accounts Receivable Simulation test about?"
    results = rag.simple_search(query, top_k=3)

    print(f"\nQuery: {query}")
    print(f"Found {len(results)} relevant documents:\n")

    for i, result in enumerate(results, 1):
        print(f"{i}. Source: {result['source']} (Page {result['page']})")
        print(f"   Folder: {result['folder']}")
        print(f"   Content: {result['content'][:200]}...")
        print()

    # Uncomment below to use with LLM
    # Note: Requires either OpenAI API key or Ollama running locally

    # For OpenAI:
    # rag.setup_qa_chain(llm_type="openai", model_name="gpt-3.5-turbo", temperature=0)

    # For Ollama (local):
    # rag.setup_qa_chain(llm_type="ollama", model="llama2")

    # result = rag.query("What is the Accounts Receivable Simulation test about?")
    # print(f"\nAnswer: {result['answer']}")
    # print(f"\nSources used:")
    # for source in result['sources']:
    #     print(f"  - {source['source']} (Page {source['page']})")


if __name__ == "__main__":
    main()
