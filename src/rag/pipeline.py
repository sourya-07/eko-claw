"""
This module owns the RAG ingestion pipeline. It is responsible for loading
Markdown files from the Eko internal knowledge base, splitting them into
contextual chunks, generating vector embeddings using sentence-transformers,
and storing them in ChromaDB.
It does NOT own retrieval queries or LangGraph execution logic.
"""

import os
import logging
from typing import List
from datetime import datetime, timezone
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Load environment configuration first
load_dotenv()

logger = logging.getLogger("eko_claw.rag.pipeline")

# Path configs
DEFAULT_KNOWLEDGE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data",
    "knowledge_base"
)
DEFAULT_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", os.getenv("CHROMADB_PERSIST_DIR", "data/chroma_db"))

# Model configuration for sentence-transformers
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Global embedding model instance cache to avoid reloading on multiple calls
_embeddings_instance: HuggingFaceEmbeddings | None = None


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Returns the cached HuggingFaceEmbeddings model instance.
    Loads it from the sentence-transformers library if it hasn't been instantiated yet.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        logger.info(f"Loading sentence-transformers model: {EMBEDDING_MODEL_NAME}")
        # CPU-only local embedding loading
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"}
        )
    return _embeddings_instance


def load_knowledge_documents(knowledge_dir: str = DEFAULT_KNOWLEDGE_DIR) -> List[Document]:
    """
    Loads all markdown files from the specified knowledge base directory.
    
    Args:
        knowledge_dir: Path to directory containing .md policy files.
        
    Returns:
        List[Document]: List of LangChain Document objects containing raw content and metadata.
    """
    documents: List[Document] = []
    
    if not os.path.exists(knowledge_dir):
        logger.error(f"Knowledge directory does not exist: {knowledge_dir}")
        return documents
        
    for filename in os.listdir(knowledge_dir):
        if filename.endswith(".md"):
            file_path = os.path.join(knowledge_dir, filename)
            try:
                # Load markdown file using TextLoader to preserve encoding and content
                loader = TextLoader(file_path, encoding="utf-8")
                loaded_docs = loader.load()
                # Inject source metadata basename for easier tracking in responses
                for doc in loaded_docs:
                    doc.metadata["source_file"] = filename
                documents.extend(loaded_docs)
                logger.info(f"Successfully loaded document: {filename}")
            except Exception as read_error:
                # Don't crash ingestion, log document failures and continue
                logger.error(f"Failed to load document {filename}: {str(read_error)}")
                
    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits raw loaded documents into smaller overlapping chunks suitable for vector search.
    Uses Markdown headers and paragraph structures to guide splits.
    
    Args:
        documents: List of loaded Documents.
        
    Returns:
        List[Document]: Segmented chunk documents with required metadata.
    """
    # Chunk sizes are configured around 500 characters with 50 character overlap as requested.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    
    # Override metadata with the required fields: source, chunk_index, ingested_at
    source_counts = {}
    now_iso = datetime.now(timezone.utc).isoformat()
    for chunk in chunks:
        source_file = chunk.metadata.get("source_file", "unknown.md")
        if source_file not in source_counts:
            source_counts[source_file] = 0
            
        chunk.metadata = {
            "source": source_file,
            "chunk_index": source_counts[source_file],
            "ingested_at": now_iso
        }
        source_counts[source_file] += 1

    logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks


def ingest_knowledge_base(
    knowledge_dir: str = DEFAULT_KNOWLEDGE_DIR, 
    persist_dir: str | None = None
) -> Chroma:
    """
    Runs the full ingestion pipeline: loads, splits, embeds, and stores documents in ChromaDB.
    Enforces the collection name 'eko_knowledge_base' and performs idempotent insertion checks.
    
    Args:
        knowledge_dir: Directory containing Eko documents.
        persist_dir: Directory where Chroma DB files will be saved.
        
    Returns:
        Chroma: Initialized LangChain Chroma vector store object.
    """
    logger.info("Initializing knowledge base ingestion...")
    if persist_dir is None:
        persist_dir = os.getenv("CHROMA_PERSIST_DIR", os.getenv("CHROMADB_PERSIST_DIR", "data/chroma_db"))
    
    raw_docs = load_knowledge_documents(knowledge_dir)
    if not raw_docs:
        raise ValueError(f"No documents found to ingest in {knowledge_dir}")
        
    chunks = split_documents(raw_docs)
    embeddings = get_embedding_model()
    
    # Initialize Chroma DB Client
    from src.rag.retriever import get_vector_store
    logger.info(f"Connecting to ChromaDB at {persist_dir} (collection: 'eko_knowledge_base')")
    vector_store = get_vector_store(persist_dir)
    
    # Fetch existing IDs in the collection to enforce idempotency
    try:
        existing_data = vector_store.get()
        existing_ids = set(existing_data.get("ids", []))
    except Exception as get_err:
        logger.warning(f"Could not check existing IDs (this is normal if database is empty): {str(get_err)}")
        existing_ids = set()
        
    # Generate unique ID per chunk
    chunk_ids = [f"{chunk.metadata['source']}_chunk_{chunk.metadata['chunk_index']}" for chunk in chunks]
    
    chunks_to_insert = []
    ids_to_insert = []
    
    for chunk, chunk_id in zip(chunks, chunk_ids):
        if chunk_id not in existing_ids:
            chunks_to_insert.append(chunk)
            ids_to_insert.append(chunk_id)
            
    if chunks_to_insert:
        logger.info(f"Inserting {len(chunks_to_insert)} new chunks into ChromaDB.")
        vector_store.add_documents(chunks_to_insert, ids=ids_to_insert)
    else:
        logger.info("No new chunks to insert. Database is fully up to date.")
        
    logger.info("Ingestion completed successfully.")
    return vector_store


if __name__ == "__main__":
    # Basic script execution for testing ingestion standalone
    logging.basicConfig(level=logging.INFO)
    ingest_knowledge_base()
