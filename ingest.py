import os
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.readers.web import SimpleWebPageReader
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.core import Settings
import chromadb

load_dotenv()

# 1. Setup Models
Settings.llm = Ollama(model=os.getenv("MODEL_NAME"), request_timeout=120.0)
Settings.embed_model = OllamaEmbedding(model_name=os.getenv("EMBED_MODEL"))

def ingest_data(source_type, source_path):
    """
    source_type: 'directory' or 'web'
    source_path: path to folder or list of URLs
    """
    # Initialize ChromaDB
    db = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH"))
    chroma_collection = db.get_or_create_collection("any_rag_collection")
    
    # Set up Vector Store
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # 2. Load Documents
    if source_type == "directory":
        print(f"Reading PDFs from: {source_path}...")
        documents = SimpleDirectoryReader(source_path).load_data()
    elif source_type == "web":
        print(f"Crawling URLs: {source_path}...")
        documents = SimpleWebPageReader(html_to_text=True).load_data(source_path)
    
    # 3. Create Index (This converts text to vectors and saves to ChromaDB)
    index = VectorStoreIndex.from_documents(
        documents, storage_context=storage_context, show_progress=True
    )
    
    print(f"✅ Successfully indexed {len(documents)} document chunks into ChromaDB.")
    return index

if __name__ == "__main__":
    # Test with a directory (Make sure you put a PDF in the /data folder first!)
    if not os.path.exists("./data"):
        os.makedirs("./data")
        print("Please put a PDF in the './data' folder and run again.")
    else:
        # Example 1: Ingest Local Docs
        ingest_data("directory", "./data")
        
        # Example 2: Ingest a Website (Uncomment to test)
        # ingest_data("web", ["https://ollama.com/library/llama3.1"])