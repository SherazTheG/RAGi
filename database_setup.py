import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

def init_db():
    # Initialize the persistent client (saves data to 'chroma_db' folder)
    db = chromadb.PersistentClient(path="./chroma_db")

    # Create a collection for your documents
    # A 'collection' is like a table in SQL
    chroma_collection = db.get_or_create_collection("any_rag_storage")

    # Set up the storage context
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    print(f"✅ ChromaDB initialized. Collection count: {chroma_collection.count()}")
    return storage_context

if __name__ == "__main__":
    init_db()