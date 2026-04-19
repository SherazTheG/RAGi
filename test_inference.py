from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
import time

# 1. Initialize the LLM (Llama 3.1 8B)
llm = Ollama(model="llama3.1:8b", request_timeout=60.0)

# 2. Initialize the Embedding Model
embed_model = OllamaEmbedding(model_name="nomic-embed-text")

print("--- Starting Local AI Test ---")

# Test Embedding
start_time = time.time()
sample_text = "Building a professional Any-RAG system on an RTX 5060 Ti."
vector = embed_model.get_text_embedding(sample_text)
print(f"✅ Embedding Successful! Vector Length: {len(vector)}")
print(f"Time taken: {time.time() - start_time:.2f}s")

# Test LLM Generation
print("\nAsking LLM a question...")
response = llm.complete("Briefly explain why an RTX 5060 Ti is good for local RAG.")
print(f"✅ LLM Response:\n{response}")

print("\n--- Phase 1 Infrastructure Check Complete ---")