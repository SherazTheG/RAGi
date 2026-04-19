import torch
from llama_index.llms.ollama import Ollama

# Check if CUDA (GPU) is available for Python
print(f"Is CUDA available? {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

# Test Ollama Connection
try:
    llm = Ollama(model="llama3.1:8b", request_timeout=30.0)
    resp = llm.complete("Direct check: Are you ready?")
    print(f"Ollama Response: {resp}")
    print("✅ Infrastructure is 100% ready.")
except Exception as e:
    print(f"❌ Connection to Ollama failed: {e}")