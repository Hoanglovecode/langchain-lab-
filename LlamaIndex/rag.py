import os
import sys

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

if len(sys.argv) < 2:
    print('Cach dung: uv run python rag.py "Cau hoi cua ban"')
    sys.exit(1)

Settings.llm = Ollama(model="qwen3.5:9b", request_timeout=300, thinking=False, context_window=8192)
Settings.embed_model = OllamaEmbedding(model_name="bge-m3")
Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

if os.path.exists("storage"):
    index = load_index_from_storage(StorageContext.from_defaults(persist_dir="storage"))
else:
    if not os.path.exists("tai_lieu"):
        print("Chua co thu muc 'tai_lieu'. Hay tao thu muc 'tai_lieu' va dat file tai lieu vao do.")
        sys.exit(1)
    docs = SimpleDirectoryReader("tai_lieu").load_data()
    index = VectorStoreIndex.from_documents(docs, show_progress=True)
    index.storage_context.persist("storage")

r = index.as_query_engine(similarity_top_k=4).query(sys.argv[1])
print(r.response)
for n in r.source_nodes:
    print(f"  {n.score:.3f}  {n.metadata.get('file_name', 'unknown')}")
