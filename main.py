from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    Document,
    StorageContext,
    load_index_from_storage,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from pdf import parse_docs
import os

documents = SimpleDirectoryReader("docs").load_data()

llm = Ollama(
    model="yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest",
    request_timeout=60,
)
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text:latest",
    base_url="http://127.0.0.1:11434",
    request_timeout=60,  # evilfreelancer/enbeddrus:latest nomic-embed-text:latest
)

Settings.llm = llm
Settings.embed_model = embed_model

splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)

PERSIST_DIR = "./vector_index_storage"
if os.path.exists(PERSIST_DIR):
    print("Loading existing vector index from disk...")
    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    index = load_index_from_storage(
        storage_context=storage_context, transformations=[splitter]
    )
else:
    print("Creating new vector index...")
    documents = []
    for doc in parse_docs("docs/*.pdf"):
        documents.append(
            Document(
                text=doc,
            )
        )

    index = VectorStoreIndex(
        [], transformations=[splitter], insert_batch_size=5, show_progress=True
    )
    for i, doc in enumerate(documents):
        index.insert_nodes([doc])

    # Save the index to disk
    print(f"Saving vector index to {PERSIST_DIR}...")
    index.storage_context.persist(persist_dir=PERSIST_DIR)


query_engine = index.as_query_engine(similarity_top_k=5)

while True:
    q = input("\n> ")
    if q.lower() in ["exit", "quit", "выход", "q"]:
        break

    response = query_engine.query(q)
    print(response)

    for i, node in enumerate(response.source_nodes, 1):
        text = node.node.text
        metadata = node.node.metadata
        file_name = metadata.get("file_name", "Неизвестный файл")
        score = node.score
        print(
            f"\nЦитата {i} (из файла: {file_name}, релевантность: {score:.3f}, {len(text)}):"
        )
        print(text[:500] + ("..." if len(text) > 500 else ""))
