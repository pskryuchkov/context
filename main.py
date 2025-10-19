from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings, Document
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from pdf import parse_docs

documents = SimpleDirectoryReader("docs").load_data()

llm = Ollama(
    model="owl/t-lite:latest",
)  # owl/t-lite:latest yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest
embed_model = OllamaEmbedding(
    model_name="nomic-embed-text:latest",
    base_url="http://127.0.0.1:11434",
    request_timeout=60,  # evilfreelancer/enbeddrus:latest nomic-embed-text:latest
)

Settings.llm = llm
Settings.embed_model = embed_model

splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)

documents = []
for doc in parse_docs("docs/*.pdf"):
    documents.append(
        Document(
            text=doc[:1024],
        )
    )

index = VectorStoreIndex(
    [], transformations=[splitter], insert_batch_size=5, show_progress=True
)
for i, doc in enumerate(documents):
    index.insert_nodes([doc])

query_engine = index.as_query_engine(similarity_top_k=5)

while True:
    q = input("\n> ")
    if q.lower() in ["exit", "quit", "выход"]:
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
