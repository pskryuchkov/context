from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# Загружаем документы
documents = SimpleDirectoryReader("docs").load_data()

# Настраиваем локальные модели
llm = Ollama(
    model="owl/t-lite:latest"
)  # yandex/YandexGPT-5-Lite-8B-instruct-GGUF:latest
embed_model = OllamaEmbedding(
    model_name="evilfreelancer/enbeddrus:latest"  # nomic-embed-text:latest
)  # или all-minilm / mxbai-embed-large

# Применяем глобальные настройки
Settings.llm = llm
Settings.embed_model = embed_model

# Создаём индекс
index = VectorStoreIndex.from_documents(documents)

# Запускаем чат
query_engine = index.as_query_engine()

print("🤖 Готово! Полностью локальный режим включён.")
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
        print(f"\nЦитата {i} (из файла: {file_name}, релевантность: {score:.3f}):")
        print(text[:500] + ("..." if len(text) > 500 else ""))
