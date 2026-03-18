# architecture-rag

### Индексация базы знаний и RAG-бот

- Эмбеддинг-модель: `intfloat/multilingual-e5-base`
- Сплиттер: `RecursiveCharacterTextSplitter` (≈1400 символов, overlap 200)
- Векторная БД: FAISS
- Вызов LLM через OpenAI API (нужен OPENAI_API_KEY), модель gpt-4o-mini

Файлы:
- `build_index.py` — чанкование, эмбеддинги, сохранение `artifacts/` (`chunks.jsonl`, `embeddings.npy`, `faiss.index`).
- `search.py` — пример поиска по индексу.
- `rag_bot.py` — извлечение чанков и генерация ответа через OpenAI API (Few-shot, CoT в system-инструкции).
- `requirements.txt`, `Dockerfile`, `docker-compose.yml`.

Запуск локально:
1) Установить зависимости: `pip install -r task-3/requirements.txt`
2) Установить переменную окружения: `export OPENAI_API_KEY=your_api_key_here`
3) Построить индекс: `python task-3/build_index.py`
4) Поиск: `python task-3/search.py`
5) Запустить бота: `python task-3/rag_bot.py`

Запуск через Docker Compose:
```
cd task-3
docker compose up --build rag-indexer
docker compose up --build rag-bot
```

Репозиторий модели: https://huggingface.co/intfloat/multilingual-e5-base
