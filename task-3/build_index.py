import os
from typing import List

import numpy as np

from utils import (
    list_kb_files,
    load_text,
    chunk_text,
    save_chunks_jsonl,
    E5Embedder,
    build_faiss_ip,
    save_faiss,
)


KB_DIR = os.path.join(os.path.dirname(__file__), "..", "task-2", "knowledge_base")
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")
CHUNKS_JSONL = os.path.join(ARTIFACTS_DIR, "chunks.jsonl")
EMB_NPY = os.path.join(ARTIFACTS_DIR, "embeddings.npy")
FAISS_IDX = os.path.join(ARTIFACTS_DIR, "faiss.index")


def main() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    files = list_kb_files(KB_DIR)
    all_chunks = []

    for path in files:
        text = load_text(path)
        chunks = chunk_text(text, path)
        all_chunks.extend(chunks)

    save_chunks_jsonl(all_chunks, CHUNKS_JSONL)

    embedder = E5Embedder("intfloat/multilingual-e5-base")
    embeddings = embedder.embed_documents([c.text for c in all_chunks])
    np.save(EMB_NPY, embeddings)

    index = build_faiss_ip(embeddings)
    save_faiss(index, FAISS_IDX)

    print(
        f"Built index with model=intfloat/multilingual-e5-base, files={len(files)}, "
        f"chunks={len(all_chunks)}, dim={int(embeddings.shape[1])}. Artifacts saved to {os.path.abspath(ARTIFACTS_DIR)}"
    )


if __name__ == "__main__":
    main()


