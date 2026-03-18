import os
import json
from typing import List, Tuple

import numpy as np

from utils import E5Embedder, load_faiss, load_chunks_jsonl

BASE_DIR = os.path.dirname(__file__)
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
CHUNKS_JSONL = os.path.join(ARTIFACTS_DIR, "chunks.jsonl")
FAISS_IDX = os.path.join(ARTIFACTS_DIR, "faiss.index")

def search(query: str, top_k: int = 5) -> List[dict]:
    index = load_faiss(FAISS_IDX)
    chunks = load_chunks_jsonl(CHUNKS_JSONL)
    embedder = E5Embedder("intfloat/multilingual-e5-base")

    q = embedder.embed_query(query)
    scores, idxs = index.search(q, top_k)
    scores = scores.flatten().tolist()
    idxs = idxs.flatten().tolist()

    results: List[dict] = []
    for score, i in zip(scores, idxs):
        rec = chunks[i]
        results.append({
            "score": float(score),
            "id": rec["id"],
            "text": rec["text"],
            "metadata": rec["metadata"],
        })
    return results
