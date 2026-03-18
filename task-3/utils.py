import os
import json
import time
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import faiss

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from sentence_transformers import SentenceTransformer


@dataclass
class Chunk:
    id: str
    text: str
    metadata: Dict[str, str]
    start_char: int
    end_char: int


class E5Embedder:
    """Wrapper around intfloat/multilingual-e5-base with instruction prefixes and L2 norm."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-base", device: str | None = None) -> None:
        env_model = os.environ.get("E5_MODEL")
        selected = env_model or model_name
        self.model_name = selected
        self.model = SentenceTransformer(selected, device=device)

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        faiss.normalize_L2(vectors)
        return vectors

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        prefixed = [f"passage: {t}" for t in texts]
        emb = np.asarray(self.model.encode(prefixed, batch_size=32, show_progress_bar=True), dtype=np.float32)
        return self._normalize(emb)

    def embed_query(self, query: str) -> np.ndarray:
        q = f"query: {query}"
        emb = np.asarray(self.model.encode([q], show_progress_bar=False), dtype=np.float32)
        return self._normalize(emb)


def list_kb_files(kb_dir: str) -> List[str]:
    files = []
    for name in os.listdir(kb_dir):
        if name.endswith(".txt"):
            files.append(os.path.join(kb_dir, name))
    files.sort()
    return files


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _title_from_filename(path: str) -> str:
    base = os.path.basename(path)
    title = os.path.splitext(base)[0]
    return title.replace("_", " ")


def chunk_text(text: str, file_path: str, chunk_size_chars: int = 1400, chunk_overlap: int = 200) -> List[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_chars,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    pieces = splitter.split_text(text)

    chunks: List[Chunk] = []
    cursor = 0
    title = _title_from_filename(file_path)
    for idx, piece in enumerate(pieces):
        start = text.find(piece, cursor)
        if start == -1:
            start = cursor
        end = start + len(piece)
        cursor = end
        chunk = Chunk(
            id=f"{os.path.basename(file_path)}::chunk_{idx}",
            text=piece,
            metadata={
                "file_path": file_path,
                "title": title,
                "chunk_index": str(idx),
            },
            start_char=start,
            end_char=end,
        )
        chunks.append(chunk)
    return chunks


def save_chunks_jsonl(chunks: List[Chunk], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for ch in chunks:
            rec = {
                "id": ch.id,
                "text": ch.text,
                "metadata": {
                    **ch.metadata,
                    "start_char": ch.start_char,
                    "end_char": ch.end_char,
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: str) -> List[Dict]:
    data: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def build_faiss_ip(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_faiss(index: faiss.Index, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    faiss.write_index(index, path)


def load_faiss(path: str) -> faiss.Index:
    return faiss.read_index(path)


def timing(fn):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = fn(*args, **kwargs)
        dt = time.time() - t0
        return result, dt
    return wrapper


