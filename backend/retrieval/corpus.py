"""Persistence for the chunk corpus (JSONL).

Both the BM25 index and chunk-id lookups are rebuilt from this file at query
time, so dense (Qdrant) and lexical (BM25) retrieval always agree on the corpus.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.models import Chunk


def save_chunks(path: str | Path, chunks: list[Chunk]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"Chunk corpus not found at {src.resolve()}. Run `copilot ingest` first."
        )
    chunks: list[Chunk] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(Chunk(**json.loads(line)))
    return chunks
