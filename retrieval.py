"""Split local text into paragraphs and rank them by cosine similarity."""
import re
from dataclasses import dataclass
from math import isfinite, sqrt
from pathlib import Path


@dataclass
class Chunk:
    source: str
    text: str


def load_documents(folder):
    chunks = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = path.read_text(encoding="utf-8-sig").strip()
        for number, paragraph in enumerate(re.split(r"\n\s*\n", text), 1):
            if paragraph.strip():
                chunks.append(Chunk(f"{path.name}#{number}", paragraph.strip()))
    if not chunks:
        raise ValueError("No campus documents found.")
    return chunks


def cosine(a, b):
    if not a or len(a) != len(b) or not all(isfinite(x) for x in a + b):
        raise ValueError("Invalid embedding vectors.")
    norm = sqrt(sum(x*x for x in a)) * sqrt(sum(x*x for x in b))
    if not norm:
        raise ValueError("Zero embedding vector.")
    return sum(x*y for x, y in zip(a, b)) / norm


class Retriever:
    def __init__(self, chunks, api):
        self.chunks = chunks
        self.api = api
        self.vectors = api.embed_documents([chunk.text for chunk in chunks])
        if len(self.vectors) != len(chunks):
            raise ValueError("Expected one vector per passage.")
        for vector in self.vectors:
            cosine(vector, self.vectors[0])  # Check dimensions before accepting the index.

    def search(self, question, count=5):
        query = self.api.embed_query(question)
        scores = [(cosine(v, query), c) for v, c in zip(self.vectors, self.chunks)]
        ranked = sorted(scores, key=lambda pair: pair[0], reverse=True)
        return [chunk for _, chunk in ranked[:count]]
