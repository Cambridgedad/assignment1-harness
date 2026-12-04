"""Passage retrieval and bounded line windows over company documents."""

from dataclasses import dataclass
import re

from cs329z_hw1.pipelines.bm25 import BM25Index, build_index, search
from cs329z_hw1.tokenizer import tokenize


@dataclass
class DocumentIndex:
    documents: dict[str, dict]
    passages: list[tuple[str, int, str]]
    bm25: BM25Index


def build_doc_index(docs: list[dict]) -> DocumentIndex:
    documents = {doc["doc_id"]: dict(doc) for doc in docs}
    passages = []
    for doc in documents.values():
        lines = doc["text"].splitlines()
        for start in range(0, len(lines), 5):
            text = "\n".join(lines[start:start + 10])
            if text.strip():
                passages.append((doc["doc_id"], start + 1, text))
    index = build_index([text for _, _, text in passages])
    return DocumentIndex(documents, passages, index)


def search_docs(index: DocumentIndex, query: str, k: int = 5) -> list[dict]:
    terms = set(tokenize(query))
    results = []
    for position, _ in search(index.bm25, query, k):
        doc_id, line, text = index.passages[position]
        # Center the excerpt on a query term rather than always quoting the title.
        matches = [m for m in re.finditer(r"[a-z0-9]+", text.lower()) if m.group() in terms]
        offset = max(0, matches[0].start() - 150) if matches else 0
        snippet = text[offset:offset + 600]
        results.append({"doc_id": doc_id, "title": index.documents[doc_id]["title"],
                        "snippet": snippet, "start_line": line + text[:offset].count("\n")})
    return results


def read_doc(index: DocumentIndex, doc_id: str, start_line: int = 1) -> dict:
    lines = index.documents[doc_id]["text"].splitlines()
    if not 1 <= start_line <= len(lines):
        raise ValueError(f"start_line must be between 1 and {len(lines)}.")
    selected = []
    length = 0
    for line in lines[start_line - 1:]:
        added = len(line) + bool(selected)
        if length + added > 4000:
            break
        selected.append(line)
        length += added
    if not selected:
        # A single oversized line cannot be split without violating line semantics.
        if len(lines[start_line - 1]) > 6000:
            raise ValueError("This line exceeds the 1500-token window limit.")
        selected = [lines[start_line - 1]]
    return {"doc_id": doc_id, "start_line": start_line,
            "end_line": start_line + len(selected) - 1, "total_lines": len(lines),
            "text": "\n".join(selected)}
