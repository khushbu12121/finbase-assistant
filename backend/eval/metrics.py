"""Scoring rules. Relevance is decided by the evidence text, not by chunk ids, so different
chunking strategies can be compared on the same questions."""
import re

from app.documents import Chunk


def plain(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.sub(r"\s+", " ", text)


def supports(chunk: Chunk, evidence: dict) -> bool:
    text = plain(chunk.search_text)
    return chunk.file == evidence["file"] and all(plain(n) in text for n in evidence["contains"])


def retrieval_scores(chunks: list[Chunk], evidence: list[dict]) -> dict[str, float]:
    relevant = [any(supports(c, e) for e in evidence) for c in chunks]
    covered = [any(supports(c, e) for c in chunks) for e in evidence]
    first = next((rank for rank, ok in enumerate(relevant, start=1) if ok), None)
    return {
        "precision": sum(relevant) / max(len(chunks), 1),
        "recall": sum(covered) / len(evidence),
        "mrr": 1 / first if first else 0.0,
    }


def is_correct(answer: str, expect: list[list[str]]) -> bool:
    """Every expected fact must appear; each fact lists its accepted spellings."""
    text = plain(answer)
    return all(any(_contains(text, plain(option)) for option in options) for options in expect)


def _contains(text: str, option: str) -> bool:
    if option[0].isdigit():  # "10" must not match inside "100" or "2.10"
        return re.search(rf"(?<![\d.]){re.escape(option)}(?!\d)", text) is not None
    return option in text


def average(rows: list[dict], key: str) -> float:
    return sum(row[key] for row in rows) / max(len(rows), 1)
