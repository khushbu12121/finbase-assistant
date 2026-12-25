"""The usual starting point, for comparison: fixed 700-character windows, nothing removed."""
from pathlib import Path

import pdfplumber

from app.documents import Chunk, clean


def fixed_size_chunks(data_dir: Path, size: int = 700, overlap: int = 100) -> list[Chunk]:
    chunks = []
    for path in sorted(data_dir.glob("*.pdf")):
        with pdfplumber.open(path) as pdf:
            for char in (c for page in pdf.pages for c in page.chars):
                if "Dingbats" in char["fontname"] and char["text"] == "n":
                    char["text"] = "₹"
            text = clean(" ".join(page.extract_text() or "" for page in pdf.pages))
        for n, start in enumerate(range(0, len(text), size - overlap)):
            chunks.append(Chunk(f"{path.stem}-fixed-{n}", path.stem, path.name, "?", "", 0,
                                "fixed", text[start : start + size]))
    return chunks
