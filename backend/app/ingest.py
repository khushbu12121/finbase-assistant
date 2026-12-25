"""Build the index: python -m app.ingest"""
from collections import Counter

from .config import Settings
from .documents import load_chunks
from .index import Index

if __name__ == "__main__":
    settings = Settings()
    index = Index.open(settings)
    raw = len(load_chunks(settings.data_dir, deduplicate=False))
    print(f"{raw} blocks in the PDFs, {len(index.chunks)} unique chunks indexed")
    for (doc, kind), count in sorted(Counter((c.doc, c.kind) for c in index.chunks).items()):
        print(f"  {count:3d} {kind:6s} {doc}")
