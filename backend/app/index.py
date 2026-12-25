"""Embeddings, vector store, keyword search and their fusion."""
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import Settings
from .documents import Chunk, load_chunks

TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?|[a-z]+[0-9]*")
STOPWORDS = set(
    "a an and are as at be by can do does for from get how i if in is it me my of on or "
    "the to what when which who will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case words without plurals; numbers without commas, so 1,00,000 = 100000."""
    tokens = []
    for token in TOKEN.findall(text.lower()):
        if token[0].isdigit():
            tokens.append(token.replace(",", ""))
        elif token not in STOPWORDS:
            plural = len(token) > 3 and token.endswith("s") and not token.endswith("ss")
            tokens.append(token[:-1] if plural else token)
    return tokens


class HashingEmbedder:
    """Bag-of-words vectors. No download needed; for tests only, it knows no synonyms."""

    def __call__(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * 512
            for token in tokenize(text):
                vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % 512] += 1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 on ONNX Runtime: no PyTorch, tuned for a small shared CPU.

    Chroma pads every text to 256 tokens, although a question has about 15, and lets ONNX start
    one thread per host core. On a fraction of a CPU that costs seconds per question. Without
    padding each text is embedded on its own; the attention mask ignored padding anyway.
    """

    def __init__(self):
        import onnxruntime
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self.base = ONNXMiniLM_L6_V2()
        self.base._download_model_if_not_exists()
        self.base.tokenizer.no_padding()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        folder = Path(self.base.DOWNLOAD_PATH) / self.base.EXTRACTED_FOLDER_NAME
        self.base.model = onnxruntime.InferenceSession(
            str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, texts: list[str]) -> list:
        return [self.base([text])[0] for text in texts]


def make_embedder(name: str):
    if name == "hashing":
        return HashingEmbedder()
    if name == "minilm":
        return MiniLMEmbedder()
    raise ValueError(f"Unknown embedding: {name}")


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average = sum(self.lengths) / max(len(texts), 1)
        frequency = Counter(term for doc in self.docs for term in doc)
        self.idf = {
            term: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for term, n in frequency.items()
        }

    def search(self, query: str, limit: int) -> list[int]:
        """Positions of the best matching texts, best first."""
        scores = {}
        for i, doc in enumerate(self.docs):
            length = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
            score = sum(
                self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + length)
                for t in set(tokenize(query))
                if t in doc
            )
            if score > 0:
                scores[i] = score
        return sorted(scores, key=scores.get, reverse=True)[:limit]


@dataclass
class Hit:
    chunk: Chunk
    similarity: float | None  # cosine; None when only keyword search found it


@dataclass
class Retrieval:
    hits: list[Hit]
    best_similarity: float


def corpus_version(data_dir: Path, embedding: str) -> str:
    """Changes when a PDF, the parser or the embedding model changes."""
    digest = hashlib.sha1(embedding.encode())
    for path in [*sorted(data_dir.glob("*.pdf")), Path(__file__).with_name("documents.py")]:
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:16]


class Index:
    def __init__(self, chunks: list[Chunk], collection, embed):
        self.chunks = chunks
        self.by_id = {chunk.id: chunk for chunk in chunks}
        self.collection = collection
        self.embed = embed
        self.bm25 = BM25([chunk.search_text for chunk in chunks])

    @classmethod
    def open(cls, settings: Settings) -> "Index":
        """Load the saved index, or build it if it is missing or out of date."""
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        saved = settings.storage_dir / "chunks.json"
        version = corpus_version(settings.data_dir, settings.embedding)
        client = chromadb.PersistentClient(
            str(settings.storage_dir / "chroma"), ChromaSettings(anonymized_telemetry=False)
        )
        embed = make_embedder(settings.embedding)

        if saved.exists():
            data = json.loads(saved.read_text(encoding="utf-8"))
            if data["version"] == version:
                chunks = [Chunk(**item) for item in data["chunks"]]
                collection = client.get_collection("finbase", embedding_function=None)
                return cls(chunks, collection, embed)

        chunks = load_chunks(settings.data_dir)
        if not chunks:
            raise RuntimeError(f"No PDFs found in {settings.data_dir}")
        collection = cls.build_collection(client, "finbase", chunks, embed)
        payload = {"version": version, "chunks": [chunk.to_dict() for chunk in chunks]}
        saved.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return cls(chunks, collection, embed)

    @staticmethod
    def build_collection(client, name: str, chunks: list[Chunk], embed):
        """Always start from an empty collection so re-indexing cannot leave duplicates."""
        if name in [c.name for c in client.list_collections()]:
            client.delete_collection(name)
        collection = client.create_collection(
            name, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )
        for start in range(0, len(chunks), 64):
            batch = chunks[start : start + 64]
            collection.add(
                ids=[c.id for c in batch],
                embeddings=embed([c.search_text for c in batch]),
                documents=[c.text for c in batch],
                metadatas=[{"doc": c.doc, "section": c.section, "page": c.page} for c in batch],
            )
        return collection

    def dense(self, query: str, limit: int) -> list[tuple[str, float]]:
        found = self.collection.query(
            query_embeddings=self.embed([query]),
            n_results=min(limit, len(self.chunks)),
            include=["distances"],
        )
        return [(i, 1 - d) for i, d in zip(found["ids"][0], found["distances"][0])]

    def keyword(self, query: str, limit: int) -> list[str]:
        return [self.chunks[i].id for i in self.bm25.search(query, limit)]

    def search(self, query: str, top_k: int, candidates: int = 20, mode: str = "hybrid") -> Retrieval:
        """Reciprocal rank fusion: uses ranks, so cosine and BM25 need no common scale."""
        similarity = dict(self.dense(query, candidates)) if mode != "keyword" else {}
        rankings = []
        if mode in ("hybrid", "dense"):
            rankings.append(list(similarity))
        if mode in ("hybrid", "keyword"):
            rankings.append(self.keyword(query, candidates))

        fused: Counter = Counter()
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, start=1):
                fused[chunk_id] += 1 / (60 + rank)
        hits = [Hit(self.by_id[i], similarity.get(i)) for i, _ in fused.most_common(top_k)]
        return Retrieval(hits, max(similarity.values(), default=0.0))
