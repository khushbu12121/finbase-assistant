import pytest

from app.index import BM25, Index, tokenize


def test_tokenize_normalises_amounts_and_plurals():
    assert tokenize("The charges are ₹1,00,000") == ["charge", "100000"]


def test_bm25_ranks_the_matching_text_first():
    bm25 = BM25(["gold storage", "loan foreclosure charge", "card fee"])
    assert bm25.search("foreclosure charges", 3)[0] == 1
    assert bm25.search("weather", 3) == []


@pytest.mark.parametrize("question, file, expected", [
    ("foreclosure charge before 24 months", "sample_5.pdf", "3%"),
    ("Luxe card annual fee waiver", "sample_3.pdf", "₹1,20,000"),
    ("Video KYC timings", "sample_6.pdf", "9:00 AM"),
    ("response code U69", "sample_2.pdf", "U69"),
])
def test_hybrid_search_finds_the_right_document(index, question, file, expected):
    hits = index.search(question, 6).hits
    assert any(h.chunk.file == file and expected in h.chunk.text for h in hits)


def test_reopening_does_not_duplicate_vectors(settings, index):
    again = Index.open(settings)
    assert again.collection.count() == len(index.chunks) == len(again.chunks)
