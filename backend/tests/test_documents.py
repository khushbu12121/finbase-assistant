from app.documents import UNCLEAR, clean, fingerprint, split


def find(index, file, section, kind):
    return [c for c in index.chunks if (c.file, c.section, c.kind) == (file, section, kind)]


def test_rupee_sign_is_restored(index):
    text = " ".join(c.text for c in index.chunks)
    assert "₹1,00,000" in text
    assert "■" not in text and "(cid:" not in text


def test_cut_off_amount_is_flagged_and_valid_amounts_are_not():
    assert clean("Limit ■5,00,0") == f"Limit ₹5,00,0 {UNCLEAR}"
    assert clean("■1,00,000, ■500 and ■10") == "₹1,00,000, ₹500 and ₹10"


def test_table_rows_keep_their_column_names(index):
    table = " ".join(c.text for c in find(index, "sample_5.pdf", "21", "table"))
    assert "Fee Category: Foreclosure Charge (< 24 Months); Standard Charge: 3.0%" in table


def test_faqs_are_deduplicated(index):
    faqs = [c for c in index.chunks if c.kind == "faq"]
    assert len(faqs) == 60
    assert all(len(c.also_in) == 9 for c in faqs)


def test_template_sections_become_one_chunk_that_remembers_the_others(index):
    sections = {c.section for c in index.chunks if c.file == "sample_4.pdf" and c.kind == "table"}
    assert sections == {"2", "4", "21"}
    assert "20" in find(index, "sample_4.pdf", "4", "table")[0].also_in


def test_fingerprint_keeps_sections_with_different_amounts_apart():
    assert fingerprint("Rule 7.1: cap ₹500", "7") == fingerprint("Rule 8.1: cap ₹500", "8")
    assert fingerprint("Rule 7.1: cap ₹500", "7") != fingerprint("Rule 8.1: cap ₹900", "8")


def test_split_never_cuts_an_item():
    items = ["a" * 500, "b" * 500, "c" * 100]
    assert split(items, limit=700) == ["a" * 500, "b" * 500 + "\n" + "c" * 100]
