"""PDF -> clean, structured blocks -> de-duplicated chunks.

What the FinBase PDFs need before they can be searched:
  * The rupee sign is drawn with a dingbat font and extracts as "n" or a black box.
  * Fees live in tables, so a row must keep its column names.
  * The same ten FAQs are repeated about ten times per document, and the
    "Standards N" sections are one template with only the number changed.
  * A few amounts are cut off in the PDF itself (for example "5,00,0").
"""
import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pdfplumber

MAX_CHARS = 900  # MiniLM reads at most 256 tokens; 900 characters stays inside that

SECTION = re.compile(r"^Section ((?:[A-Z]+-EXT-)?\d+): (.+)")
SUBSECTION = re.compile(r"^(?:Section )?(\d+\.\d+):? ([A-Z].+)")
FAQ = re.compile(r"^Q(\d{3}): (.+)")
FAQ_TAIL = re.compile(r"\s*\((?:[A-Za-z&]+ ){1,3}\d+\)\s*$")
FAQ_REFERENCE = re.compile(r"\s*\[Reference [^\]]*\]\.?")
AMOUNT = re.compile(r"₹(\d[\d,]*\d|\d)")
VALID_AMOUNT = re.compile(r"\d+|\d{1,3}(,\d{2})*,\d{3}")
UNCLEAR = "[amount unclear in source PDF]"


@dataclass
class Chunk:
    id: str
    doc: str
    file: str
    section: str
    title: str
    page: int
    kind: str  # "policy", "table" or "faq"
    text: str
    also_in: list[str] = field(default_factory=list)

    @property
    def search_text(self) -> str:
        """Text that is embedded: the heading gives a short chunk its context."""
        return f"{self.doc} | {self.title}\n{self.text}"

    @property
    def source(self) -> str:
        return f"{self.doc}, Section {self.section}"

    def to_dict(self) -> dict:
        return asdict(self)


def clean(text: str) -> str:
    text = text.replace("(cid:127)", "•").replace("■", "₹").replace("**", "").replace("`", "")
    text = re.sub(r"\s+", " ", text).strip()

    def flag(match: re.Match) -> str:
        ok = VALID_AMOUNT.fullmatch(match.group(1))
        return match.group(0) if ok else f"{match.group(0)} {UNCLEAR}"

    return AMOUNT.sub(flag, text)


def read_lines(path: Path):
    """Yield (page, kind, value) in reading order; kind is title, heading, text or table."""
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            for char in page.chars:
                if "Dingbats" in char["fontname"] and char["text"] in ("n", "■"):
                    char["text"] = "₹"
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]
            items = [(t.bbox[1], "table", t.extract()) for t in tables]
            for line in page.extract_text_lines(return_chars=True):
                middle = (line["top"] + line["bottom"]) / 2
                if any(top <= middle <= bottom for _, top, _, bottom in boxes):
                    continue
                first = line["chars"][0]
                size = first["size"]
                kind = "title" if size > 14 else "heading" if size >= 9.5 else "text"
                items.append((line["top"], kind, line["text"]))
            for _, kind, value in sorted(items, key=lambda item: item[0]):
                yield number, kind, value


def table_rows(header: list[str], rows: list[list]) -> list[str]:
    """Write each row as "column: value" so it still makes sense on its own."""
    return [
        "; ".join(f"{h}: {clean(cell or '')}" for h, cell in zip(header, row) if cell)
        for row in rows
    ]


def parse(path: Path) -> tuple[str, list[dict]]:
    """Return the document title and its blocks (one per subsection, table or FAQ)."""
    title, blocks = "", []
    section, section_title = "", ""
    block = None
    open_table = None  # (block, header) while nothing has followed the last table

    def start(kind: str, number: str, heading: str, page: int) -> dict:
        new = {"kind": kind, "section": number, "title": heading, "page": page, "lines": []}
        blocks.append(new)
        return new

    for page, kind, value in read_lines(path):
        if kind == "title" and not section:
            title = f"{title} {clean(value)}".strip()
            continue
        if kind == "table":
            if not section:
                continue
            first = [clean(cell or "") for cell in value[0]]
            if open_table and open_table[0]["page"] < page:  # table ran over a page break
                table, header = open_table
                rows = value[1:] if first == header else value
            else:
                table, header, rows = start("table", section, section_title, page), first, value[1:]
                block = start("policy", section, section_title, page)
            table["lines"] += table_rows(header, rows)
            open_table = (table, header)
            continue

        open_table = None
        line = clean(value)
        if match := SECTION.match(line):
            section, section_title = match.groups()
            block = start("policy", section, section_title, page)
        elif not section:
            continue  # cover page and table of contents
        elif match := FAQ.match(line):
            block = start("faq", f"{section} (FAQ Q{match.group(1)})", match.group(2), page)
            block["open_question"] = not FAQ_TAIL.search(line)
        elif kind == "heading" and block["kind"] == "faq" and block.get("open_question"):
            block["title"] += " " + line  # question wrapped on to a second line
            block["open_question"] = not FAQ_TAIL.search(line)
        elif (match := SUBSECTION.match(line)) and kind == "heading":
            block = start("policy", match.group(1), f"{section_title} - {match.group(2)}", page)
        else:
            block["lines"].append(line)
    return title, [b for b in blocks if b["lines"]]


def join_wrapped(lines: list[str]) -> list[str]:
    """Glue visual line breaks back together so a paragraph or bullet is one item."""
    out: list[str] = []
    for line in lines:
        starts_item = line.startswith("•") or re.match(r"^\d\. ", line)
        if out and not starts_item and not out[-1].endswith((".", ":")):
            out[-1] += " " + line
        else:
            out.append(line)
    return out


def split(items: list[str], limit: int = MAX_CHARS) -> list[str]:
    """Pack whole items into chunks. Items are never cut, so a rule keeps its condition."""
    parts, current = [], ""
    for item in items:
        if current and len(current) + len(item) + 1 > limit:
            parts.append(current)
            current = ""
        current = f"{current}\n{item}" if current else item
    return parts + [current] if current else parts


def faq_text(block: dict) -> tuple[str, str]:
    """Drop the repeated case number, clause reference and audit bullets."""
    question = FAQ_TAIL.sub("", block["title"])
    answer = []
    for line in block["lines"]:
        if line.startswith("•"):
            break
        answer.append(line)
    return question, FAQ_REFERENCE.sub("", " ".join(answer)).strip()


def fingerprint(text: str, section: str) -> str:
    """Identity of a chunk, ignoring only the section's own number.

    Masking every digit would merge rules that differ by an amount, so only
    "Rule 7.1", "OPS-007", "SAV-OPS-701" and a trailing "Standards 7" are masked.
    """
    number = section.split("-")[-1].lstrip("0") or "0"
    if number.isdigit():
        text = re.sub(rf"\b{number}\.(\d)\b(?=:)", r"#.\1", text)
        text = re.sub(rf"-0*{number}(0\d)?\b", r"-#\1", text)
        text = re.sub(rf"(Standards|Protocol) {number}\b", r"\1 #", text)
        text = re.sub(rf"\bREG-0*{number}\b", "REG-#", text)
    return re.sub(r"\W+", " ", text.lower()).strip()


def load_chunks(data_dir: Path, deduplicate: bool = True) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: dict[str, Chunk] = {}
    for path in sorted(data_dir.glob("*.pdf")):
        doc, blocks = parse(path)
        for block in blocks:
            section, title = block["section"], block["title"]
            if block["kind"] == "faq":
                question, answer = faq_text(block)
                title, parts = question, [f"Question: {question}\nAnswer: {answer}"]
            elif block["kind"] == "table":
                parts = split(block["lines"])
            else:
                parts = split(join_wrapped(block["lines"]))
            for text in parts:
                key = f"{doc}|{fingerprint(title + ' ' + text, section)}"
                if deduplicate and key in seen:
                    seen[key].also_in.append(section)
                    continue
                digest = hashlib.sha1(f"{path.name}|{section}|{text}".encode()).hexdigest()[:10]
                chunk = Chunk(f"{path.stem}-{digest}", doc, path.name, section, title,
                              block["page"], block["kind"], text)
                seen[key] = chunk
                chunks.append(chunk)
    return chunks
