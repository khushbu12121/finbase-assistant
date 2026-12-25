"""Question -> (rewrite) -> retrieval -> grounded answer -> checks -> sources."""
import logging
import re
import time
from dataclasses import dataclass, field

from .config import Settings
from .index import Hit, Index, Retrieval
from .llm import Gemini, LLMUnavailable
from .prompts import (
    ANSWER_SCHEMA, ANSWER_SYSTEM, REWRITE_SCHEMA, REWRITE_SYSTEM, answer_prompt,
)

log = logging.getLogger("finbase.assistant")

NOT_FOUND = (
    "I couldn't find this in the FinBase documents I have, so I don't want to guess. "
    "You can ask about personal loans, credit cards, savings accounts, fixed deposits, "
    "UPI payments or KYC."
)
UNAVAILABLE = (
    "I can't write an answer right now because the AI service isn't responding. These are the "
    "policy passages closest to your question. Please ask again in a minute."
)
GREETING = "Hello! Ask me about FinBase loans, cards, savings, deposits, UPI payments or KYC."
GREETING_WORDS = re.compile(r"(hi+|hello|hey|namaste|good (morning|afternoon|evening))[ !.]*", re.I)

NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|crores?|cr|l)?\b", re.I)
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.M)


@dataclass
class Turn:
    role: str  # "user" or "assistant"
    text: str


@dataclass
class Result:
    status: str  # answered, partial, not_found, greeting, unavailable
    answer: str
    sources: list[dict] = field(default_factory=list)
    search_question: str = ""
    similarity: float = 0.0
    unverified_numbers: list[str] = field(default_factory=list)
    timings_ms: dict[str, int] = field(default_factory=dict)
    retrieved: list[Hit] = field(default_factory=list, repr=False)


def numbers_in(text: str) -> dict[float, str]:
    """Numbers by value, with 15 lakh and 15,00,000 both giving 1500000."""
    found = {}
    for digits, unit in NUMBER.findall(LIST_MARKER.sub("", text)):
        value = float(digits.replace(",", ""))
        unit = unit.lower()
        if unit.startswith("l"):
            value *= 100_000
        elif unit.startswith("cr"):
            value *= 10_000_000
        found[round(value, 4)] = digits
    return found


def follows_from(value: float, own: set[float], shown: set[float]) -> bool:
    """True if one step on a customer's figure gives the value: 57 + 5, or 3% of 2,00,000."""
    for a in own & shown:
        for b in shown:
            for result in (a + b, a - b, b - a, a * b, a * b / 100, a + a * b / 100):
                if abs(result - value) < 0.01 or (value >= 100 and round(result) == value):
                    return True
    return False


def unsupported_numbers(answer: str, evidence: str, customer: str = "") -> list[str]:
    """Numbers in the answer that are neither in the evidence nor calculated from the customer's
    own figures. Every operand must be visible in the answer, so only shown working counts."""
    own = set(numbers_in(customer))
    known = set(numbers_in(evidence)) | own
    in_answer = numbers_in(answer)
    open_values = [value for value in in_answer if value not in known]
    progress = True
    while progress:  # a result can feed the next step: 6,000, then 18% of it, then the total
        progress = False
        for value in list(open_values):
            if follows_from(value, own, set(in_answer) - set(open_values)):
                open_values.remove(value)
                own.add(value)
                progress = True
    return [in_answer[value] for value in open_values]


def format_passage(number: int, hit: Hit) -> str:
    chunk = hit.chunk
    repeated = ""
    if chunk.kind != "faq" and chunk.also_in:
        repeated = f" (same wording in sections {', '.join(chunk.also_in)})"
    return f"[{number}] {chunk.source}: {chunk.title}{repeated}\n{chunk.text}"


class Assistant:
    def __init__(self, settings: Settings, index: Index, llm: Gemini):
        self.settings, self.index, self.llm = settings, index, llm

    def ask(self, message: str, history: list[Turn] | None = None) -> Result:
        started = time.perf_counter()
        message = message.strip()
        if GREETING_WORDS.fullmatch(message):
            return Result("greeting", GREETING)

        question, retrieval = self.find(message, history or [])
        searched = time.perf_counter()
        if retrieval.best_similarity < self.settings.min_similarity:
            result = Result("not_found", NOT_FOUND)
        else:
            try:
                result = self.generate(message, question, retrieval.hits)
            except LLMUnavailable:
                result = self.passages_only(retrieval)

        finished = time.perf_counter()
        result.search_question = question
        result.similarity = round(retrieval.best_similarity, 3)
        result.retrieved = retrieval.hits
        result.timings_ms = {
            "retrieval": round((searched - started) * 1000),
            "answer": round((finished - searched) * 1000),
        }
        log.info("status=%s similarity=%.2f sources=%d timings=%s", result.status, result.similarity,
                 len(result.sources), result.timings_ms)
        return result

    # Retrieval -------------------------------------------------------------

    def find(self, message: str, history: list[Turn]) -> tuple[str, Retrieval]:
        question = message
        if history:
            question = self.rewrite(message, history)
        retrieval = self.search(question)
        if not history and retrieval.best_similarity < self.settings.weak_similarity:
            # Often Hinglish or loose wording: MiniLM is an English model.
            rewritten = self.rewrite(message, [])
            if rewritten != message:
                second = self.search(rewritten)
                if second.best_similarity > retrieval.best_similarity:
                    return rewritten, second
        return question, retrieval

    def search(self, question: str) -> Retrieval:
        return self.index.search(question, self.settings.top_k, self.settings.candidates)

    def rewrite(self, message: str, history: list[Turn]) -> str:
        conversation = "\n".join(f"{t.role}: {t.text[:600]}" for t in history[-6:])
        prompt = f"<conversation>\n{conversation}\n</conversation>\n<latest>{message}</latest>"
        try:
            rewritten = self.llm.json(REWRITE_SYSTEM, prompt, REWRITE_SCHEMA).get("question", "")
            return str(rewritten).strip() or message
        except LLMUnavailable:
            previous = [t.text for t in history if t.role == "user"][-1:]
            return " ".join([*previous, message])

    # Generation ------------------------------------------------------------

    def generate(self, message: str, question: str, hits: list[Hit]) -> Result:
        passages = "\n\n".join(format_passage(n, hit) for n, hit in enumerate(hits, start=1))
        prompt = answer_prompt(message, question, passages)
        customer = f"{message}\n{question}"

        for attempt in range(2):
            reply = self.llm.json(ANSWER_SYSTEM, prompt, ANSWER_SCHEMA)
            status, answer = reply.get("status"), str(reply.get("answer", "")).strip()
            if status not in ("answered", "partial") or not answer:
                safe = answer and not unsupported_numbers(answer, passages, customer)
                return Result("not_found", answer if safe else NOT_FOUND)

            cited = [n for n in dict.fromkeys(reply.get("citations", []))
                     if isinstance(n, int) and 1 <= n <= len(hits)]
            unverified = unsupported_numbers(answer, passages, customer)
            if cited and not unverified:
                break
            if attempt == 0:
                problems = []
                if not cited:
                    problems.append("it cited no valid passage")
                if unverified:
                    problems.append(f"these numbers are not in the passages: {', '.join(unverified)}")
                prompt += (
                    f"\n\nA previous draft was rejected because {' and '.join(problems)}. Write it "
                    "again. Keep a number that is not in the passages only if it is calculated "
                    "from the customer's own details, and then show the working."
                )
        if not cited:
            return Result("not_found", NOT_FOUND)  # a claim without a source is not shown
        sources = [self.source(hits[n - 1]) for n in cited]
        return Result(status, answer, sources, unverified_numbers=unverified)

    def passages_only(self, retrieval: Retrieval) -> Result:
        """Without an LLM, offer passages to read. Nothing has checked that they answer the
        question, so none is presented as the answer."""
        if retrieval.best_similarity < self.settings.weak_similarity:
            return Result("not_found", NOT_FOUND)
        return Result("unavailable", UNAVAILABLE, [self.source(hit) for hit in retrieval.hits[:3]])

    @staticmethod
    def source(hit: Hit) -> dict:
        chunk = hit.chunk
        return {
            "id": chunk.id, "document": chunk.doc, "file": chunk.file, "section": chunk.section,
            "title": chunk.title, "page": chunk.page, "excerpt": chunk.text,
        }
